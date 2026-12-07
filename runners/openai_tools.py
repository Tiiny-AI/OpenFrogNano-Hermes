"""Native Chat Completions and Responses tool episodes for SWE tasks."""
from __future__ import annotations
import json
import logging
import time
import uuid
from copy import deepcopy
from typing import Any, Dict, List
from runners.common import (
    DEFAULT_SYSTEM_PROMPT,
    _assistant_content_text,
    _build_prompt_metadata,
    _merge_preloaded_skills_into_system_prompt,
    _message_field,
    _new_policy_usage,
    _render_assistant_message_text,
    _rollout_result,
    _safe_model_error,
)
from runners.config import _task_requires_tool_execution, _task_setting
from runners.inputs import _merge_prompts
from runners.progress import _record_rollout_policy_usage
from runners.submission import SUBMIT_TOOL, submission_error, submission_spec, validate_capture
from runners.tool_calls import (
    _normalize_openai_tool_calls,
    _serialize_openai_tool_calls,
    _tool_call_xml,
    _tool_response_xml,
)
from tools.catalog import sample_toolsets_from_distribution

logger = logging.getLogger("trajectory_server")


def _submission_tool_results(tool_calls, verdict, tool_stats):
    """Acknowledge every reserved/mixed call without dispatching shared tools."""
    responses, messages = [], []
    for call in tool_calls:
        stats = tool_stats.setdefault(call['name'], dict(count=0, success=0, failure=0))
        stats['count'] += 1
        stats['success' if verdict['accepted'] else 'failure'] += 1
        responses.append(_tool_response_xml(call['id'], call['name'], verdict))
        messages.append(dict(role='tool', tool_call_id=call['id'],
                             content=json.dumps(verdict, ensure_ascii=False)))
    return responses, messages


def run_episode(
    service,
    prompt_index: int,
    prompt_data: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    from runners.inputs import _build_user_message

    prompt = str(prompt_data.get("prompt") or "")
    if not prompt.strip():
        raise ValueError("Task is missing a non-empty prompt")

    task_id = str(prompt_data.get("task_id") or f"trajectory-{uuid.uuid4().hex}")
    environment_task_id = str(prompt_data.get("rollout_id") or task_id)
    model = config["model"]
    validator = service.submission_validator
    submission = (submission_spec(config['artifact_submission'], validator)
                  if config.get('artifact_submission') is not None else None)
    selected_toolsets = sample_toolsets_from_distribution(config["distribution"])
    tools = service.tool_definitions(enabled_toolsets=selected_toolsets, quiet_mode=True)
    if submission is not None:
        # A request-private copy, fixed from the first model turn onward.
        tools = [deepcopy(tool) for tool in tools
                 if tool.get('function', {}).get('name') != 'submit_artifacts']
        tools.append(deepcopy(SUBMIT_TOOL))
    enabled_tool_names = [tool["function"]["name"] for tool in tools if tool.get("function")]

    system_prompt = _merge_prompts(config.get("system_prompt") or DEFAULT_SYSTEM_PROMPT, config.get("ephemeral_system_prompt"))
    system_prompt = _merge_preloaded_skills_into_system_prompt(system_prompt, config, task_id)
    if config.get('compression'):
        system_prompt = _merge_prompts(system_prompt,
            'This episode has one fixed task in the initial user message. '
            'That task remains active across context compactions until you complete it. '
            'Compaction handoffs summarize progress; they do not mark the task completed '
            'or require a new user message. Continue the original task from the retained state.')
    metadata = _build_prompt_metadata(prompt_data, prompt_index, model)
    policy_usage = _new_policy_usage()
    metadata["policy_usage"] = policy_usage

    trajectory: List[Dict[str, str]] = [
        {"from": "system", "value": system_prompt},
        {"from": "human", "value": prompt},
    ]
    user_message = _build_user_message(prompt_data, prompt)
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    client = service.open_client(config)
    responses_session = None
    if config.get("api_mode") == "responses":
        from runners.responses import ResponsesSession
        responses_session = ResponsesSession(client, config)
        metadata["api_mode"] = "responses"
        metadata["responses"] = responses_session.responses
        metadata["messages"] = messages
    elif config.get('thinking') is not None:
        metadata['messages'] = messages
    api_calls = 0
    completed = False
    tool_stats: Dict[str, Dict[str, int]] = {}
    executed_tool_calls = 0
    accepted_export = None
    if submission is not None:
        metadata['artifact_submission'] = dict(version=2, status='not_submitted')
        metadata['artifact_submission_attempts'] = []

    metadata["environment_task_id"] = environment_task_id
    prepared_audit = service.register_task(prompt_data, environment_task_id)
    if prepared_audit is not None:
        metadata['prepared_environment'] = prepared_audit
    if prompt_data.get("rollout_network_policy"):
        metadata["rollout_network_policy_applied"] = prompt_data["rollout_network_policy"]
    remaining_generation_tokens = config.get("max_total_tokens")
    time_budget = config.get("max_time_seconds")
    deadline = getattr(client, "_trajectory_deadline", None)
    if deadline is None and time_budget:
        deadline = time.monotonic() + time_budget
    try:
        compressor = None
        if config.get('compression'):
            from runners.compression import TrajectoryCompression

            def record_summary(response, duration):
                nonlocal remaining_generation_tokens
                service.record_usage(policy_usage, response, duration)
                _record_rollout_policy_usage(config.get('_rollout_progress_status'), response, duration)
                content = getattr(response.choices[0].message, 'content', '') or ''
                spent = service.completion_tokens(response, content)
                if remaining_generation_tokens is not None:
                    remaining_generation_tokens -= spent
                return spent

            compressor = TrajectoryCompression(config, client, deadline, metadata, record_summary)
            metadata['messages'] = messages
        call_limit = config["max_turns"]
        while call_limit is None or api_calls < call_limit:
            if deadline is not None and time.monotonic() >= deadline:
                metadata["end_reason"] = "max_time"
                break
            if remaining_generation_tokens is not None and remaining_generation_tokens <= 0:
                break
            if compressor is not None:
                metadata['messages'] = compressor.api_messages(messages)
                messages = compressor.before_request(messages, tools, remaining_generation_tokens)
                metadata['messages'] = compressor.api_messages(messages)
                if deadline is not None and time.monotonic() >= deadline:
                    metadata['end_reason'] = 'max_time'
                    break
                if remaining_generation_tokens is not None and remaining_generation_tokens <= 0:
                    break
            api_calls += 1
            api_kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "tools": tools,
            }
            if compressor is not None:
                api_kwargs['messages'] = compressor.api_messages(messages)
            tc = config.get("tool_choice")
            if tc is None:
                tc = "auto"
            if tc:
                api_kwargs["tool_choice"] = tc
            if config.get('api_mode') != 'responses' and (config.get('reasoning_config') or {}).get('effort'):
                api_kwargs['reasoning_effort'] = config['reasoning_config']['effort']
            api_max_tokens = config.get("max_tokens")
            if remaining_generation_tokens is not None:
                api_max_tokens = min(api_max_tokens, remaining_generation_tokens) if api_max_tokens else remaining_generation_tokens
            if api_max_tokens:
                api_kwargs["max_tokens"] = api_max_tokens
            if config.get("temperature") is not None:
                api_kwargs["temperature"] = config["temperature"]
            if config.get("top_p") is not None:
                api_kwargs["top_p"] = config["top_p"]
            extra_body = {}
            for key in ("top_k", "min_p", "repetition_penalty"):
                if config.get(key) is not None:
                    extra_body[key] = config[key]
            if config.get('thinking') is not None:
                extra_body['thinking'] = {'type': 'enabled' if config['thinking'] else 'disabled'}
            if extra_body:
                api_kwargs["extra_body"] = extra_body

            if deadline is not None:
                remaining_seconds = deadline - time.monotonic()
                if remaining_seconds <= 0:
                    metadata["end_reason"] = "max_time"
                    break
                api_kwargs["timeout"] = min(config["request_timeout"], remaining_seconds)
            api_started = time.time()
            if responses_session is not None:
                response = responses_session.create(**api_kwargs)
            else:
                response = client.chat.completions.create(**api_kwargs)
            api_elapsed = time.time() - api_started
            if compressor is not None:
                compressor.observe(response, messages, tools)
            logger.info(
                "Policy API call (openai) turn=%d task=%s model=%s elapsed=%.2fs tokens=%s",
                api_calls, task_id, model, api_elapsed,
                getattr(getattr(response, "usage", None), "total_tokens", "?"),
            )
            service.record_usage(policy_usage, response, api_elapsed)
            _record_rollout_policy_usage(config.get("_rollout_progress_status"), response, api_elapsed)
            choice = response.choices[0]
            assistant_message = choice.message
            assistant_text, raw_assistant_text, reasoning_content = _render_assistant_message_text(assistant_message)
            if config.get('thinking') is not None:
                # Rendering trims whitespace for readable traces. Provider
                # replay must instead preserve the original wire strings.
                raw_assistant_text = _assistant_content_text(_message_field(assistant_message, 'content'))
                reasoning_content = _assistant_content_text(_message_field(assistant_message,
                    'reasoning_content', 'reasoning', 'thinking_content', 'thinking'))
            raw_tool_calls = _message_field(assistant_message, 'tool_calls') or []
            tool_calls = _normalize_openai_tool_calls(raw_tool_calls)
            refusal = _message_field(assistant_message, 'refusal')
            metadata["last_model_response"] = {
                "content": raw_assistant_text,
                "reasoning_content": reasoning_content,
                "rendered_content": assistant_text,
                "finish_reason": getattr(choice, "finish_reason", None),
                "refusal": refusal,
                "tool_calls": tool_calls,
            }
            if responses_session is not None and response.error:
                raise RuntimeError(response.error)

            assistant_turn_chunks: List[str] = []
            if assistant_text:
                assistant_turn_chunks.append(assistant_text)
            if tool_calls:
                assistant_turn_chunks.extend(
                    _tool_call_xml(call["name"], call.get("arguments") or {})
                    for call in tool_calls
                )
            assistant_turn_text = "\n".join(chunk for chunk in assistant_turn_chunks if chunk)
            if remaining_generation_tokens is not None:
                remaining_generation_tokens -= service.completion_tokens(response, assistant_turn_text)
            trajectory.append({"from": "gpt", "value": assistant_turn_text})

            assistant_payload: Dict[str, Any] = {
                "role": "assistant",
                # Explicit thinking APIs require the exact original reasoning
                # in a separate field on subsequent tool requests. Keep the
                # rendered <think> text only in the readable trajectory.
                "content": (raw_assistant_text if config.get('thinking') is not None else assistant_text) or "",
            }
            if config.get('thinking') is True:
                assistant_payload['reasoning_content'] = reasoning_content or ''
            if tool_calls:
                assistant_payload["tool_calls"] = _serialize_openai_tool_calls(tool_calls)
            messages.append(assistant_payload)

            if deadline is not None and time.monotonic() >= deadline:
                metadata["end_reason"] = "max_time"
                break
            if not tool_calls:
                if submission is not None:
                    break  # Files, text and reasoning are not a host acceptance.
                if assistant_text and (executed_tool_calls > 0 or not _task_requires_tool_execution(prompt_data, config)):
                    completed = True
                    break
                return _rollout_result(
                    success=False,
                    prompt_index=prompt_index,
                    task_id=task_id,
                    trajectory=trajectory,
                    completed=False,
                    partial=True,
                    api_calls=api_calls,
                    toolsets_used=selected_toolsets,
                    tool_stats=tool_stats,
                    metadata=metadata,
                    runner="openai_tool_call",
                    error="model_returned_no_tool_call_or_final",
                )

            submitting = submission is not None and any(
                _message_field(_message_field(call, 'function'), 'name') == 'submit_artifacts'
                for call in raw_tool_calls)
            if submitting:
                if getattr(choice, 'finish_reason', None) not in {'stop', 'tool_calls'} or refusal:
                    raise RuntimeError('artifact_submission: provider_response_incomplete')
                if len(tool_calls) != 1:
                    verdict = submission_error('submit_must_be_alone',
                        'No calls executed. Retry submit_artifacts alone with {}.', recoverable=True)
                else:
                    # The legacy normalizer accepts Python literals. Submission
                    # instead requires complete, strict JSON and an empty object.
                    try:
                        arguments = json.loads(tool_calls[0]['raw'])
                    except (TypeError, ValueError):
                        raise RuntimeError('artifact_submission: incomplete_arguments') from None
                    if not isinstance(arguments, dict) or arguments:
                        verdict = submission_error('invalid_arguments',
                            'submit_artifacts requires exactly {}.', recoverable=True)
                    else:
                        if deadline is not None and time.monotonic() >= deadline:
                            raise TimeoutError('artifact_submission: deadline_before_capture')
                        attempt = dict(turn=api_calls)
                        metadata['artifact_submission_attempts'].append(attempt)
                        try:
                            export = deepcopy(service.export_patch(
                                prompt_data.get('patch_export'), environment_task_id,
                                config['command_timeout'], cwd=_task_setting(prompt_data, 'cwd') or '/'))
                        except Exception:
                            attempt['error'] = dict(code='capture_exception',
                                                    message='Artifact capture failed.')
                            raise RuntimeError('artifact_submission: capture_exception') from None
                        attempt['patch_export'] = export
                        metadata['patch_export'] = export
                        if deadline is not None and time.monotonic() >= deadline:
                            raise TimeoutError('artifact_submission: deadline_after_capture')
                        try:
                            verdict, export_sha = validate_capture(export, submission, validator)
                        except Exception:
                            attempt['error'] = dict(code='validator_exception',
                                                    message='Artifact validation failed.')
                            raise RuntimeError('artifact_submission: validator_exception') from None
                        attempt['verdict'] = deepcopy(verdict)
                        if deadline is not None and time.monotonic() >= deadline:
                            raise TimeoutError('artifact_submission: deadline_after_validation')
                        if verdict['accepted']:
                            accepted_export = export
                            metadata['artifact_submission'] = dict(
                                version=2, status='accepted', episode_id=task_id,
                                role=submission['role'], input_digest=submission['input_digest'],
                                artifact_digests=verdict['artifact_digests'], export_sha256=export_sha)
                        elif not verdict['recoverable']:
                            raise RuntimeError('artifact_submission: ' + verdict['error']['code'])
                tool_responses, tool_messages = _submission_tool_results(tool_calls, verdict, tool_stats)
                trajectory.append({'from': 'tool', 'value': '\n'.join(tool_responses)})
                messages.extend(tool_messages)
                if accepted_export is not None:
                    completed = True
                    break
                continue

            tool_responses, tool_messages, executed_now = service.execute_tools(
                tool_calls,
                enabled_tool_names=enabled_tool_names,
                task_id=environment_task_id,
                tool_stats=tool_stats,
                max_tool_response_length=config.get("max_tool_response_length"),
                tool_response_truncate_side=config.get("tool_response_truncate_side", "middle"),
            )
            executed_tool_calls += executed_now

            tool_message = "\n".join(tool_responses)
            trajectory.append({"from": "tool", "value": tool_message})
            messages.extend(tool_messages)

        if metadata.get("end_reason") == "max_time":
            return _rollout_result(
                success=False, prompt_index=prompt_index, task_id=task_id,
                trajectory=trajectory, completed=False, partial=True,
                api_calls=api_calls, toolsets_used=selected_toolsets,
                tool_stats=tool_stats, metadata=metadata, runner="openai_tool_call",
                error="max_time_exhausted",
            )
        if remaining_generation_tokens is not None and remaining_generation_tokens <= 0 and not completed:
            return _rollout_result(
                success=False,
                prompt_index=prompt_index,
                task_id=task_id,
                trajectory=trajectory,
                completed=False,
                partial=True,
                api_calls=api_calls,
                toolsets_used=selected_toolsets,
                tool_stats=tool_stats,
                metadata=metadata,
                runner="openai_tool_call",
                error="max_total_tokens_exhausted",
            )

        if submission is not None and not completed:
            return _rollout_result(
                success=False, prompt_index=prompt_index, task_id=task_id,
                trajectory=trajectory, completed=False, partial=True, api_calls=api_calls,
                toolsets_used=selected_toolsets, tool_stats=tool_stats, metadata=metadata,
                runner='openai_tool_call', error='artifact_submission_not_submitted')

        if not completed and executed_tool_calls == 0 and _task_requires_tool_execution(prompt_data, config):
            return _rollout_result(
                success=False,
                prompt_index=prompt_index,
                task_id=task_id,
                trajectory=trajectory,
                completed=False,
                partial=True,
                api_calls=api_calls,
                toolsets_used=selected_toolsets,
                tool_stats=tool_stats,
                metadata=metadata,
                runner="openai_tool_call",
                error="model_returned_no_tool_call_or_final",
            )

        return _rollout_result(
            success=True,
            prompt_index=prompt_index,
            task_id=task_id,
            trajectory=trajectory,
            completed=completed,
            partial=not completed,
            api_calls=api_calls,
            toolsets_used=selected_toolsets,
            tool_stats=tool_stats,
            metadata=metadata,
            runner="openai_tool_call",
        )
    except Exception as exc:
        # Preserve partial evidence and the export metadata on failed episodes.
        if submission is not None:
            metadata['artifact_submission']['status'] = 'incomplete'
        if deadline is not None and time.monotonic() >= deadline:
            metadata["end_reason"] = "max_time"
        return _rollout_result(
            success=False, prompt_index=prompt_index, task_id=task_id,
            trajectory=trajectory, completed=False, partial=True,
            api_calls=api_calls, toolsets_used=selected_toolsets,
            tool_stats=tool_stats, metadata=metadata, runner="openai_tool_call",
            error=_safe_model_error(exc, config),
        )
    finally:
        try:
            export = prompt_data.get("patch_export")
            if accepted_export is not None:
                metadata['patch_export'] = accepted_export
            elif submission is None and export is not None:
                metadata["patch_export"] = service.export_patch(
                    export, environment_task_id, config["command_timeout"],
                    cwd=_task_setting(prompt_data, "cwd") or "/",
                )
        except Exception as exc:
            metadata["patch_export"] = {"status": "infra_error", "error": str(exc)}
        finally:
            service.cleanup_task(environment_task_id)
