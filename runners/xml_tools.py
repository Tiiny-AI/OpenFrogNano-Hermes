"""XML tool episodes for SWE rollouts."""
from __future__ import annotations
import httpx
import logging
import time
import uuid
from typing import Any, Dict, List, Optional
from openai import APITimeoutError
from runners.common import (
    DEFAULT_SYSTEM_PROMPT,
    _assistant_content_text,
    _build_prompt_metadata,
    _merge_preloaded_skills_into_system_prompt,
    _new_policy_usage,
    _parse_marker_reward,
    _render_assistant_message_text,
    _rollout_result,
    _safe_model_error,
    _tool_wait_timeout,
    _trajectory_protocol_message,
    _verifier_metadata,
)
from runners.config import (
    DEFAULT_REWARD_MARKER,
    _coerce_bool,
    _task_requires_tool_execution,
    _task_setting,
)
from runners.inputs import _merge_prompts
from runners.progress import _record_rollout_policy_usage
from runners.tool_calls import (
    _normalize_openai_tool_calls,
    _parse_tool_calls,
    _safe_json_loads,
    _serialize_openai_tool_calls,
    _tool_call_xml,
)
from tools.catalog import sample_toolsets_from_distribution

logger = logging.getLogger("trajectory_server")


def _bootstrap_tool_call(enabled_tool_names: List[str]) -> Optional[Dict[str, Any]]:
    """Return a conservative first tool call when the policy fails to emit one.

    This is a bootstrap path for cold-start on-policy terminal rollouts: keep the
    model's generated reasoning in the trajectory, append a minimal executable
    Qwen XML tool call, and let the next assistant turn condition on a real tool
    response instead of training only on a sentinel failure string.
    """

    if not enabled_tool_names:
        return None
    if "terminal" in enabled_tool_names:
        return {
            "id": "bootstrap_terminal_0",
            "name": "terminal",
            "arguments": {"command": "pwd && python --version && python - <<'PY'\nfrom pathlib import Path\nfor path in sorted(Path('.').glob('**/*'))[:50]:\n    print(path)\nPY"},
            "raw": "forced_tool_bootstrap",
        }
    tool_name = enabled_tool_names[0]
    return {
        "id": "bootstrap_tool_0",
        "name": tool_name,
        "arguments": {},
        "raw": "forced_tool_bootstrap",
    }


def run_episode(
    service,
    prompt_index: int,
    prompt_data: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    prompt = str(prompt_data.get("prompt") or "")
    if not prompt.strip():
        raise ValueError("Task is missing a non-empty prompt")

    task_id = str(prompt_data.get("task_id") or f"trajectory-{uuid.uuid4().hex}")
    environment_task_id = str(prompt_data.get("rollout_id") or task_id)
    model = config["model"]
    selected_toolsets = sample_toolsets_from_distribution(config["distribution"])
    tools = service.tool_definitions(enabled_toolsets=selected_toolsets, quiet_mode=True)
    enabled_tool_names = [tool["function"]["name"] for tool in tools if tool.get("function")]

    system_prompt = _merge_prompts(config.get("system_prompt") or DEFAULT_SYSTEM_PROMPT, config.get("ephemeral_system_prompt"))
    system_prompt = _merge_preloaded_skills_into_system_prompt(system_prompt, config, task_id)
    system_prompt = _merge_prompts(system_prompt, _trajectory_protocol_message())
    metadata = _build_prompt_metadata(prompt_data, prompt_index, model)
    metadata["reward_mode"] = config["reward_mode"]
    policy_usage = _new_policy_usage()
    metadata["policy_usage"] = policy_usage
    requires_tool_execution = _task_requires_tool_execution(prompt_data, config)
    metadata["requires_tool_execution"] = requires_tool_execution
    metadata["tool_call_repair_attempts"] = int(config.get("tool_call_repair_attempts") or 0)

    trajectory: List[Dict[str, str]] = [
        {"from": "system", "value": system_prompt},
        {"from": "human", "value": prompt},
    ]
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    client = service.open_client(config)
    api_calls = 0
    completed = False
    length_truncated = False
    tool_stats: Dict[str, Dict[str, int]] = {}
    executed_tool_calls = 0
    repair_attempts_used = 0

    metadata["environment_task_id"] = environment_task_id
    prepared_audit = service.register_task(prompt_data, environment_task_id)
    if prepared_audit is not None:
        metadata['prepared_environment'] = prepared_audit
    if prompt_data.get("rollout_network_policy"):
        metadata["rollout_network_policy_applied"] = prompt_data["rollout_network_policy"]
    remaining_generation_tokens = config.get("max_total_tokens")
    try:
        for _ in range(config["max_turns"]):
            if remaining_generation_tokens is not None and remaining_generation_tokens <= 0:
                break
            api_calls += 1
            api_kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "tools": tools,
            }
            # tool_choice: None (not in payload) → default to "required"/"auto".
            # Empty "" → omit entirely (DeepSeek thinking mode compat).
            tc = config.get("tool_choice")
            if tc is None:
                tc = "required" if (requires_tool_execution and executed_tool_calls == 0) else "auto"
            if tc:
                api_kwargs["tool_choice"] = tc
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
            if extra_body:
                api_kwargs["extra_body"] = extra_body

            api_started = time.time()
            response = client.chat.completions.create(**api_kwargs)
            api_elapsed = time.time() - api_started
            logger.info(
                "Policy API call turn=%d task=%s model=%s elapsed=%.2fs tokens=%s",
                api_calls, task_id, model, api_elapsed,
                getattr(getattr(response, "usage", None), "total_tokens", "?"),
            )
            service.record_usage(policy_usage, response, api_elapsed)
            _record_rollout_policy_usage(config.get("_rollout_progress_status"), response, api_elapsed)
            choice = response.choices[0]
            assistant_message = choice.message
            content, raw_content, reasoning_content = _render_assistant_message_text(assistant_message)
            # Multi-turn API history keeps the assistant's own thinking: the
            # rendered text carries <think> when the endpoint split reasoning
            # into its own field. Capture it before native tool-call XML is
            # appended below, matching the openai_tool_call runner.
            history_content = content
            openai_tool_calls = _normalize_openai_tool_calls(getattr(assistant_message, "tool_calls", None))
            xml_tool_calls = _parse_tool_calls(content)
            tool_calls = openai_tool_calls or xml_tool_calls
            if openai_tool_calls:
                tool_call_text = "\n".join(
                    _tool_call_xml(call["name"], call.get("arguments") or {})
                    for call in openai_tool_calls
                )
                content = "\n".join(chunk for chunk in (content, tool_call_text) if chunk)
            metadata["last_model_response"] = {
                "content": raw_content,
                "reasoning_content": reasoning_content,
                "rendered_content": content,
                "finish_reason": getattr(choice, "finish_reason", None),
                "tool_calls": openai_tool_calls or None,
            }
            if remaining_generation_tokens is not None:
                remaining_generation_tokens -= service.completion_tokens(response, content)
            assistant_payload: Dict[str, Any] = {"role": "assistant", "content": history_content or ""}
            if openai_tool_calls:
                assistant_payload["tool_calls"] = _serialize_openai_tool_calls(openai_tool_calls)
            messages.append(assistant_payload)
            trajectory.append({"from": "gpt", "value": content})

            # A turn cut off by the per-turn token cap is a budget event, not a
            # final answer: stop here rather than treating the partial text as
            # completion, and do not execute tool calls parsed from truncated
            # text (they may be half-emitted).
            if getattr(choice, "finish_reason", None) == "length":
                length_truncated = True
                break

            if not tool_calls:
                final_text = _assistant_content_text(content)
                if final_text and (executed_tool_calls > 0 or not requires_tool_execution):
                    completed = True
                    break
                if requires_tool_execution and repair_attempts_used < int(config.get("tool_call_repair_attempts") or 0):
                    repair_attempts_used += 1
                    metadata["tool_call_repair_attempts_used"] = repair_attempts_used
                    repair_prompt = (
                        "Your previous assistant message did not contain a valid Qwen3 XML <tool_call> block. "
                        "This terminal task requires using tools before any final answer. "
                        "Continue by emitting exactly one XML tool call, for example:\n"
                        "<tool_call>\n<function=terminal>\n<parameter=command>pwd</parameter>\n</function>\n</tool_call>"
                    )
                    messages.append({"role": "user", "content": repair_prompt})
                    trajectory.append({"from": "human", "value": repair_prompt})
                    continue
                if requires_tool_execution and executed_tool_calls == 0 and _coerce_bool(config.get("force_tool_bootstrap"), False):
                    bootstrap_call = _bootstrap_tool_call(enabled_tool_names)
                    if bootstrap_call is not None:
                        metadata["forced_tool_bootstrap_used"] = True
                        tool_calls = [bootstrap_call]
                        bootstrap_text = _tool_call_xml(bootstrap_call["name"], bootstrap_call.get("arguments") or {})
                        content = "\n".join(chunk for chunk in (content, bootstrap_text) if chunk)
                        if messages and messages[-1].get("role") == "assistant":
                            messages[-1]["content"] = content
                        if trajectory and trajectory[-1].get("from") == "gpt":
                            trajectory[-1]["value"] = content
                        metadata["last_model_response"]["rendered_content"] = content
                        metadata["last_model_response"]["forced_tool_bootstrap"] = bootstrap_call
                    else:
                        return _rollout_result(
                            success=True,
                            end_reason="protocol_failure",
                            prompt_index=prompt_index,
                            task_id=task_id,
                            trajectory=trajectory,
                            completed=False,
                            partial=True,
                            api_calls=api_calls,
                            toolsets_used=selected_toolsets,
                            tool_stats=tool_stats,
                            metadata=metadata,
                            runner="xml_tool_call",
                            error="model_returned_no_tool_call_or_final",
                        )
                else:
                    return _rollout_result(
                        success=True,
                        end_reason="protocol_failure",
                        prompt_index=prompt_index,
                        task_id=task_id,
                        trajectory=trajectory,
                        completed=False,
                        partial=True,
                        api_calls=api_calls,
                        toolsets_used=selected_toolsets,
                        tool_stats=tool_stats,
                        metadata=metadata,
                        runner="xml_tool_call",
                        error="model_returned_no_tool_call_or_final",
                    )

            tool_responses, tool_messages, executed_now = service.execute_tools(
                tool_calls,
                enabled_tool_names=enabled_tool_names,
                task_id=environment_task_id,
                tool_stats=tool_stats,
                max_tool_response_length=config.get("max_tool_response_length"),
                tool_response_truncate_side=config.get("tool_response_truncate_side", "middle"),
                stop_on_timeout=config['tool_timeout_as_failure'],
            )
            executed_tool_calls += executed_now

            tool_message = "\n".join(tool_responses)
            trajectory.append({"from": "tool", "value": tool_message})
            if openai_tool_calls:
                messages.extend(tool_messages)
            else:
                messages.append({"role": "user", "content": tool_message})
            if config['tool_timeout_as_failure'] and any(
                    _tool_wait_timeout(_safe_json_loads(m['content'])) for m in tool_messages):
                metadata.update(wait_timeout=True, timeout_stage='tool')
                return _rollout_result(success=True, end_reason='time_limit', prompt_index=prompt_index,
                    task_id=task_id, trajectory=trajectory, completed=False, partial=True,
                    api_calls=api_calls, toolsets_used=selected_toolsets, tool_stats=tool_stats,
                    metadata=metadata, runner='xml_tool_call', reward=0.0, score=0.0)

        if remaining_generation_tokens is not None and remaining_generation_tokens <= 0 and not completed:
            return _rollout_result(
                success=True,
                end_reason="generation_budget",
                prompt_index=prompt_index,
                task_id=task_id,
                trajectory=trajectory,
                completed=False,
                partial=True,
                api_calls=api_calls,
                toolsets_used=selected_toolsets,
                tool_stats=tool_stats,
                metadata=metadata,
                runner="xml_tool_call",
                error="max_total_tokens_exhausted",
            )

        if not completed and executed_tool_calls == 0 and requires_tool_execution:
            return _rollout_result(
                success=True,
                end_reason="protocol_failure",
                prompt_index=prompt_index,
                task_id=task_id,
                trajectory=trajectory,
                completed=False,
                partial=True,
                api_calls=api_calls,
                toolsets_used=selected_toolsets,
                tool_stats=tool_stats,
                metadata=metadata,
                runner="xml_tool_call",
                error="model_returned_no_tool_call_or_final",
            )

        reward = score = None
        # SWE-bench-style tasks are graded on the final workspace, not on the
        # agent announcing that it is done: a rollout that simply ran out of
        # turns still has a gradable diff.  Opt-in per task (or per request) so
        # the existing completion contract stays the default.
        truncated_by_max_turns = not completed and api_calls >= int(config["max_turns"])
        verify_truncated = _coerce_bool(
            prompt_data.get("verify_on_max_turns"),
            _coerce_bool(config.get("verify_on_max_turns"), False),
        )
        # Exactly one end reason per rollout, so downstream rewards never have to
        # re-derive why a trajectory stopped.  Budget ends still carry a patch.
        if completed:
            end_reason = "natural_finish"
        elif length_truncated:
            end_reason = "turn_length_truncation"
        else:
            end_reason = "turn_limit"
        metadata["end_reason"] = end_reason
        gradable = completed or (end_reason != "natural_finish" and verify_truncated)
        if gradable and config["reward_mode"] == "verifier" and "verifier" in prompt_data:
            from tools.terminal import terminal_tool

            verifier = prompt_data["verifier"]
            verdict = _safe_json_loads(
                terminal_tool(verifier["command"], timeout=config["command_timeout"], task_id=environment_task_id)
            )
            verifier_result = _verifier_metadata(verdict)
            metadata["verifier"] = verifier_result
            metadata["truncated_by_max_turns"] = truncated_by_max_turns
            if verifier_result["status"] != "infra_error":
                if verifier.get("shaped"):
                    # Partial credit path: the exit code only says "the grader ran",
                    # the number printed by the verifier is the reward.
                    shaped_reward = _parse_marker_reward(
                        verifier_result.get("output"), str(verifier.get("marker") or DEFAULT_REWARD_MARKER)
                    )
                    if shaped_reward is None:
                        verifier_result["status"] = "infra_error"
                        verifier_result["passed"] = False
                        verifier_result["error"] = (
                            "shaped reward marker missing from verifier output "
                            f"(expected {verifier.get('marker') or DEFAULT_REWARD_MARKER}<float>)"
                        )
                    else:
                        reward = shaped_reward
                        score = shaped_reward
                        verifier_result["shaped_reward"] = shaped_reward
                else:
                    passed = bool(verifier_result["passed"])
                    reward = verifier["pass"] if passed else verifier["fail"]
                    score = float(passed)
            else:
                # The grader itself failed to run: that is infrastructure, not a
                # model outcome, so it must not be reported as a task failure.
                end_reason = "infra_error"
                metadata["end_reason"] = end_reason

        return _rollout_result(
            success=end_reason != "infra_error",
            end_reason=end_reason,
            prompt_index=prompt_index,
            task_id=task_id,
            trajectory=trajectory,
            completed=completed,
            partial=not completed,
            api_calls=api_calls,
            toolsets_used=selected_toolsets,
            tool_stats=tool_stats,
            metadata=metadata,
            runner="xml_tool_call",
            reward=reward,
            score=score,
        )
    except (APITimeoutError, httpx.TimeoutException, TimeoutError) as exc:
        if not config.get('timeout_as_failure'):
            raise
        metadata.update(wait_timeout=True, timeout_stage='llm',
                        timeout_detail=_safe_model_error(exc, config))
        return _rollout_result(success=True, end_reason='time_limit', prompt_index=prompt_index,
            task_id=task_id, trajectory=trajectory, completed=False, partial=True,
            api_calls=api_calls, toolsets_used=selected_toolsets, tool_stats=tool_stats,
            metadata=metadata, runner='xml_tool_call', reward=0.0, score=0.0)
    finally:
        # Artifact export is independent of reward and runs on every termination
        # path, including protocol/budget exits that return before the verifier.
        # The command is caller configuration, never a model-generated action.
        try:
            export = prompt_data.get("patch_export")
            if export is not None:
                metadata["patch_export"] = service.export_patch(
                    export, environment_task_id, config["command_timeout"],
                    cwd=_task_setting(prompt_data, "cwd") or "/",
                )
        except Exception as exc:
            metadata["patch_export"] = {"status": "infra_error", "error": str(exc)}
            if config.get('timeout_as_failure') and isinstance(exc, (TimeoutError, httpx.TimeoutException)):
                metadata['patch_export']['wait_timeout'] = True
        finally:
            service.cleanup_task(environment_task_id)


# The following function is adapted from OpenFrogNano-TaskPilot (Apache-2.0).
# Its service bindings and registration/cleanup handling have been modified. See NOTICE.
def run_solver_episode(service, prompt_index, task, config):
    """Run the strict solver policy with full history and external grading."""
    task_id = task["task_id"]
    environment_id = task.get("rollout_id", task_id)
    toolsets = sample_toolsets_from_distribution(config["distribution"])
    tools = service.tool_definitions(enabled_toolsets=toolsets, quiet_mode=True)
    names = [t["function"]["name"] for t in tools]
    system = _merge_prompts(config.get("system_prompt") or "You are Hermes Agent.", config.get("ephemeral_system_prompt"))
    system = _merge_preloaded_skills_into_system_prompt(system, config, task_id)
    system = _merge_prompts(system, _trajectory_protocol_message())
    messages = [{"role": "system", "content": system}, {"role": "user", "content": task["prompt"]}]
    trajectory = [{"from": "system", "value": system}, {"from": "human", "value": task["prompt"]}]
    metadata = _build_prompt_metadata(task, prompt_index, config["model"])
    metadata.update(environment_task_id=environment_id, reward_mode="none", tools=tools)
    usage = _new_policy_usage()
    metadata["policy_usage"] = usage
    stats, calls, completed, reason, error = {}, 0, False, "max_turns", None
    deadline = time.monotonic() + config["max_time_seconds"]
    client = service.open_client(config)
    client.max_retries = 0
    try:
        service.register_task(task, environment_id)
    except BaseException:
        try:
            service.cleanup_task(environment_id)
        finally:
            client.close()
        raise
    try:
        for _ in range(config["max_turns"]):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                reason = "max_time"
                break
            args = dict(model=config["model"], messages=messages, tools=tools, tool_choice="auto",
                        max_tokens=config["max_tokens"], temperature=config["temperature"], top_p=config["top_p"],
                        timeout=min(config["request_timeout"], remaining))
            started = time.monotonic()
            response = client.chat.completions.create(**args)
            calls += 1
            service.record_usage(usage, response, time.monotonic()-started)
            choice = response.choices[0]
            text, raw, reasoning = _render_assistant_message_text(choice.message)
            native = _normalize_openai_tool_calls(getattr(choice.message, "tool_calls", None))
            parsed = native or _parse_tool_calls(text)
            trajectory.append({"from": "gpt", "value": text})
            payload = dict(role="assistant", content=text)
            if native:
                payload["tool_calls"] = _serialize_openai_tool_calls(native)
            messages.append(payload)
            metadata["last_model_response"] = dict(content=raw, reasoning_content=reasoning,
                                                   rendered_content=text, finish_reason=choice.finish_reason)
            if time.monotonic() >= deadline:
                reason = "max_time"
                break
            if choice.finish_reason == "length":
                # The molt session clamps generation to the remaining context.
                tokens = getattr(response, "usage", None)
                reason = "max_context" if tokens and tokens.total_tokens >= config["max_context_tokens"] else "max_tokens"
                break
            malformed = any(c.get("parse_error") or c.get("name") == "__invalid_tool_call__" for c in parsed)
            if not parsed and ("<tool_call" in text.lower() or "<function=" in text.lower()):
                malformed = True
            if malformed:
                reason, error = "protocol_failure", "malformed_tool_call"
                break
            if not parsed:
                reason, completed = "final", True
                break
            responses, tool_messages, _ = service.execute_tools(
                parsed, enabled_tool_names=names, task_id=environment_id, tool_stats=stats,
                max_tool_response_length=config.get("max_tool_response_length"),
                tool_response_truncate_side=config.get("tool_response_truncate_side", "middle"))
            tool_text = "\n".join(responses)
            trajectory.append({"from": "tool", "value": tool_text})
            if native:
                messages.extend(tool_messages)
            else:
                messages.append({"role": "user", "content": tool_text})
    except Exception as exc:
        # An API timeout is a known episode budget exit only once its deadline passed.
        reason = "max_time" if time.monotonic() >= deadline else "infra_error"
        error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            metadata["patch_export"] = service.export_patch(task["patch_export"], environment_id,
                                                         config["command_timeout"], cwd=task["cwd"])
        except Exception as exc:
            metadata["patch_export"] = dict(status="infra_error", error=str(exc))
        finally:
            try:
                service.cleanup_task(environment_id)
            finally:
                client.close()
    metadata["end_reason"] = reason
    metadata["messages"] = messages
    return _rollout_result(success=reason != "infra_error", end_reason=reason, prompt_index=prompt_index,
                            task_id=task_id, trajectory=trajectory, completed=completed, partial=not completed,
                            api_calls=calls, toolsets_used=toolsets, tool_stats=stats, metadata=metadata,
                            runner="xml_tool_call", reward=None, score=None, error=error)
