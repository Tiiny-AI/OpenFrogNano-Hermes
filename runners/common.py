"""Shared trajectory messages, accounting and results."""
from __future__ import annotations
import json
import math
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional
from runners.config import _PROMPT_METADATA_KEYS, _coerce_int
from runners.inputs import _merge_prompts
from runners.tool_calls import _safe_json_loads


# Based on microsoft/FrogNano 880dc674, frognano/harness/leaf/tools.py.
DEFAULT_SYSTEM_PROMPT = (
    "You are a software-engineering agent working in a checked-out repository.\n"
    "Use the available tools to inspect files, make focused edits, and run commands.\n"
    "Solve the task and verify the changes: run relevant existing tests, add focused tests or an assertion-based reproduction script when coverage is missing, and fix any related failures before finishing. Briefly report the changes and verification results."
)


def _merge_preloaded_skills_into_system_prompt(
    system_prompt: str,
    config: Dict[str, Any],
    task_id: str,
) -> str:
    skill_identifiers = config.get("preloaded_skills") or []
    if not skill_identifiers:
        return system_prompt

    from agent.skill_commands import build_preloaded_skills_prompt

    skills_prompt, _, missing = build_preloaded_skills_prompt(skill_identifiers, task_id=task_id)
    if missing and config.get("fail_on_missing_skills", True):
        raise ValueError(f"Unknown skill(s): {', '.join(missing)}")
    return _merge_prompts(system_prompt, skills_prompt)


def _trajectory_protocol_message() -> str:
    # Tool schemas already travel in the native ``tools`` request field; the
    # full <tools> re-serialization embedded here used to duplicate them and
    # made GLM-family engines collapse into garbage reasoning on most requests
    # (claw-eval 2026-10-01 investigation), so only the calling convention
    # stays in the system prompt.
    return (
        "Trajectory export format:\n"
        "- Tool definitions are provided as native function definitions in this request.\n"
        "- Tool results are serialized within <tool_response> </tool_response> XML tags.\n"
        "- Assistant tool calls must use Qwen3 XML function-call syntax inside <tool_call> </tool_call> tags.\n"
        "For each function call, emit one block in exactly this XML shape:\n"
        "<tool_call>\n<function=tool_name>\n<parameter=argument_name>argument value</parameter>\n</function>\n</tool_call>\n"
        "Include every argument listed in parameters.required; missing required arguments produce a tool error. "
        "In particular, write_file requires both path and nonempty content.\n"
        "Example:\n<tool_call>\n<function=terminal>\n<parameter=command>pwd</parameter>\n</function>\n</tool_call>\n"
        "For terminal tasks, use at least one tool that advances the task.\n"
        "When no further tool action is needed, give a brief final answer in the assistant message without a tool call."
    )


def _build_prompt_metadata(prompt_data: Dict[str, Any], prompt_index: int, model: str) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {}
    prompt_metadata = prompt_data.get("metadata")
    if isinstance(prompt_metadata, dict):
        metadata.update(prompt_metadata)
    for key in _PROMPT_METADATA_KEYS:
        if prompt_data.get(key) is not None:
            metadata[key] = prompt_data[key]
    metadata.update({
        "prompt_index": prompt_index,
        "timestamp": datetime.now().isoformat(),
        "model": model,
    })
    return metadata


def _parse_marker_reward(output: Any, marker: str) -> Optional[float]:
    """Last ``<marker><float>`` line in verifier output, or None when absent."""
    if not isinstance(output, str) or not marker:
        return None
    found: Optional[float] = None
    for line in output.splitlines():
        line = line.strip()
        if not line.startswith(marker):
            continue
        try:
            candidate = float(line[len(marker):].strip())
        except (TypeError, ValueError):
            continue
        if math.isfinite(candidate):
            found = candidate
    return found


def _verifier_metadata(verdict: Any, *, preserve_output: bool = False) -> Dict[str, Any]:
    """Normalize verifier diagnostics so callers can separate infra from task failure."""
    if not isinstance(verdict, dict):
        return {
            "passed": False,
            "status": "infra_error",
            "error": f"invalid verifier result: {verdict!r}",
        }

    exit_code = verdict.get("exit_code")
    output = str(verdict.get("output") or "")
    error = str(verdict.get("error") or "")
    status = str(verdict.get("status") or "").strip().lower()
    diagnostics = f"{output}\n{error}".lower()
    usable_exit_code = isinstance(exit_code, int) and not isinstance(exit_code, bool)
    container_infrastructure_markers = (
        "verifier assets unavailable",
        "no such file or directory",
        "cannot connect to the docker daemon",
        "docker: error",
        "oci runtime",
        "failed to create",
        "container not found",
        "tar: this does not look like a tar archive",
        "base64: invalid input",
    )
    network_infrastructure_markers = (
        "failed to download https://github.com/",
        "standard network error",
        "failure when receiving data from the peer",
    )
    is_infrastructure_error = (
        status in {"error", "disabled"}
        or not usable_exit_code
        or exit_code < 0
        or any(marker in diagnostics for marker in network_infrastructure_markers)
        or (
            exit_code == 125
            and any(marker in diagnostics for marker in container_infrastructure_markers)
        )
    )
    result = {
        "passed": exit_code == 0 if usable_exit_code else False,
        "exit_code": exit_code,
        "status": (
            "infra_error"
            if is_infrastructure_error
            else ("passed" if exit_code == 0 else "failed")
        ),
    }
    # Tail-keep, so a verifier that prints its verdict last still reports it. The
    # cap is raisable because callers that stream artifacts through the verifier
    # (patch export) need their header lines to survive too.
    output_limit = _coerce_int(os.getenv("HERMES_VERIFIER_OUTPUT_LIMIT"), 4000)
    output_limit = output_limit if output_limit > 0 else 4000
    if output:
        result["output"] = output if preserve_output else output[-output_limit:]
    if error:
        result["error"] = error[-output_limit:]
    if not result["passed"] and not is_infrastructure_error:
        result["reason"] = "verifier_command_failed"
    return result


def _assistant_content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: List[str] = []
        for part in content:
            if isinstance(part, str):
                if part:
                    chunks.append(part)
                continue
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str) and text:
                    chunks.append(text)
                    continue
                if isinstance(text, dict) and isinstance(text.get("value"), str) and text["value"]:
                    chunks.append(text["value"])
                    continue
                part_type = part.get("type")
                if part_type and part_type != "text":
                    try:
                        chunks.append(json.dumps(part, ensure_ascii=False))
                    except TypeError:
                        chunks.append(str(part))
                continue

            text = getattr(part, "text", None)
            if isinstance(text, str) and text:
                chunks.append(text)
                continue
            if isinstance(text, dict) and isinstance(text.get("value"), str) and text["value"]:
                chunks.append(text["value"])
                continue
            part_type = getattr(part, "type", None)
            if part_type and part_type != "text":
                chunks.append(str(part))
        return "\n".join(chunk for chunk in chunks if chunk).strip()

    try:
        return json.dumps(content, ensure_ascii=False)
    except TypeError:
        return str(content)


def _message_field(message: Any, *keys: str) -> Any:
    for key in keys:
        value = getattr(message, key, None)
        if value is not None:
            return value
        if isinstance(message, dict) and message.get(key) is not None:
            return message.get(key)

    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        for key in keys:
            if extra.get(key) is not None:
                return extra.get(key)

    raw = getattr(message, "__dict__", None)
    if isinstance(raw, dict):
        for key in keys:
            if raw.get(key) is not None:
                return raw.get(key)

    dump = getattr(message, "model_dump", None)
    if callable(dump):
        try:
            data = dump()
        except Exception:
            data = None
        if isinstance(data, dict):
            for key in keys:
                if data.get(key) is not None:
                    return data.get(key)
    return None


def _assistant_reasoning_text(message: Any) -> str:
    reasoning = _message_field(
        message,
        "reasoning_content",
        "reasoning",
        "thinking_content",
        "thinking",
    )
    return _assistant_content_text(reasoning).strip()


def _render_assistant_message_text(message: Any) -> tuple[str, str, str]:
    """Return (rendered_text, content_text, reasoning_text) for assistant output.

    vLLM reasoning parsers expose Qwen thinking as ``reasoning_content`` and
    remove it from ``content``.  Hermes XML rollouts must still train on that
    generated thinking text, so reconstruct the Qwen assistant text here.
    """

    content_text = _assistant_content_text(_message_field(message, "content")).strip()
    reasoning_text = _assistant_reasoning_text(message)
    if reasoning_text and "<think>" not in content_text:
        rendered = f"<think>\n{reasoning_text}\n</think>"
        if content_text:
            rendered = f"{rendered}\n{content_text}"
        return rendered, content_text, reasoning_text
    return content_text, content_text, reasoning_text


def _completion_token_count(response: Any, fallback_text: str = "") -> int:
    usage = getattr(response, "usage", None)
    if usage is not None:
        completion_tokens = getattr(usage, "completion_tokens", None)
        if completion_tokens is None and isinstance(usage, dict):
            completion_tokens = usage.get("completion_tokens")
        if completion_tokens is not None:
            return max(0, _coerce_int(completion_tokens, 0))

    # vLLM/OpenAI-compatible endpoints normally return usage.  This fallback is only
    # for endpoints that omit it; approximate tokens so the total rollout budget still
    # bounds pathological long generations.
    text = fallback_text or ""
    return max(1, len(text) // 4) if text else 0


def _new_policy_usage() -> Dict[str, float]:
    return {
        "api_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "request_seconds": 0.0,
    }


def _usage_value(usage: Any, key: str) -> int:
    if usage is None:
        return 0
    value = getattr(usage, key, None)
    if value is None and isinstance(usage, dict):
        value = usage.get(key)
    return max(0, _coerce_int(value, 0)) if value is not None else 0


def _policy_usage_from_response(response: Any) -> Dict[str, int]:
    usage = getattr(response, "usage", None)
    prompt_tokens = _usage_value(usage, "prompt_tokens")
    completion_tokens = _usage_value(usage, "completion_tokens")
    total_tokens = _usage_value(usage, "total_tokens") or (prompt_tokens + completion_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _record_policy_usage(policy_usage: Dict[str, float], response: Any, elapsed_seconds: float) -> None:
    usage = _policy_usage_from_response(response)
    policy_usage["api_calls"] += 1
    policy_usage["prompt_tokens"] += usage["prompt_tokens"]
    policy_usage["completion_tokens"] += usage["completion_tokens"]
    policy_usage["total_tokens"] += usage["total_tokens"]
    policy_usage["request_seconds"] += max(0.0, float(elapsed_seconds))


def _truncate_tool_response_text(text: str, max_chars: Optional[int], side: str) -> str:
    if not max_chars or max_chars <= 0 or len(text) <= max_chars:
        return text

    removed = len(text) - max_chars
    marker = f"...<truncated {removed} chars>..."
    content_chars = max_chars - len(marker)
    if content_chars <= 0:
        return marker[:max_chars]
    if side == "left":
        return text[:content_chars] + marker
    if side == "right":
        return marker + text[-content_chars:]

    left_chars = content_chars // 2
    right_chars = content_chars - left_chars
    return text[:left_chars] + marker + text[-right_chars:]


def _rollout_result(
    *,
    success: bool,
    prompt_index: int,
    task_id: str,
    trajectory: List[Dict[str, str]],
    completed: bool,
    partial: bool,
    api_calls: int,
    toolsets_used: List[str],
    tool_stats: Dict[str, Dict[str, int]],
    metadata: Dict[str, Any],
    runner: str,
    end_reason: Optional[str] = None,
    error: Optional[str] = None,
    reward: Optional[float] = None,
    score: Optional[float] = None,
) -> Dict[str, Any]:
    payload = {
        "success": success,
        "prompt_index": prompt_index,
        "task_id": task_id,
        "conversations": trajectory,
        "completed": completed,
        "partial": partial,
        "api_calls": api_calls,
        "toolsets_used": toolsets_used,
        "tool_stats": tool_stats,
        "metadata": metadata,
        "runner": runner,
    }
    if end_reason is not None:
        payload["end_reason"] = end_reason
    if error is not None:
        payload["error"] = error
    if reward is not None:
        payload["reward"] = reward
    if score is not None:
        payload["score"] = score
    return payload


def _tool_wait_timeout(result):
    if not isinstance(result, dict):
        return False
    if result.get('timeout') is True:
        return True
    # exit 124 alone can be an ordinary program exit; require the terminal's
    # timeout marker as well, not arbitrary occurrences of the word timeout.
    return result.get('exit_code') == 124 and (
        bool(re.match(r'^Command timed out after [0-9.]+ seconds$', str(result.get('error', ''))))
        or bool(re.search(r'\[Command timed out after [0-9.]+s\]\s*$', str(result.get('output', '')))))


def _tool_stats_success(content: Any) -> bool:
    data = _safe_json_loads(content)
    if isinstance(data, dict):
        if data.get("success") is False:
            return False
        if data.get("error") is not None:
            return False
        inner = data.get("content")
        if isinstance(inner, dict) and inner.get("error") is not None:
            return False
    return True


def _safe_model_error(exc, config):
    text = f"{type(exc).__name__}: {exc}"
    key = config.get('api_key')
    return text.replace(key, '[REDACTED]') if isinstance(key, str) and key and key != 'EMPTY' else text
