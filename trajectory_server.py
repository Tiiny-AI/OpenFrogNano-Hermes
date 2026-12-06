#!/usr/bin/env python3
"""HTTP server for collecting Hermes agent rollouts on demand.

The server is intentionally small and stateless: KDFlow or another trainer sends
task rows plus the current policy endpoint, and the server returns Hermes-format
trajectories without writing batch files.  It can run next to the training job or
on a separate machine that owns the sandbox/runtime environment.
"""

from __future__ import annotations

import ast
import contextlib
from copy import deepcopy
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlparse

import fire
import httpx
from openai import OpenAI, APITimeoutError

from model_tools import get_tool_definitions, handle_function_call
from toolset_distributions import sample_toolsets_from_distribution, validate_distribution
from trajectory_inputs import VISIBLE_REASONING_PROMPT, _api_key_from_env, _merge_prompts
from trajectory_submission import (
    ARTIFACT_SUBMISSION_PROTOCOLS, SUBMIT_TOOL, submission_error, submission_spec, validate_capture,
)

# Installed by the service's concrete consumer, never by request/model fields.
_artifact_submission_validator = None


logger = logging.getLogger(__name__)

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8765
DEFAULT_MODEL_BASE_URL = "http://127.0.0.1:30000/v1"
DEFAULT_MODEL = "hermes-policy"
# microsoft/FrogNano, commit 880dc674c075d7425908757b334eaca7c9e3185f,
# frognano/harness/leaf/tools.py::SYSTEM_PROMPT; third sentence strengthens verification.
DEFAULT_SYSTEM_PROMPT = (
    "You are a software-engineering agent working in a checked-out repository.\n"
    "Use the available tools to inspect files, make focused edits, and run commands.\n"
    "Solve the task and verify the changes: run relevant existing tests, add focused tests or an assertion-based reproduction script when coverage is missing, and fix any related failures before finishing. Briefly report the changes and verification results."
)
MAX_REQUEST_BYTES = 4_000_000
_VALID_TASK_CONTRACTS = {"auto", "legacy", "on_policy"}
_VALID_REWARD_MODES = {"verifier", "none"}
_PROMPT_METADATA_KEYS = (
    "task_id",
    "rollout_id",
    "source",
    "environment_id",
    "docker_image",
    "cwd",
    "difficulty",
    "tags",
    "expected_artifacts",
)
_ON_POLICY_TASK_HINT_KEYS = ("environment_id", "docker_image", "source")
_TASK_CONTEXT_EXCLUDED_KEYS = frozenset((*_PROMPT_METADATA_KEYS, "prompt", "metadata", "image"))
_SANDBOX_TERMINAL_ENVS = frozenset({"docker", "modal", "singularity", "daytona"})
_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
# Prefix a shaped-reward verifier prints to report partial credit, e.g.
# "REBENCH_REWARD=0.42".  Only consulted when verifier.shaped_reward is true.
DEFAULT_REWARD_MARKER = "REBENCH_REWARD="
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})

# Environment variables are process-global, but trainer-driven rollout requests use
# the same terminal/runtime settings. Do not serialize whole rollout requests on this;
# applying the same managed env per request is enough and lets multiple actor ranks
# call the policy server concurrently.
_ENV_LOCK = contextlib.nullcontext()
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_QWEN_FUNCTION_RE = re.compile(
    r"<\s*function\s*=\s*([^>\s]+)\s*>\s*(.*?)\s*<\s*/\s*function\s*>",
    re.DOTALL | re.IGNORECASE,
)
_QWEN_PARAMETER_RE = re.compile(
    r"<\s*parameter\s*=\s*([^>\s]+)\s*>(.*?)<\s*/\s*parameter\s*>",
    re.DOTALL | re.IGNORECASE,
)


def _configure_server_logging(log_level: str = "INFO") -> Optional[str]:
    normalized_level = str(log_level or "INFO").strip().upper() or "INFO"
    level = getattr(logging, normalized_level, logging.INFO)
    root = logging.getLogger()

    has_console_handler = any(
        isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)
        for handler in root.handlers
    )
    if not has_console_handler:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        root.addHandler(console_handler)

    if root.level == logging.NOTSET or root.level > level:
        root.setLevel(level)

    try:
        from hermes_logging import setup_logging

        log_dir = setup_logging(log_level=normalized_level)
        return str(log_dir)
    except Exception:
        logger.exception("Failed to configure Hermes file logging for trajectory server")
        return None


def _json_dumps(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _jsonish_loads(value: str) -> Any:
    """Parse JSON, falling back to Python literal syntax for older prompts."""
    text = (value or "").strip()
    if not text:
        raise ValueError("empty tool_call block")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


def _safe_json_loads(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped.startswith(("{", "[")):
        return value
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_float(value: Any, default: Optional[float]) -> Optional[float]:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _resolve_command_timeout(payload: Dict[str, Any]) -> int:
    server_default = _coerce_int(
        os.getenv("HERMES_COMMAND_TIMEOUT") or os.getenv("TERMINAL_TIMEOUT"),
        180,
    )
    command_timeout = _coerce_int(payload.get("command_timeout"), server_default)
    server_cap = os.getenv("HERMES_MAX_COMMAND_TIMEOUT") or os.getenv("HERMES_TRAJECTORY_MAX_COMMAND_TIMEOUT")
    if server_cap:
        command_timeout = min(command_timeout, _coerce_int(server_cap, command_timeout))
    return max(1, command_timeout)


def _resolve_tool_call_timeout(payload: Dict[str, Any], command_timeout: int) -> float:
    server_default = _coerce_float(
        os.getenv("HERMES_TOOL_CALL_TIMEOUT") or os.getenv("HERMES_MAX_TOOL_CALL_SECONDS"),
        float(command_timeout),
    )
    tool_timeout = _coerce_float(payload.get("tool_call_timeout"), server_default)
    server_cap = os.getenv("HERMES_MAX_TOOL_CALL_TIMEOUT") or os.getenv("HERMES_TRAJECTORY_MAX_TOOL_CALL_TIMEOUT")
    if server_cap:
        cap = _coerce_float(server_cap, tool_timeout)
        if cap is not None and tool_timeout is not None:
            tool_timeout = min(tool_timeout, cap)
    return max(1.0, float(tool_timeout or command_timeout))


def _resolve_request_timeout(payload: Dict[str, Any]) -> float:
    server_default = _coerce_float(
        os.getenv("HERMES_REQUEST_TIMEOUT") or os.getenv("HERMES_API_TIMEOUT"),
        1800.0,
    )
    request_timeout = _coerce_float(payload.get("request_timeout"), server_default)
    server_cap = os.getenv("HERMES_MAX_REQUEST_TIMEOUT") or os.getenv("HERMES_TRAJECTORY_MAX_REQUEST_TIMEOUT")
    if server_cap:
        cap = _coerce_float(server_cap, request_timeout)
        if cap is not None and request_timeout is not None:
            request_timeout = min(request_timeout, cap)
    return max(1.0, float(request_timeout or 1800.0))


def _first_present(payload: Dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in payload and payload.get(key) is not None:
            return payload.get(key)
    return None


def _resolve_optional_positive_int(
    payload: Dict[str, Any],
    keys: Iterable[str],
    *,
    default_env_keys: Iterable[str] = (),
    cap_env_keys: Iterable[str] = (),
) -> Optional[int]:
    # Explicit null disables this budget; omission still uses server defaults.
    keys = tuple(keys)
    for key in keys:
        if key in payload:
            if payload[key] is None:
                return None
            break
    raw_value = _first_present(payload, keys)
    if raw_value is None:
        for env_key in default_env_keys:
            env_value = os.getenv(env_key)
            if env_value:
                raw_value = env_value
                break
    if raw_value is None:
        return None

    value = _coerce_int(raw_value, 0)
    if value <= 0:
        return None

    for env_key in cap_env_keys:
        cap_value = os.getenv(env_key)
        if not cap_value:
            continue
        cap = _coerce_int(cap_value, value)
        if cap > 0:
            value = min(value, cap)
            break
    return max(1, value)


def _coerce_bool(value: Any, default: Optional[bool] = None) -> Optional[bool]:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _TRUE_STRINGS:
            return True
        if normalized in _FALSE_STRINGS:
            return False
    return default


def _parse_preloaded_skills(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        raw_items = value
    else:
        raw_items = [value]

    skills: List[str] = []
    seen: set[str] = set()
    for item in raw_items:
        skill = str(item or "").strip()
        if not skill or skill in seen:
            continue
        seen.add(skill)
        skills.append(skill)
    return skills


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


def _run_patch_export(export: Any, task_id: str, timeout: int, *, cwd: str = "/") -> Dict[str, Any]:
    """Read the artifact intact; model-facing terminal output limits do not apply."""
    from tools.terminal_tool import get_active_env, terminal_tool

    if not isinstance(export, dict) or not isinstance(export.get("command"), str):
        raise ValueError("patch_export.command must be a string")
    stdin_data = export.get("stdin_data")
    if stdin_data is not None and not isinstance(stdin_data, str):
        raise ValueError("patch_export.stdin_data must be a string or null")
    env = get_active_env(task_id)
    if env is None:
        # A trajectory may finish without using a tool. Initialize its configured
        # sandbox through the normal path, including the task's Conda bootstrap.
        initialized = _safe_json_loads(terminal_tool("true", timeout=timeout, task_id=task_id))
        if initialized.get("exit_code") != 0:
            verdict = _verifier_metadata(initialized)
            if _tool_wait_timeout(initialized):
                verdict['wait_timeout'] = True
            return verdict
        env = get_active_env(task_id)
        if env is None:
            raise RuntimeError("patch export environment was not initialized")
    # The policy may delete its current directory. Start in the configured task
    # directory so the shell wrapper can reach the export command at all.
    execution = dict(cwd=cwd, timeout=timeout, bounded_capture=False, require_complete_output=True)
    if stdin_data is not None:
        execution["stdin_data"] = stdin_data
    result = env.execute(export["command"], **execution)
    wait_timeout = _tool_wait_timeout(dict(result, exit_code=result.get('returncode')))
    if result.get("output_complete") is False or result.get("error"):
        verdict = {
            "passed": False, "status": "infra_error", "exit_code": result.get("returncode"),
            "output": result.get("output", ""),
            "error": result.get("error") or "Patch export output capture did not complete",
        }
    else:
        verdict = _verifier_metadata(
            {"exit_code": result.get("returncode"), "output": result.get("output"),
             "error": result.get("error")},
            preserve_output=True,
        )
    if wait_timeout:
        verdict['wait_timeout'] = True
    return verdict


def _normalize_optional_string(value: Any) -> Optional[str]:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _task_setting(prompt_data: Dict[str, Any], key: str) -> Any:
    if key in prompt_data:
        return prompt_data.get(key)

    metadata = prompt_data.get("metadata")
    if not isinstance(metadata, dict):
        return None
    if key in metadata:
        return metadata.get(key)

    task_context = metadata.get("task_context")
    if isinstance(task_context, dict) and key in task_context:
        return task_context.get(key)
    return None


def _task_requires_tool_execution(prompt_data: Dict[str, Any], config: Dict[str, Any]) -> bool:
    forced_requires = _coerce_bool(config.get("require_tool_execution"), None)
    if forced_requires is not None:
        return forced_requires

    answer_only = _coerce_bool(_task_setting(prompt_data, "answer_only"), None)
    if answer_only is None:
        answer_only = _coerce_bool(_task_setting(prompt_data, "allow_answer_only"), None)
    if answer_only is True:
        return False

    explicit_requires = _coerce_bool(_task_setting(prompt_data, "requires_tool_execution"), None)
    if explicit_requires is not None:
        return explicit_requires

    return (
        str(config.get("task_contract") or "legacy").strip().lower() == "on_policy"
        and str(config.get("distribution") or "").strip().lower() == "terminal_only"
    )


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


def _new_rollout_progress_status(num_tasks: int, runner: str, model: str, base_url: str) -> Dict[str, Any]:
    started = time.time()
    return {
        "num_tasks": num_tasks,
        "runner": runner,
        "model": model,
        "base_url": base_url,
        "started": started,
        "active_tasks": 0,
        "finished_tasks": 0,
        "failed_tasks": 0,
        "api_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "request_seconds": 0.0,
        "last_log_time": started,
        "last_log_completion_tokens": 0,
        "lock": threading.Lock(),
        "stop_event": threading.Event(),
    }


def _record_rollout_task_started(status: Optional[Dict[str, Any]]) -> None:
    if status is None:
        return
    with status["lock"]:
        status["active_tasks"] += 1


def _record_rollout_task_finished(status: Optional[Dict[str, Any]], success: bool) -> None:
    if status is None:
        return
    with status["lock"]:
        status["active_tasks"] = max(0, status["active_tasks"] - 1)
        status["finished_tasks"] += 1
        if not success:
            status["failed_tasks"] += 1


def _record_rollout_policy_usage(status: Optional[Dict[str, Any]], response: Any, elapsed_seconds: float) -> None:
    if status is None:
        return
    usage = _policy_usage_from_response(response)
    with status["lock"]:
        status["api_calls"] += 1
        status["prompt_tokens"] += usage["prompt_tokens"]
        status["completion_tokens"] += usage["completion_tokens"]
        status["total_tokens"] += usage["total_tokens"]
        status["request_seconds"] += max(0.0, float(elapsed_seconds))


def _log_rollout_progress(status: Dict[str, Any], *, final: bool = False) -> None:
    now = time.time()
    with status["lock"]:
        wall_seconds = max(1e-6, now - status["started"])
        interval_seconds = max(1e-6, now - status["last_log_time"])
        completion_tokens = int(status["completion_tokens"])
        recent_completion_tps = (completion_tokens - int(status["last_log_completion_tokens"])) / interval_seconds
        wall_completion_tps = completion_tokens / wall_seconds
        api_completion_tps = completion_tokens / max(1e-6, float(status["request_seconds"]))
        if not final:
            status["last_log_time"] = now
            status["last_log_completion_tokens"] = completion_tokens
        snapshot = {
            "runner": status["runner"],
            "model": status["model"],
            "base_url": status["base_url"],
            "num_tasks": status["num_tasks"],
            "active_tasks": status["active_tasks"],
            "finished_tasks": status["finished_tasks"],
            "failed_tasks": status["failed_tasks"],
            "api_calls": status["api_calls"],
            "prompt_tokens": status["prompt_tokens"],
            "completion_tokens": completion_tokens,
            "total_tokens": status["total_tokens"],
            "request_seconds": status["request_seconds"],
            "wall_seconds": wall_seconds,
            "recent_completion_tps": recent_completion_tps,
            "wall_completion_tps": wall_completion_tps,
            "api_completion_tps": api_completion_tps,
        }
    prefix = "Trajectory rollout final" if final else "Trajectory rollout progress"
    logger.info(
        "%s runner=%s tasks=%d/%d active=%d failed=%d api_calls=%d prompt_tokens=%d completion_tokens=%d total_tokens=%d wall_seconds=%.2f request_seconds=%.2f recent_completion_tps=%.2f wall_completion_tps=%.2f api_completion_tps=%.2f model=%s base_url=%s",
        prefix,
        snapshot["runner"],
        snapshot["finished_tasks"],
        snapshot["num_tasks"],
        snapshot["active_tasks"],
        snapshot["failed_tasks"],
        snapshot["api_calls"],
        snapshot["prompt_tokens"],
        snapshot["completion_tokens"],
        snapshot["total_tokens"],
        snapshot["wall_seconds"],
        snapshot["request_seconds"],
        snapshot["recent_completion_tps"],
        snapshot["wall_completion_tps"],
        snapshot["api_completion_tps"],
        snapshot["model"],
        snapshot["base_url"],
    )


def _start_rollout_progress_logger(status: Dict[str, Any], interval_seconds: float) -> threading.Thread:
    def run() -> None:
        stop_event = status["stop_event"]
        while not stop_event.wait(interval_seconds):
            _log_rollout_progress(status)

    thread = threading.Thread(target=run, name="hermes-rollout-progress", daemon=True)
    thread.start()
    return thread


def _content_has_image_input(content: Any) -> bool:
    if not isinstance(content, list):
        return False
    for part in content:
        if not isinstance(part, dict):
            continue
        part_type = str(part.get("type") or "").strip().lower()
        if part_type in {"image_url", "input_image"}:
            return True
    return False


def _task_has_image_input(prompt_data: Dict[str, Any]) -> bool:
    if prompt_data.get("image_path"):
        return True
    explicit_content = prompt_data.get("user_content")
    if explicit_content is None:
        explicit_content = prompt_data.get("user_message")
    return _content_has_image_input(explicit_content)


def _task_declares_multimodal(prompt_data: Dict[str, Any]) -> bool:
    metadata = prompt_data.get("metadata")
    if not isinstance(metadata, dict):
        return False

    modality = str(metadata.get("modality") or "").strip().lower()
    if "image" in modality:
        return True

    image_delivery = str(metadata.get("image_delivery") or "").strip().lower()
    if image_delivery in {"inline_data_url", "remote_url"}:
        return True

    required_toolsets = metadata.get("required_toolsets")
    if isinstance(required_toolsets, (list, tuple, set)):
        return any(str(tool).strip().lower() == "vision" for tool in required_toolsets)

    return False


def _coerce_task_input(task: Any, prompt_index: int) -> Dict[str, Any]:
    if isinstance(task, str):
        return {"prompt": task, "task_id": f"task_{prompt_index}"}
    if isinstance(task, dict):
        return dict(task)
    raise ValueError(f"Unsupported task at index {prompt_index}: {type(task)}")


def _resolve_task_contract(prompt_data: Dict[str, Any], configured_contract: str) -> str:
    contract = str(configured_contract or "auto").strip().lower()
    if contract not in _VALID_TASK_CONTRACTS:
        raise ValueError(
            f"Unknown task contract: {contract}. Expected one of {sorted(_VALID_TASK_CONTRACTS)}"
        )
    if contract != "auto":
        return contract

    for key in _ON_POLICY_TASK_HINT_KEYS:
        value = prompt_data.get(key)
        if isinstance(value, str) and value.strip():
            return "on_policy"
        if value not in (None, "", [], {}, ()):
            return "on_policy"
    return "legacy"


def _best_effort_task_envelope(
    prompt_data: Dict[str, Any],
    prompt_index: int,
    task_contract: str = "legacy",
) -> Dict[str, Any]:
    envelope = dict(prompt_data)
    envelope["task_id"] = _normalize_optional_string(envelope.get("task_id")) or f"task_{prompt_index}"
    envelope["prompt"] = str(envelope.get("prompt") or "")

    raw_metadata = envelope.get("metadata")
    metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
    task_context = metadata.get("task_context")
    if not isinstance(task_context, dict):
        task_context = {}

    legacy_image = envelope.pop("image", None)
    if legacy_image is not None:
        task_context["legacy_image_field"] = legacy_image

    for key, value in prompt_data.items():
        if key not in _TASK_CONTEXT_EXCLUDED_KEYS and value is not None:
            task_context[key] = value

    if task_context:
        metadata["task_context"] = task_context
    metadata.setdefault("task_contract", task_contract)
    envelope["metadata"] = metadata
    return envelope


def _normalize_task(prompt_data: Dict[str, Any], prompt_index: int, config: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(prompt_data)
    task_contract = _resolve_task_contract(normalized, str(config.get("task_contract") or "auto"))

    prompt = str(normalized.get("prompt") or "")
    if not prompt.strip():
        raise ValueError("Task is missing a non-empty prompt")
    normalized["prompt"] = prompt

    raw_task_id = _normalize_optional_string(normalized.get("task_id"))
    if task_contract == "on_policy" and not raw_task_id:
        raise ValueError(f"On-policy task at index {prompt_index} must include a non-empty task_id")
    normalized["task_id"] = raw_task_id or f"task_{prompt_index}"

    for key in ("rollout_id", "source", "environment_id", "docker_image", "cwd"):
        value = _normalize_optional_string(normalized.get(key))
        if value is None:
            normalized.pop(key, None)
        else:
            normalized[key] = value

    raw_metadata = normalized.get("metadata")
    if raw_metadata is None:
        metadata: Dict[str, Any] = {}
    elif isinstance(raw_metadata, dict):
        metadata = dict(raw_metadata)
    else:
        raise ValueError(f"Task metadata for {normalized['task_id']} must be an object when provided")

    task_context = metadata.get("task_context")
    if task_context is None:
        task_context = {}
    elif isinstance(task_context, dict):
        task_context = dict(task_context)
    else:
        raise ValueError(f"Task metadata.task_context for {normalized['task_id']} must be an object when provided")

    legacy_image = normalized.pop("image", None)
    if legacy_image is not None:
        task_context["legacy_image_field"] = legacy_image

    for key, value in prompt_data.items():
        if key not in _TASK_CONTEXT_EXCLUDED_KEYS and value is not None:
            task_context[key] = value

    if task_context:
        metadata["task_context"] = task_context
    metadata["task_contract"] = task_contract
    normalized["metadata"] = metadata

    if task_contract == "on_policy":
        if not normalized.get("environment_id"):
            raise ValueError(
                f"On-policy task {normalized['task_id']} must include a non-empty environment_id"
            )
        if not normalized.get("cwd"):
            raise ValueError(f"On-policy task {normalized['task_id']} must include a non-empty cwd")
        if config.get("terminal_env") in _SANDBOX_TERMINAL_ENVS and not normalized.get("docker_image"):
            raise ValueError(
                f"On-policy task {normalized['task_id']} must include docker_image when terminal_env={config['terminal_env']}"
            )
        if (
            config.get("reward_mode", "verifier") == "verifier"
            and str(config.get("runner") or "").strip().lower() in {"xml", "xml_tool_call", "hermes_xml"}
        ):
            verifier = _task_setting(normalized, "verifier")
            if not isinstance(verifier, dict) or not _normalize_optional_string(verifier.get("command")):
                raise ValueError(f"On-policy task {normalized['task_id']} must include verifier.command")
            rewards = {
                "pass": _coerce_float(verifier.get("pass_reward"), 1.0),
                "fail": _coerce_float(verifier.get("fail_reward"), 0.0),
            }
            if not all(value is not None and math.isfinite(value) for value in rewards.values()):
                raise ValueError(f"On-policy task {normalized['task_id']} verifier rewards must be finite numbers")
            normalized["verifier"] = {
                "command": _normalize_optional_string(verifier["command"]),
                **rewards,
                # Shaped reward: instead of mapping the exit code to pass/fail,
                # read a numeric reward the verifier prints as "<marker><float>".
                # The exit code then only distinguishes "graded" from infrastructure
                # failure, which lets a grader emit partial credit (e.g. fraction of
                # FAIL_TO_PASS tests fixed without regressing PASS_TO_PASS).
                "shaped": bool(_coerce_bool(verifier.get("shaped_reward"), False)),
                "marker": _normalize_optional_string(verifier.get("reward_marker")) or DEFAULT_REWARD_MARKER,
            }

    return normalized


def _parse_qwen_xml_tool_calls(block: str, *, id_prefix: str = "tool") -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for match in _QWEN_FUNCTION_RE.finditer(block or ""):
        name = str(match.group(1) or "").strip()
        body = match.group(2) or ""
        arguments: Dict[str, Any] = {}
        for param_match in _QWEN_PARAMETER_RE.finditer(body):
            key = str(param_match.group(1) or "").strip()
            if not key:
                continue
            raw_value = (param_match.group(2) or "").strip()
            arguments[key] = _safe_json_loads(raw_value)
        calls.append({
            "id": f"{id_prefix}_{len(calls)}",
            "name": name or "__invalid_tool_call__",
            "arguments": arguments,
            "raw": match.group(0).strip(),
        })
    return calls


def _parse_tool_calls(content: str) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    blocks = _TOOL_CALL_RE.findall(content or "")
    for index, block in enumerate(blocks):
        qwen_calls = _parse_qwen_xml_tool_calls(block, id_prefix=f"tool_{index}")
        if qwen_calls:
            calls.extend(qwen_calls)
            continue

        try:
            parsed = _jsonish_loads(block)
        except Exception as exc:
            calls.append({
                "id": f"tool_{index}",
                "name": "__invalid_tool_call__",
                "arguments": {},
                "parse_error": str(exc),
                "raw": block.strip(),
            })
            continue

        if isinstance(parsed, list):
            iterable = parsed
        else:
            iterable = [parsed]
        for item in iterable:
            if not isinstance(item, dict):
                calls.append({
                    "id": f"tool_{index}",
                    "name": "__invalid_tool_call__",
                    "arguments": {},
                    "parse_error": "tool_call block did not contain an object",
                    "raw": block.strip(),
                })
                continue
            name = str(item.get("name") or item.get("function") or "").strip()
            arguments = item.get("arguments") or item.get("args") or {}
            if isinstance(arguments, str):
                try:
                    arguments = _jsonish_loads(arguments)
                except Exception:
                    arguments = {"raw": arguments}
            if not isinstance(arguments, dict):
                arguments = {"value": arguments}
            calls.append({
                "id": str(item.get("id") or f"tool_{len(calls)}"),
                "name": name or "__invalid_tool_call__",
                "arguments": arguments,
                "raw": block.strip(),
            })

    if not calls and not blocks:
        calls.extend(_parse_qwen_xml_tool_calls(content or ""))
    return calls


def _tool_response_xml(tool_call_id: str, name: str, content: Any) -> str:
    return "<tool_response>\n" + json.dumps({
        "tool_call_id": tool_call_id,
        "name": name,
        "content": content,
    }, ensure_ascii=False) + "\n</tool_response>"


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


def _tool_call_xml(name: str, arguments: Dict[str, Any]) -> str:
    parameter_lines: List[str] = []
    for key, value in (arguments or {}).items():
        if isinstance(value, str):
            text_value = value
        else:
            text_value = json.dumps(value, ensure_ascii=False)
        parameter_lines.append(f"<parameter={key}>{text_value}</parameter>")
    parameters = "\n".join(parameter_lines)
    if parameters:
        parameters = f"\n{parameters}\n"
    return f"<tool_call>\n<function={name}>{parameters}</function>\n</tool_call>"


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


def _normalize_openai_tool_calls(message_tool_calls: Any) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for index, raw_call in enumerate(message_tool_calls or []):
        function = getattr(raw_call, "function", None)
        if function is None and isinstance(raw_call, dict):
            function = raw_call.get("function") or {}

        tool_call_id = getattr(raw_call, "id", None)
        if tool_call_id is None and isinstance(raw_call, dict):
            tool_call_id = raw_call.get("id")
        tool_call_id = str(tool_call_id or f"tool_{index}")

        name = getattr(function, "name", None)
        if name is None and isinstance(function, dict):
            name = function.get("name")
        if name is None and isinstance(raw_call, dict):
            name = raw_call.get("name")

        raw_arguments = getattr(function, "arguments", None)
        if raw_arguments is None and isinstance(function, dict):
            raw_arguments = function.get("arguments")
        if raw_arguments is None and isinstance(raw_call, dict):
            raw_arguments = raw_call.get("arguments") or raw_call.get("args") or {}

        parsed_arguments: Dict[str, Any]
        parse_error: Optional[str] = None
        if isinstance(raw_arguments, str):
            try:
                parsed = _jsonish_loads(raw_arguments)
                parsed_arguments = parsed if isinstance(parsed, dict) else {"value": parsed}
            except Exception as exc:
                parsed_arguments = {}
                parse_error = str(exc)
        elif isinstance(raw_arguments, dict):
            parsed_arguments = raw_arguments
        elif raw_arguments is None:
            parsed_arguments = {}
        else:
            parsed_arguments = {"value": raw_arguments}

        call = {
            "id": tool_call_id,
            "name": str(name or "__invalid_tool_call__").strip() or "__invalid_tool_call__",
            "arguments": parsed_arguments,
            "raw": raw_arguments if isinstance(raw_arguments, str) else json.dumps(raw_arguments, ensure_ascii=False),
        }
        if parse_error is not None:
            call["name"] = "__invalid_tool_call__"
            call["parse_error"] = parse_error
        calls.append(call)
    return calls


def _serialize_openai_tool_calls(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "id": call["id"],
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(call.get("arguments") or {}, ensure_ascii=False),
            },
        }
        for call in tool_calls
    ]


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


def _execute_tool_calls(
    tool_calls: List[Dict[str, Any]],
    *,
    enabled_tool_names: List[str],
    task_id: str,
    tool_stats: Dict[str, Dict[str, int]],
    max_tool_response_length: Optional[int] = None,
    tool_response_truncate_side: str = "middle",
    stop_on_timeout: bool = False,
) -> tuple[List[str], List[Dict[str, str]], int]:
    tool_responses: List[str] = []
    tool_messages: List[Dict[str, str]] = []
    executed_tool_calls = 0

    for call in tool_calls:
        tool_name = call["name"]
        tool_call_id = call["id"]
        tool_stats.setdefault(tool_name, {"count": 0, "success": 0, "failure": 0})
        tool_stats[tool_name]["count"] += 1

        if tool_name == "__invalid_tool_call__" or tool_name not in enabled_tool_names:
            result_content: Any = {
                "error": call.get("parse_error") or f"Tool {tool_name!r} is not available",
                "raw": call.get("raw"),
            }
            result_message_content = json.dumps(result_content, ensure_ascii=False)
            tool_stats[tool_name]["failure"] += 1
        else:
            executed_tool_calls += 1
            network_feedback = None
            if tool_name in {"terminal", "process"}:
                from tools.terminal_tool import get_active_env, resolve_task_overrides

                network_feedback = resolve_task_overrides(task_id).get("rollout_network_feedback")
            if network_feedback is not None:
                tool_started = time.time()
            result = handle_function_call(
                tool_name,
                call.get("arguments") or {},
                task_id=task_id,
                tool_call_id=tool_call_id,
                enabled_tools=enabled_tool_names,
            )
            original_content = result_content = _safe_json_loads(result)
            result_message_content = result if isinstance(result, str) else json.dumps(result_content, ensure_ascii=False)
            if _tool_stats_success(result_content):
                tool_stats[tool_name]["success"] += 1
                result_message_content = _truncate_tool_response_text(
                    result_message_content,
                    max_tool_response_length,
                    tool_response_truncate_side,
                )
                result_content = _safe_json_loads(result_message_content)
            else:
                tool_stats[tool_name]["failure"] += 1
            if network_feedback is not None:
                env = get_active_env(task_id)
                # A quiet or failed command can finish just before its access-log line arrives.
                grace = (tool_name == "terminal" and isinstance(original_content, dict)
                         and (not original_content.get("output") or original_content.get("exit_code") != 0))
                hosts = network_feedback.collect(getattr(env, "_container_id", None), tool_started, grace=grace)
                if hosts:
                    if not isinstance(result_content, dict):
                        result_content = {"output": result_content}
                        if isinstance(original_content, dict) and "exit_code" in original_content:
                            result_content["exit_code"] = original_content["exit_code"]
                    result_content = {
                        **result_content,
                        "network_policy_denials": {
                            "hosts": hosts,
                            "message": "This sandbox's outbound network policy blocked requests to these hosts.",
                        },
                    }
                    result_message_content = json.dumps(result_content, ensure_ascii=False)

        tool_responses.append(_tool_response_xml(tool_call_id, tool_name, result_content))
        tool_messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": result_message_content,
        })
        if stop_on_timeout and _tool_wait_timeout(result_content):
            break

    return tool_responses, tool_messages, executed_tool_calls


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


def _rollout_pip_indexes() -> Dict[str, str]:
    configured_env = json.loads(os.getenv("TERMINAL_DOCKER_ENV", "{}"))
    if not isinstance(configured_env, dict):
        raise ValueError("TERMINAL_DOCKER_ENV must be a JSON object")
    return {key: configured_env[key] for key in ("PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL")
            if key in configured_env}


def _register_task_environment(prompt_data: Dict[str, Any], task_id: str) -> Optional[Dict[str, Any]]:
    container_image = prompt_data.get("docker_image")
    prepared = prompt_data.get("prepared_environment")
    prepared_audit = None
    if prepared is not None:
        from swe_sandbox.consumer import ready_environment
        from swe_sandbox.offline_train import TrainingImageMissing
        try:
            receipt, startup, _ = ready_environment(
                prepared, container_image, prompt_data.get("base_commit"), prompt_data.get("cwd"))
        except TrainingImageMissing as exc:
            fallback = prompt_data.get('prepared_fallback')
            if not isinstance(fallback, dict) or set(fallback) != {'docker_init_command', 'patch_export'}:
                raise ValueError('Missing original training initialization for prepared-image fallback') from exc
            if not isinstance(fallback['docker_init_command'], str) or not fallback['docker_init_command'].strip():
                raise ValueError('Invalid original training initialization') from exc
            # Use this same mapping for final patch export too; do not retain an
            # exporter that expects /opt/frognano-prepared in an original image.
            prompt_data.update(fallback)
            prompt_data.pop('prepared_environment', None)
            prepared = None
            prepared_audit = dict(mode='original', fallback_reason=str(exc))
        else:
            if prompt_data.get("docker_init_command") != startup:
                raise ValueError("Prepared task must use the registered lightweight session start")
            container_image = receipt["image_id"]
            if prepared.get('mode') == 'offline_train':
                prepared_audit = dict(mode='offline_train', key=receipt['key'], image_id=receipt['image_id'])
    environment_id = prompt_data.get("environment_id")
    if prompt_data.get("rollout_network_policy") and not container_image:
        raise ValueError("Rollout network policy requires a Docker image")
    if not container_image and not prompt_data.get("cwd") and not environment_id:
        return
    from tools.terminal_tool import register_task_env_overrides

    overrides: Dict[str, Any] = {
        "container_persistent": False,
        "docker_persist_across_processes": False,
    }
    if prepared is not None:
        overrides["mount_hermes_resources"] = False
        overrides["docker_forward_env"] = []
        overrides["preserve_image_home"] = True
    if container_image:
        overrides.update({
            "docker_image": container_image,
            "modal_image": container_image,
            "singularity_image": f"docker://{container_image}",
            "daytona_image": container_image,
        })
    if prompt_data.get("cwd"):
        overrides["cwd"] = prompt_data["cwd"]
    if environment_id:
        overrides["environment_id"] = environment_id
    if "docker_init_command" in prompt_data:
        init_command = prompt_data["docker_init_command"]
        if not isinstance(init_command, str):
            raise ValueError("docker_init_command must be a string")
        overrides["docker_init_command"] = init_command
    # Per-task container knobs.  Benchmark images (e.g. SWE-rebench-V2) install
    # toolchains inside /root (/root/.cargo, /root/go, ...) which the default
    # non-persistent tmpfs overlay would hide, and multi-language test suites
    # need more than the 1 CPU / 5 GB default.  Only additive, validated keys.
    if isinstance(prompt_data.get("preserve_image_home"), bool):
        overrides["preserve_image_home"] = prompt_data["preserve_image_home"]
    volumes = prompt_data.get("docker_volumes")
    if isinstance(volumes, list) and volumes and all(isinstance(v, str) and v.strip() for v in volumes):
        overrides["docker_volumes"] = [v.strip() for v in volumes]
    for key, minimum in (("container_cpu", 1), ("container_memory", 256), ("container_disk", 1024)):
        value = prompt_data.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= minimum:
            overrides[key] = value
    metadata = prompt_data.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("task_context"), dict) and metadata["task_context"]:
        overrides["task_context"] = metadata["task_context"]
    if prompt_data.get("rollout_network_policy"):
        from rollout_network_feedback import RolloutNetworkFeedback
        from tools.environments.rollout_egress import policy_overrides

        policy_name = prompt_data["rollout_network_policy"]
        policy = policy_overrides(policy_name)
        # Carry only package-index settings into the isolated sandbox.
        for key, value in _rollout_pip_indexes().items():
            policy["docker_env"].setdefault(key, value)
        overrides.update(policy)
        feedback = RolloutNetworkFeedback.for_policy(policy_name, policy["docker_extra_args"][1])
        if feedback is not None:
            overrides["rollout_network_feedback"] = feedback
    register_task_env_overrides(task_id, overrides)
    return prepared_audit


def _cleanup_task_environment(task_id: str) -> None:
    try:
        from tools.terminal_tool import cleanup_vm
        # Rollout tasks are isolated; unlike interactive sessions, retain no sandbox.
        cleanup_vm(task_id, force_remove=True, wait=True)
    except Exception:
        logger.exception("Task environment cleanup deferred: %s", task_id)
    try:
        from tools.terminal_tool import clear_task_env_overrides
        clear_task_env_overrides(task_id)
    except Exception:
        pass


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


def _run_xml_tool_rollout(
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
    tools = get_tool_definitions(enabled_toolsets=selected_toolsets, quiet_mode=True)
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

    client = _openai_client(config)
    api_calls = 0
    completed = False
    length_truncated = False
    tool_stats: Dict[str, Dict[str, int]] = {}
    executed_tool_calls = 0
    repair_attempts_used = 0

    metadata["environment_task_id"] = environment_task_id
    prepared_audit = _register_task_environment(prompt_data, environment_task_id)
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
            _record_policy_usage(policy_usage, response, api_elapsed)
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
                remaining_generation_tokens -= _completion_token_count(response, content)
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

            tool_responses, tool_messages, executed_now = _execute_tool_calls(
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
            from tools.terminal_tool import terminal_tool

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
                metadata["patch_export"] = _run_patch_export(
                    export, environment_task_id, config["command_timeout"],
                    cwd=_task_setting(prompt_data, "cwd") or "/",
                )
        except Exception as exc:
            metadata["patch_export"] = {"status": "infra_error", "error": str(exc)}
            if config.get('timeout_as_failure') and isinstance(exc, (TimeoutError, httpx.TimeoutException)):
                metadata['patch_export']['wait_timeout'] = True
        finally:
            _cleanup_task_environment(environment_task_id)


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


def _run_openai_tool_rollout(
    prompt_index: int,
    prompt_data: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    from trajectory_inputs import _build_user_message

    prompt = str(prompt_data.get("prompt") or "")
    if not prompt.strip():
        raise ValueError("Task is missing a non-empty prompt")

    task_id = str(prompt_data.get("task_id") or f"trajectory-{uuid.uuid4().hex}")
    environment_task_id = str(prompt_data.get("rollout_id") or task_id)
    model = config["model"]
    validator = _artifact_submission_validator
    submission = (submission_spec(config['artifact_submission'], validator)
                  if config.get('artifact_submission') is not None else None)
    selected_toolsets = sample_toolsets_from_distribution(config["distribution"])
    tools = get_tool_definitions(enabled_toolsets=selected_toolsets, quiet_mode=True)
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

    client = _openai_client(config)
    responses_session = None
    if config.get("api_mode") == "responses":
        from trajectory_responses import ResponsesSession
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
    prepared_audit = _register_task_environment(prompt_data, environment_task_id)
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
            from trajectory_compression import TrajectoryCompression

            def record_summary(response, duration):
                nonlocal remaining_generation_tokens
                _record_policy_usage(policy_usage, response, duration)
                _record_rollout_policy_usage(config.get('_rollout_progress_status'), response, duration)
                content = getattr(response.choices[0].message, 'content', '') or ''
                spent = _completion_token_count(response, content)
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
            _record_policy_usage(policy_usage, response, api_elapsed)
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
                remaining_generation_tokens -= _completion_token_count(response, assistant_turn_text)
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
                            export = deepcopy(_run_patch_export(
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

            tool_responses, tool_messages, executed_now = _execute_tool_calls(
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
                metadata["patch_export"] = _run_patch_export(
                    export, environment_task_id, config["command_timeout"],
                    cwd=_task_setting(prompt_data, "cwd") or "/",
                )
        except Exception as exc:
            metadata["patch_export"] = {"status": "infra_error", "error": str(exc)}
        finally:
            _cleanup_task_environment(environment_task_id)


def _openai_client(config: Dict[str, Any]) -> OpenAI:
    trust_env = bool(config.get("model_trust_env", False))
    http_client = httpx.Client(
        trust_env=trust_env,
        timeout=config.get("request_timeout", 1800.0),
        # Retire idle connections before a local model facade's five-second
        # keep-alive close. Matching that deadline can race with socket reuse.
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=3.0),
    )
    return OpenAI(
        base_url=config["base_url"],
        api_key=config.get("api_key") or "EMPTY",
        timeout=config.get("request_timeout", 1800.0),
        http_client=http_client,
        **({"max_retries": 0} if config.get("api_mode") == "responses" or config.get('timeout_as_failure') else {}),
    )


def _resolve_model_call_limit(payload: Dict[str, Any]) -> Optional[int]:
    # Only explicit null disables the cap; omitted limits keep the old default.
    if "max_turns" in payload and payload["max_turns"] is None:
        runner = str(payload.get("runner") or payload.get("mode") or "xml_tool_call").lower()
        if runner not in {"openai", "openai_tool_call", "native_openai_tools", "sglang_openai"}:
            raise ValueError("An unlimited call count requires the OpenAI tool runner")
        seconds = _coerce_float(payload.get("max_time_seconds"), None)
        if seconds is None or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("An unlimited call count requires a positive episode time budget")
        return None
    return _coerce_int(payload.get("max_turns") or payload.get("max_iterations"), 12)


def _safe_model_error(exc, config):
    text = f"{type(exc).__name__}: {exc}"
    key = config.get('api_key')
    return text.replace(key, '[REDACTED]') if isinstance(key, str) and key and key != 'EMPTY' else text


def _build_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    runner = payload.get("runner") or payload.get("mode") or "xml_tool_call"
    timeout_as_failure = _coerce_bool(payload.get('timeout_as_failure'), False)
    tool_timeout_as_failure = _coerce_bool(payload.get('tool_timeout_as_failure'), timeout_as_failure)
    if (timeout_as_failure or tool_timeout_as_failure) and str(runner) not in {
            'xml', 'xml_tool_call', 'hermes_xml'}:
        raise ValueError('timeout_as_failure and tool_timeout_as_failure require the XML tool runner')
    api_mode = payload.get("api_mode", "chat_completions")
    if api_mode not in {"chat_completions", "responses"}:
        raise ValueError("api_mode must be chat_completions or responses")
    artifact_submission = None
    if 'artifact_submission' in payload:
        if str(runner).strip().lower() not in {
                'openai', 'openai_tool_call', 'native_openai_tools', 'sglang_openai'}:
            raise ValueError('artifact_submission requires the native OpenAI tool runner')
        artifact_submission = submission_spec(payload['artifact_submission'], _artifact_submission_validator)
    thinking = payload.get('thinking')
    if thinking is not None:
        if (type(thinking) is not bool or api_mode != 'chat_completions'
                or str(runner).strip().lower() not in {
                    'openai', 'openai_tool_call', 'native_openai_tools', 'sglang_openai'}):
            raise ValueError('thinking requires a boolean and the native Chat Completions runner')
        if thinking and (payload.get('reasoning_disabled') or payload.get('reasoning_effort') == 'none'):
            raise ValueError('thinking=true conflicts with disabled reasoning')
    if api_mode == "responses" and str(runner).strip().lower() not in {
        "openai", "openai_tool_call", "native_openai_tools", "sglang_openai"
    }:
        raise ValueError("Responses requires the OpenAI tool runner")
    base_url = (
        payload.get("model_base_url")
        or payload.get("base_url")
        or os.getenv("HERMES_TRAJECTORY_MODEL_BASE_URL")
        or DEFAULT_MODEL_BASE_URL
    )
    model = payload.get("model") or os.getenv("HERMES_TRAJECTORY_MODEL") or DEFAULT_MODEL
    api_key = (
        payload.get("model_api_key")
        or payload.get("api_key")
        or os.getenv("HERMES_TRAJECTORY_MODEL_API_KEY")
        or _api_key_from_env(str(base_url))
        or "EMPTY"
    )
    key_env = payload.get('model_api_key_env')
    if key_env is not None:
        if not isinstance(key_env, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key_env):
            raise ValueError('model_api_key_env must name an environment variable')
        if payload.get('model_api_key') is not None or payload.get('api_key') is not None:
            raise ValueError('Use a model API key or an environment reference, not both')
        api_key = os.environ.get(key_env)
        if not api_key or not api_key.strip() or any(ord(c) < 32 for c in api_key):
            raise ValueError(f'Model credential environment variable is missing or invalid: {key_env}')
    distribution = payload.get("distribution") or "terminal_only"
    if not validate_distribution(distribution):
        raise ValueError(f"Unknown tool distribution: {distribution}")

    task_contract = str(payload.get("task_contract") or payload.get("task_schema") or "auto").strip().lower()
    if task_contract not in _VALID_TASK_CONTRACTS:
        raise ValueError(
            f"Unknown task contract: {task_contract}. Expected one of {sorted(_VALID_TASK_CONTRACTS)}"
        )
    reward_mode = str(payload.get("reward_mode") or "verifier").strip().lower()
    if reward_mode not in _VALID_REWARD_MODES:
        raise ValueError(f"Unknown reward mode: {reward_mode}. Expected one of {sorted(_VALID_REWARD_MODES)}")

    ephemeral_system_prompt = payload.get("ephemeral_system_prompt")
    # Leaf is the default behavior prompt; the generic Agent mode is opt-in.
    # This flag controls prompt text, not the model's thinking configuration.
    if payload.get("visible_reasoning", False):
        ephemeral_system_prompt = _merge_prompts(VISIBLE_REASONING_PROMPT, ephemeral_system_prompt)

    reasoning_config = None
    if payload.get("reasoning_disabled"):
        reasoning_config = {"effort": "none"}
    elif payload.get("reasoning_effort"):
        reasoning_config = {"enabled": True, "effort": payload.get("reasoning_effort")}
    if payload.get('reasoning_summary') is not None:
        summary = payload['reasoning_summary']
        if api_mode != 'responses' or summary not in {'auto', 'concise', 'detailed'}:
            raise ValueError('reasoning_summary requires Responses and auto/concise/detailed')
        reasoning_config = dict(reasoning_config or {}, summary=summary)

    command_timeout = _resolve_command_timeout(payload)
    max_tokens = _resolve_optional_positive_int(
        payload,
        ("max_tokens", "model_max_tokens"),
        default_env_keys=("HERMES_TRAJECTORY_MAX_TOKENS", "HERMES_MAX_TOKENS"),
        cap_env_keys=("HERMES_TRAJECTORY_MAX_TOKENS_CAP", "HERMES_MAX_TOKENS_CAP"),
    )
    max_total_tokens = _resolve_optional_positive_int(
        payload,
        ("max_total_tokens", "max_response_tokens", "max_response_length", "response_length"),
        default_env_keys=("HERMES_TRAJECTORY_MAX_TOTAL_TOKENS", "HERMES_MAX_TOTAL_TOKENS"),
        cap_env_keys=("HERMES_TRAJECTORY_MAX_TOTAL_TOKENS_CAP", "HERMES_MAX_TOTAL_TOKENS_CAP"),
    )
    max_tool_response_length = max(
        0,
        _coerce_int(
            payload.get("max_tool_response_length", os.getenv("HERMES_MAX_TOOL_RESPONSE_LENGTH")),
            0,
        ),
    )
    tool_response_truncate_side = str(
        payload.get("tool_response_truncate_side")
        or os.getenv("HERMES_TOOL_RESPONSE_TRUNCATE_SIDE")
        or "middle"
    ).strip().lower()
    if tool_response_truncate_side not in {"left", "middle", "right"}:
        raise ValueError(
            "Unknown tool_response_truncate_side: "
            f"{tool_response_truncate_side}. Expected left, middle, or right"
        )
    from trajectory_compression import resolve_compression
    compression = resolve_compression(payload, runner, api_mode, max_tokens)
    return {
        "runner": payload.get("runner") or payload.get("mode") or "xml_tool_call",
        "api_mode": api_mode,
        "thinking": thinking,
        "artifact_submission": artifact_submission,
        "max_context_tokens": payload.get('max_context_tokens'),
        "compression": compression,
        "model": model,
        "base_url": str(base_url),
        "api_key": api_key,
        "distribution": distribution,
        "terminal_env": payload.get("terminal_env") or os.getenv("TERMINAL_ENV") or "docker",
        "command_timeout": command_timeout,
        "tool_call_timeout": _resolve_tool_call_timeout(payload, command_timeout),
        "max_turns": _resolve_model_call_limit(payload),
        "max_time_seconds": _coerce_float(payload.get("max_time_seconds"), None),
        "max_tokens": max_tokens,
        "max_total_tokens": max_total_tokens,
        "max_tool_response_length": max_tool_response_length,
        "tool_response_truncate_side": tool_response_truncate_side,
        "temperature": _coerce_float(payload.get("temperature"), None),
        "top_p": _coerce_float(payload.get("top_p"), None),
        "top_k": _coerce_int(payload.get("top_k"), None) if payload.get("top_k") is not None else None,
        "min_p": _coerce_float(payload.get("min_p"), None),
        "repetition_penalty": _coerce_float(payload.get("repetition_penalty"), None),
        "require_tool_execution": _coerce_bool(payload.get("require_tool_execution"), None),
        "force_tool_bootstrap": _coerce_bool(payload.get("force_tool_bootstrap"), False),
        "tool_call_repair_attempts": max(0, _coerce_int(payload.get("tool_call_repair_attempts"), 0)),
        "request_timeout": _resolve_request_timeout(payload),
        "timeout_as_failure": timeout_as_failure,
        "tool_timeout_as_failure": tool_timeout_as_failure,
        "progress_log_interval": _coerce_float(
            payload.get("progress_log_interval"),
            _coerce_float(os.getenv("HERMES_PROGRESS_LOG_INTERVAL"), 0.0),
        ),
        "model_trust_env": _coerce_bool(
            payload.get("model_trust_env"),
            _coerce_bool(os.getenv("HERMES_TRAJECTORY_MODEL_TRUST_ENV"), False),
        ),
        "ephemeral_system_prompt": ephemeral_system_prompt,
        "system_prompt": payload.get("system_prompt"),
        "preloaded_skills": _parse_preloaded_skills(
            payload.get("preloaded_skills") if payload.get("preloaded_skills") is not None else payload.get("skills")
        ),
        "fail_on_missing_skills": _coerce_bool(payload.get("fail_on_missing_skills"), True),
        "reasoning_config": reasoning_config,
        "verbose": bool(payload.get("verbose", False)),
        "task_contract": task_contract,
        "reward_mode": reward_mode,
        # tool_choice: None = not in payload → use defaults per runner.
        # Empty string "" = explicitly omit from API call (DeepSeek thinking compat).
        "tool_choice": payload.get("tool_choice"),
    }


def _run_rollouts(payload: Dict[str, Any]) -> Dict[str, Any]:
    tasks = payload.get("tasks") or payload.get("prompts") or []
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Request body must include a non-empty tasks list")

    raw_tasks = [_coerce_task_input(task, index) for index, task in enumerate(tasks)]

    config = _build_config(payload)
    runner = str(config["runner"]).strip().lower()
    max_workers = max(1, _coerce_int(payload.get("num_workers"), 1))
    started = time.time()
    multimodal_tasks = sum(1 for task in raw_tasks if _task_has_image_input(task))

    logger.info(
        "Trajectory rollout request started runner=%s tasks=%d workers=%d model=%s base_url=%s distribution=%s terminal_env=%s task_contract=%s reward_mode=%s max_tokens=%s max_total_tokens=%s max_tool_response_length=%s tool_response_truncate_side=%s multimodal_tasks=%d progress_log_interval=%s",
        runner,
        len(raw_tasks),
        max_workers,
        config["model"],
        config["base_url"],
        config["distribution"],
        config["terminal_env"],
        config["task_contract"],
        config["reward_mode"],
        config.get("max_tokens"),
        config.get("max_total_tokens"),
        config.get("max_tool_response_length"),
        config.get("tool_response_truncate_side"),
        multimodal_tasks,
        config.get("progress_log_interval"),
    )

    progress_interval = float(config.get("progress_log_interval") or 0.0)
    progress_status = None
    progress_thread = None
    if progress_interval > 0:
        progress_status = _new_rollout_progress_status(len(raw_tasks), runner, config["model"], config["base_url"])
        config["_rollout_progress_status"] = progress_status
        progress_thread = _start_rollout_progress_logger(progress_status, progress_interval)

    managed_env = {
        "TERMINAL_ENV": str(config["terminal_env"]),
        "TERMINAL_TIMEOUT": str(config["command_timeout"]),
        "TERMINAL_MAX_FOREGROUND_TIMEOUT": str(config["command_timeout"]),
        "HERMES_TOOL_CALL_TIMEOUT": str(config["tool_call_timeout"]),
        "HERMES_API_TIMEOUT": str(config["request_timeout"]),
        "HERMES_REQUEST_TIMEOUT": str(config["request_timeout"]),
        "BROWSER_COMMAND_TIMEOUT": str(config["tool_call_timeout"]),
        "WEB_TOOL_TIMEOUT": str(config["tool_call_timeout"]),
    }
    # Keep the managed env installed after this request. Restoring the previous
    # process env at request end can clear TERMINAL_ENV/TIMEOUT while another
    # concurrently running rollout is still executing tools.
    previous_env = dict(managed_env)
    with _ENV_LOCK:
        os.environ.update(managed_env)
        try:
            def run_one(item: tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
                prompt_index, raw_prompt_data = item
                progress_task_started = False
                try:
                    prompt_data = _normalize_task(raw_prompt_data, prompt_index, config)
                    task_id = str(prompt_data.get("task_id") or f"task_{prompt_index}")
                    task_started = time.time()
                    has_image_input = _task_has_image_input(prompt_data)
                    if _task_declares_multimodal(prompt_data) and not has_image_input:
                        metadata = prompt_data.get("metadata") if isinstance(prompt_data.get("metadata"), dict) else {}
                        logger.warning(
                            "Trajectory task task_id=%s prompt_index=%d declares multimodal metadata but has no top-level image input; inline image input will be unavailable. Expected image_path or multimodal user_content/user_message. metadata_keys=%s",
                            task_id,
                            prompt_index,
                            sorted(metadata.keys()),
                        )
                    logger.info(
                        "Starting trajectory task task_id=%s prompt_index=%d runner=%s environment_id=%s has_image_input=%s requires_tool_execution=%s",
                        task_id,
                        prompt_index,
                        runner,
                        prompt_data.get("environment_id"),
                        has_image_input,
                        _task_requires_tool_execution(prompt_data, config),
                    )
                    _record_rollout_task_started(progress_status)
                    progress_task_started = True
                    if runner in {"xml", "xml_tool_call", "hermes_xml"}:
                        result = _run_xml_tool_rollout(prompt_index, prompt_data, config)
                    elif runner in {"openai", "openai_tool_call", "native_openai_tools", "sglang_openai"}:
                        result = _run_openai_tool_rollout(prompt_index, prompt_data, config)
                    else:
                        raise ValueError(f"Unknown runner mode: {runner}")

                    logger.info(
                        "Finished trajectory task task_id=%s prompt_index=%d success=%s completed=%s partial=%s api_calls=%s elapsed_seconds=%.2f",
                        task_id,
                        prompt_index,
                        result.get("success"),
                        result.get("completed"),
                        result.get("partial"),
                        result.get("api_calls"),
                        time.time() - task_started,
                    )
                    _record_rollout_task_finished(progress_status, bool(result.get("success")))
                    progress_task_started = False
                    return result
                except Exception as exc:
                    if progress_task_started:
                        _record_rollout_task_finished(progress_status, False)
                    failure_task = _best_effort_task_envelope(
                        raw_prompt_data,
                        prompt_index,
                        task_contract=str(config.get("task_contract") or "legacy"),
                    )
                    logger.exception(
                        "Trajectory rollout failed for prompt_index=%s task_id=%s",
                        prompt_index,
                        failure_task.get("task_id") or f"task_{prompt_index}",
                    )
                    return {
                        "success": False,
                        "prompt_index": prompt_index,
                        "task_id": str(failure_task.get("task_id") or f"task_{prompt_index}"),
                        "conversations": [],
                        "completed": False,
                        "partial": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "metadata": _build_prompt_metadata(failure_task, prompt_index, config["model"]),
                        "runner": runner,
                    }

            indexed_tasks = list(enumerate(raw_tasks))
            if max_workers == 1 or len(indexed_tasks) == 1:
                results = [run_one(item) for item in indexed_tasks]
            else:
                results = [None] * len(indexed_tasks)
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = {executor.submit(run_one, item): item[0] for item in indexed_tasks}
                    for future in as_completed(futures):
                        results[futures[future]] = future.result()
        finally:
            for key, value in previous_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    if progress_status is not None:
        progress_status["stop_event"].set()
        if progress_thread is not None:
            progress_thread.join(timeout=max(1.0, progress_interval))
        _log_rollout_progress(progress_status, final=True)

    succeeded = sum(1 for item in results if item and item.get("success"))
    elapsed = time.time() - started
    logger.info(
        "Trajectory rollout request finished runner=%s success=%s tasks=%d succeeded=%d failed=%d elapsed_seconds=%.2f",
        runner,
        succeeded == len(results),
        len(results),
        succeeded,
        len(results) - succeeded,
        elapsed,
    )
    return {
        "success": succeeded == len(results),
        "runner": runner,
        "model": config["model"],
        "base_url": config["base_url"],
        "terminal_env": config["terminal_env"],
        "max_tokens": config.get("max_tokens"),
        "max_total_tokens": config.get("max_total_tokens"),
        "elapsed_seconds": elapsed,
        "num_tasks": len(results),
        "num_succeeded": succeeded,
        "results": results,
    }


class _TrajectoryHTTPServer(ThreadingHTTPServer):
    # Accept a rollout batch's connection burst without TCP resets. This is the
    # kernel listen backlog, not a limit on active trajectories or containers.
    request_queue_size = 512


class _TrajectoryRequestHandler(BaseHTTPRequestHandler):
    server_version = "HermesTrajectoryServer/0.1"

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = _json_dumps(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        token = os.getenv("HERMES_TRAJECTORY_SERVER_TOKEN")
        if not token:
            return True
        expected = f"Bearer {token}"
        return self.headers.get("Authorization") == expected

    def _read_payload(self) -> Dict[str, Any]:
        content_length = _coerce_int(self.headers.get("Content-Length"), 0)
        if content_length <= 0:
            return {}
        if content_length > MAX_REQUEST_BYTES:
            raise ValueError(f"Request body too large: {content_length} bytes")
        raw = self.rfile.read(content_length)
        return json.loads(raw.decode("utf-8"))

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), format % args)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/v1/rollout_capabilities":
            indexes = _rollout_pip_indexes()
            self._send_json(200, {
                "tool_timeout_override": True,
                "pip_index_host": urlparse(indexes.get("PIP_INDEX_URL", "")).hostname,
                "pip_extra_index_disabled": indexes.get("PIP_EXTRA_INDEX_URL") == "",
            })
            return
        if path in {"/health", "/v1/health"}:
            health = {"ok": True, "service": "hermes-trajectory-server"}
            if callable(_artifact_submission_validator) and 2 in ARTIFACT_SUBMISSION_PROTOCOLS:
                health['artifact_submission_protocols'] = [2]
            self._send_json(200, health)
            return
        self._send_json(404, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path not in {"/v1/trajectory_rollouts", "/trajectory_rollouts", "/rollouts"}:
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})
            return
        if not self._authorized():
            logger.warning(
                "Unauthorized trajectory request remote=%s path=%s",
                self.client_address[0],
                path,
            )
            self._send_json(401, {"error": "Unauthorized"})
            return
        try:
            payload = self._read_payload()
            tasks = payload.get("tasks") or payload.get("prompts") or []
            logger.info(
                "Received trajectory request remote=%s path=%s content_length=%s tasks=%s",
                self.client_address[0],
                path,
                self.headers.get("Content-Length"),
                len(tasks) if isinstance(tasks, list) else "invalid",
            )
            result = _run_rollouts(payload)
            self._send_json(200, result)
            logger.info(
                "Completed trajectory request remote=%s path=%s runner=%s success=%s num_tasks=%s num_succeeded=%s elapsed_seconds=%.2f",
                self.client_address[0],
                path,
                result.get("runner"),
                result.get("success"),
                result.get("num_tasks"),
                result.get("num_succeeded"),
                float(result.get("elapsed_seconds") or 0.0),
            )
        except Exception as exc:
            logger.exception("Trajectory request failed")
            self._send_json(400, {"success": False, "error": f"{type(exc).__name__}: {exc}"})


def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, log_level: str = "INFO") -> None:
    from hermes_cli.config import apply_terminal_config_to_env
    apply_terminal_config_to_env(override=False)
    log_dir = _configure_server_logging(log_level)
    httpd = _TrajectoryHTTPServer((host, int(port)), _TrajectoryRequestHandler)
    logger.info("Hermes trajectory server listening on http://%s:%s", host, port)
    if log_dir:
        logger.info("Trajectory server file logs available under %s", log_dir)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down trajectory server")
    finally:
        httpd.server_close()


class TrajectoryServer:
    """CLI entry point for the trajectory rollout server."""

    def serve(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, log_level: str = "INFO") -> None:
        serve(host=host, port=port, log_level=log_level)


def main() -> None:
    fire.Fire(TrajectoryServer)


if __name__ == "__main__":
    main()
