"""Parse request budgets, task contracts and rollout configuration."""
from __future__ import annotations
import math
import os
import re
from typing import Any, Dict, Iterable, List, Optional
from runners.inputs import VISIBLE_REASONING_PROMPT, _api_key_from_env, _merge_prompts
from runners.submission import submission_spec
from sandbox.session import require_docker
from tools.catalog import validate_distribution


DEFAULT_MODEL_BASE_URL = "http://127.0.0.1:30000/v1"


DEFAULT_MODEL = "hermes-policy"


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


_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})


DEFAULT_REWARD_MARKER = "REBENCH_REWARD="


_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})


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
        if config.get("terminal_env") == "docker" and not normalized.get("docker_image"):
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


def build_config(payload: Dict[str, Any], submission_validator) -> Dict[str, Any]:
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
        artifact_submission = submission_spec(payload['artifact_submission'], submission_validator)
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
    from runners.compression import resolve_compression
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
        "terminal_env": require_docker(payload.get("terminal_env") or os.getenv("TERMINAL_ENV") or "docker"),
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
