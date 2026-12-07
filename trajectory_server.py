#!/usr/bin/env python3
"""HTTP server for collecting Hermes agent rollouts on demand.

The server is intentionally small and stateless: KDFlow or another trainer sends
task rows plus the current policy endpoint, and the server returns Hermes-format
trajectories without writing batch files.  It can run next to the training job or
on a separate machine that owns the sandbox/runtime environment.
"""

from __future__ import annotations
import fire
import httpx
import json
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from openai import OpenAI
from runners import config, openai_tools, xml_tools
from runners.common import (
    _build_prompt_metadata,
    _completion_token_count,
    _merge_preloaded_skills_into_system_prompt,
    _new_policy_usage,
    _record_policy_usage,
    _render_assistant_message_text,
    _rollout_result,
    _safe_model_error,
    _tool_stats_success,
    _tool_wait_timeout,
    _trajectory_protocol_message,
    _truncate_tool_response_text,
    _verifier_metadata,
)
from runners.config import (
    _best_effort_task_envelope,
    _coerce_int,
    _coerce_task_input,
    _normalize_task,
    _parse_preloaded_skills,
    _task_declares_multimodal,
    _task_has_image_input,
    _task_requires_tool_execution,
)
from runners.inputs import _merge_prompts
from runners.progress import (
    _log_rollout_progress,
    _new_rollout_progress_status,
    _record_rollout_policy_usage,
    _record_rollout_task_finished,
    _record_rollout_task_started,
    _start_rollout_progress_logger,
)
from runners.service import ServiceBindings
from runners.submission import ARTIFACT_SUBMISSION_PROTOCOLS
from runners.tool_calls import (
    _normalize_openai_tool_calls,
    _parse_tool_calls,
    _safe_json_loads,
    _serialize_openai_tool_calls,
    _tool_call_xml,
    _tool_response_xml,
)
from sandbox.rollout import (
    _cleanup_task_environment,
    _register_task_environment,
    _rollout_pip_indexes,
    _run_patch_export,
)
from sandbox.limits import EpisodeTimeouts, episode_timeouts
from sandbox.session import require_docker
from tools.catalog import sample_toolsets_from_distribution
from tools.dispatch import get_tool_definitions, handle_function_call

# Installed by the service's concrete consumer, never by request/model fields.
_artifact_submission_validator = None


logger = logging.getLogger(__name__)

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8765
MAX_REQUEST_BYTES = 4_000_000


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
                from sandbox.session import get_active_env, resolve_task_overrides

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


def _build_config(payload):
    return config.build_config(payload, service.submission_validator)


def _run_xml_tool_rollout(index, task, config):
    return xml_tools.run_episode(service, index, task, config)


def _run_openai_tool_rollout(index, task, config):
    return openai_tools.run_episode(service, index, task, config)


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

    def run_one(item: tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        prompt_index, raw_prompt_data = item
        progress_task_started = False
        limits = EpisodeTimeouts(command=config["command_timeout"], tool=config["tool_call_timeout"])
        token = episode_timeouts.set(limits)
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
        finally:
            episode_timeouts.reset(token)

    indexed_tasks = list(enumerate(raw_tasks))
    if max_workers == 1 or len(indexed_tasks) == 1:
        results = [run_one(item) for item in indexed_tasks]
    else:
        results = [None] * len(indexed_tasks)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(run_one, item): item[0] for item in indexed_tasks}
            for future in as_completed(futures):
                results[futures[future]] = future.result()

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
    require_docker(os.environ.get("TERMINAL_ENV", "docker"))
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


service = ServiceBindings(sys.modules[__name__])


class TrajectoryServer:
    """CLI entry point for the trajectory rollout server."""

    def serve(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, log_level: str = "INFO") -> None:
        serve(host=host, port=port, log_level=log_level)


def main() -> None:
    fire.Fire(TrajectoryServer)


if __name__ == "__main__":
    main()
