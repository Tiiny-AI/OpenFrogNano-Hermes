"""Track concurrent episode and policy progress."""
from __future__ import annotations
import logging
import threading
import time
from typing import Any, Dict, Optional
from runners.common import _policy_usage_from_response

logger = logging.getLogger("trajectory_server")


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
