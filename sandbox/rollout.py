"""Bind rollout environments and export complete patch artifacts."""
from __future__ import annotations
import json
import logging
import os
from typing import Any, Dict, Optional
from runners.common import _tool_wait_timeout, _verifier_metadata
from runners.tool_calls import _safe_json_loads

logger = logging.getLogger("trajectory_server")


def _run_patch_export(export: Any, task_id: str, timeout: int, *, cwd: str = "/") -> Dict[str, Any]:
    """Read the artifact intact; model-facing terminal output limits do not apply."""
    from sandbox.session import get_active_env
    from tools.terminal import terminal_tool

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
    from sandbox.session import register_task_env_overrides

    overrides: Dict[str, Any] = {
        "container_persistent": False,
        "docker_persist_across_processes": False,
    }
    if prepared is not None:
        overrides["mount_hermes_resources"] = False
        overrides["docker_forward_env"] = []
        overrides["preserve_image_home"] = True
    if container_image:
        overrides["docker_image"] = container_image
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
        from sandbox.network_feedback import RolloutNetworkFeedback
        from sandbox.rollout_egress import policy_overrides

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
        from sandbox.session import cleanup_vm
        # Rollout tasks are isolated; unlike interactive sessions, retain no sandbox.
        cleanup_vm(task_id, force_remove=True, wait=True)
    except Exception:
        logger.exception("Task environment cleanup deferred: %s", task_id)
    try:
        from sandbox.session import clear_task_env_overrides
        clear_task_env_overrides(task_id)
    except Exception:
        pass
