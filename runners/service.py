"""Live extension points supplied to TaskPilot and RL service adapters.

Each binding addresses the actual HTTP/runner dispatch slot. Wrapping one at
startup also composes with tracing installed through the original server API.
"""


def _binding(slot):
    def get(self):
        return getattr(self._server, slot)

    def set_value(self, value):
        setattr(self._server, slot, value)

    return property(get, set_value)


class ServiceBindings:
    """Python integration API for a dedicated Hermes service process."""

    def __init__(self, server):
        self._server = server

    build_config = _binding("_build_config")
    open_client = _binding("_openai_client")
    export_patch = _binding("_run_patch_export")
    run_xml = _binding("_run_xml_tool_rollout")
    run_native = _binding("_run_openai_tool_rollout")
    run_rollouts = _binding("_run_rollouts")
    register_task = _binding("_register_task_environment")
    cleanup_task = _binding("_cleanup_task_environment")
    dispatch_tool = _binding("handle_function_call")
    execute_tools = _binding("_execute_tool_calls")
    submission_validator = _binding("_artifact_submission_validator")
    request_handler = _binding("_TrajectoryRequestHandler")
    submission_protocols = _binding("ARTIFACT_SUBMISSION_PROTOCOLS")
    tool_definitions = _binding("get_tool_definitions")
    completion_tokens = _binding("_completion_token_count")
    record_usage = _binding("_record_policy_usage")

    def run_solver(self, index, task, config):
        from runners.xml_tools import run_solver_episode
        return run_solver_episode(self, index, task, config)
