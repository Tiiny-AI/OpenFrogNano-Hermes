"""Native rollout exports before cleanup on final, budget, and error exits."""

from types import SimpleNamespace as NS

import pytest
import trajectory_server as server


@pytest.mark.parametrize("termination", ["final", "budget", "empty", "api_error"])
@pytest.mark.parametrize("export_fails", [False, True])
def test_native_export_and_cleanup(monkeypatch, termination, export_fails):
    events = []

    def create(**kwargs):
        if termination == "api_error":
            raise TimeoutError("model connection failed")
        return NS(choices=[NS(message=NS(content="" if termination == "empty" else "done", tool_calls=None),
                              finish_reason="stop")], usage=None)

    client = NS(chat=NS(completions=NS(create=create)), close=lambda: events.append("close"))
    monkeypatch.setattr(server, "_openai_client", lambda config: client)
    monkeypatch.setattr(server, "_register_task_environment", lambda *args: None)
    monkeypatch.setattr(server, "_record_policy_usage", lambda *args: None)
    monkeypatch.setattr(server, "get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr(server, "_cleanup_task_environment", lambda identity: events.append(("cleanup", identity)))

    def export(command, identity, timeout, **kwargs):
        assert command["stdin_data"] == "caller-provided export input"
        events.append(("export", identity))
        if export_fails:
            raise RuntimeError("container export failed")
        return dict(passed=True, status="passed", output="x" * 9000)
    monkeypatch.setattr(server, "_run_patch_export", export)
    config = server._build_config(dict(runner="openai_tool_call", model="test", distribution="terminal_only",
        reward_mode="none", visible_reasoning=False, require_tool_execution=termination == "empty", max_tokens=128))
    if termination == "budget":
        config["max_turns"] = 0
    task = dict(task_id="author", rollout_id="author-session", prompt="create task", cwd="/testbed",
                patch_export=dict(command="fixed export command", stdin_data="caller-provided export input"))
    result = server._run_openai_tool_rollout(0, task, config)
    assert events == [("export", "author-session"), ("cleanup", "author-session")]
    if export_fails:
        assert result["metadata"]["patch_export"]["status"] == "infra_error"
    else:
        assert result["metadata"]["patch_export"]["output"] == "x" * 9000
    if termination == "api_error":
        assert not result["success"] and result["conversations"]
    elif termination == "budget":
        assert result["partial"] and not result["completed"]


def test_native_request_without_export_keeps_cleanup(monkeypatch):
    events = []
    client = NS(chat=NS(completions=NS(create=lambda **kwargs: NS(
        choices=[NS(message=NS(content="done", tool_calls=None), finish_reason="stop")], usage=None))),
        close=lambda: None)
    monkeypatch.setattr(server, "_openai_client", lambda config: client)
    monkeypatch.setattr(server, "_register_task_environment", lambda *args: None)
    monkeypatch.setattr(server, "_record_policy_usage", lambda *args: None)
    monkeypatch.setattr(server, "get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr(server, "_cleanup_task_environment", lambda task: events.append(task))
    monkeypatch.setattr(server, "_run_patch_export", lambda *args, **kwargs: pytest.fail("Unexpected export"))
    config = server._build_config(dict(runner="openai_tool_call", model="test", reward_mode="none"))
    result = server._run_openai_tool_rollout(0, dict(task_id="plain", prompt="task"), config)
    assert "patch_export" not in result["metadata"] and events == ["plain"]
