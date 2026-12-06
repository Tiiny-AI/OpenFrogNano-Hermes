"""Native teacher episodes can use a time budget without token/call caps."""

from types import SimpleNamespace as NS

import pytest

import trajectory_server as server


def config(**overrides):
    payload = dict(runner="openai_tool_call", model="test", distribution="terminal_only",
                   reward_mode="none", max_turns=None, max_tokens=None,
                   max_total_tokens=None, max_time_seconds=60, request_timeout=10)
    payload.update(overrides)
    return server._build_config(payload)


@pytest.mark.parametrize("seconds", [None, 0, -1, float("nan"), float("inf")])
def test_unlimited_calls_require_finite_positive_time(seconds):
    with pytest.raises(ValueError, match="positive episode time budget"):
        config(max_time_seconds=seconds)


def test_unlimited_calls_require_native_runner():
    with pytest.raises(ValueError, match="OpenAI tool runner"):
        config(runner="xml_tool_call")


def test_explicit_null_overrides_environment_token_defaults(monkeypatch):
    monkeypatch.setenv("HERMES_TRAJECTORY_MAX_TOKENS", "128")
    monkeypatch.setenv("HERMES_TRAJECTORY_MAX_TOTAL_TOKENS", "256")
    settings = config()
    assert settings["max_turns"] is None
    assert settings["max_tokens"] is None
    assert settings["max_total_tokens"] is None
    defaults = server._build_config(dict(runner="openai_tool_call"))
    assert defaults["max_turns"] == 12
    assert defaults["max_tokens"] == 128
    assert defaults["max_total_tokens"] == 256


def rollout(monkeypatch, settings, *, finish_after=40, api_seconds=0, tool_seconds=0,
            clock=None, api_error=False, shared_deadline=None):
    calls, events = [], []
    if clock is None:
        clock = [0.0]
    monkeypatch.setattr(server.time, "monotonic", lambda: clock[0])

    def create(**kwargs):
        calls.append(kwargs)
        clock[0] += api_seconds
        if api_error:
            raise TimeoutError("request deadline")
        tools = [] if len(calls) > finish_after else [
            NS(id=f"call-{len(calls)}", function=NS(name="terminal", arguments='{"command":"true"}'))
        ]
        return NS(choices=[NS(message=NS(content="done" if not tools else "", tool_calls=tools),
                              finish_reason="stop")], usage=None)

    def execute(*args, **kwargs):
        clock[0] += tool_seconds
        events.append("tool")
        return ["ok"], [dict(role="tool", tool_call_id="call", content="ok")], 1

    client = NS(chat=NS(completions=NS(create=create)))
    if shared_deadline is not None:
        client._trajectory_deadline = shared_deadline
    monkeypatch.setattr(server, "_openai_client", lambda cfg: client)
    monkeypatch.setattr(server, "_register_task_environment", lambda *args: None)
    monkeypatch.setattr(server, "_cleanup_task_environment", lambda *args: events.append("cleanup"))
    monkeypatch.setattr(server, "get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr(server, "_record_policy_usage", lambda *args: None)
    monkeypatch.setattr(server, "_record_rollout_policy_usage", lambda *args: None)
    monkeypatch.setattr(server, "_completion_token_count", lambda *args: 2048)
    monkeypatch.setattr(server, "_execute_tool_calls", execute)
    monkeypatch.setattr(server, "_run_patch_export", lambda *args, **kwargs:
                        events.append("export") or dict(passed=True))
    result = server._run_openai_tool_rollout(0, dict(task_id="teacher", prompt="create task",
        patch_export=dict(command="export")), settings)
    assert events[-2:] == ["export", "cleanup"]
    return result, calls, events


def test_all_null_budgets_continue_beyond_old_caps(monkeypatch):
    result, calls, _ = rollout(monkeypatch, config())
    assert result["completed"] and not result["partial"]
    assert len(calls) == 41  # 41 * 2048 also exceeds the former 65536 total budget.
    assert all("max_tokens" not in call for call in calls)


def test_api_and_tool_time_share_one_budget(monkeypatch):
    result, calls, events = rollout(monkeypatch, config(max_time_seconds=2),
                                   api_seconds=.25, tool_seconds=.75)
    assert [c["timeout"] for c in calls] == [2, 1]
    assert events.count("tool") == 2
    assert not result["success"] and not result["completed"] and result["partial"]
    assert result["metadata"]["end_reason"] == "max_time"
    assert result["error"] == "max_time_exhausted"


def test_expired_response_does_not_start_tools(monkeypatch):
    result, calls, events = rollout(monkeypatch, config(max_time_seconds=2), api_seconds=2)
    assert len(calls) == 1 and "tool" not in events
    assert result["metadata"]["end_reason"] == "max_time"


def test_loop_reuses_generator_deadline_without_reset(monkeypatch):
    result, calls, _ = rollout(monkeypatch, config(max_time_seconds=60),
                               clock=[59], shared_deadline=60, tool_seconds=1)
    assert len(calls) == 1 and calls[0]["timeout"] == 1
    assert result["metadata"]["end_reason"] == "max_time"


def test_timeout_preserves_time_end_reason_and_cleanup(monkeypatch):
    result, calls, _ = rollout(monkeypatch, config(max_time_seconds=2),
                               api_seconds=2, api_error=True)
    assert calls[0]["timeout"] == 2
    assert not result["success"] and result["metadata"]["end_reason"] == "max_time"


def test_finite_call_limit_still_works(monkeypatch):
    result, calls, _ = rollout(monkeypatch, config(max_turns=3))
    assert len(calls) == 3 and result["partial"] and not result["completed"]


def test_finite_total_budget_still_works(monkeypatch):
    result, calls, _ = rollout(monkeypatch, config(max_total_tokens=4096))
    assert [c["max_tokens"] for c in calls] == [4096, 2048]
    assert result["error"] == "max_total_tokens_exhausted"
