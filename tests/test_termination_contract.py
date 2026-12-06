"""End-reason contract for the XML trajectory runner (HERMES-011).

A turn cut off by the per-turn token cap must not be reported as completion (and
tool calls parsed from truncated text must not run), while budget and protocol
ends stay gradable so the driver can still score the workspace. Infrastructure
failures keep a distinct reason and are not reported as task outcomes.
"""
import json
import pytest
from types import SimpleNamespace

from trajectory_server import _run_rollouts


@pytest.mark.parametrize("kind", ["natural", "length", "turn_limit", "protocol", "generation"])
def test_patch_export_runs_before_cleanup_on_all_termination_paths(monkeypatch, kind):
    if kind == "protocol":
        responses = [_fake_openai_response(content="done")]
    else:
        responses = [_fake_openai_response(content=TOOL_CALL, finish_reason="tool_calls"),
                     _fake_openai_response(content="done", finish_reason="length" if kind == "length" else "stop")]
    _patch_harness(monkeypatch, responses)
    events = []
    monkeypatch.setattr("trajectory_server._run_patch_export", lambda *a, **k: (
        events.append("export") or {"status": "passed", "output": "PATCH_ARTIFACT"}))
    monkeypatch.setattr("trajectory_server._cleanup_task_environment", lambda *a: events.append("cleanup"))
    payload = _payload(max_turns=1 if kind == "turn_limit" else 3, tool_call_repair_attempts=0)
    if kind == "generation":
        payload['max_total_tokens'] = 1
    payload['tasks'][0]['patch_export'] = {'command': 'export-patch'}
    item = _run_rollouts(payload)['results'][0]
    assert item['end_reason'] == {'natural': 'natural_finish', 'length': 'turn_length_truncation',
                                  'turn_limit': 'turn_limit', 'protocol': 'protocol_failure',
                                  'generation': 'generation_budget'}[kind]
    assert item['metadata']['patch_export']['output'] == 'PATCH_ARTIFACT'
    assert events == ['export', 'cleanup']
    assert 'reward' not in item


def test_patch_export_exception_still_cleans_environment(monkeypatch):
    _patch_harness(monkeypatch, [_fake_openai_response(content="done")])
    def fail(*args, **kwargs):
        raise RuntimeError('export transport broken')
    monkeypatch.setattr("trajectory_server._run_patch_export", fail)
    cleaned = []
    monkeypatch.setattr("trajectory_server._cleanup_task_environment", lambda *a: cleaned.append(True))
    payload = _payload(tool_call_repair_attempts=0)
    payload['tasks'][0]['patch_export'] = {'command': 'export-patch'}
    item = _run_rollouts(payload)['results'][0]
    assert item['metadata']['patch_export']['status'] == 'infra_error'
    assert cleaned == [True]

TERMINAL_TOOL = [{"type": "function", "function": {"name": "terminal", "parameters": {}}}]
TOOL_CALL = "<tool_call><function=terminal><parameter=command>pwd</parameter></function></tool_call>"


def _fake_openai_response(*, content="", tool_calls=None, finish_reason="stop"):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2))


def _patch_harness(monkeypatch, responses):
    queue = list(responses)
    calls = []

    class FakeOpenAIClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            calls.append(kwargs)
            return queue.pop(0) if queue else _fake_openai_response(content="done")

    monkeypatch.setattr("trajectory_server.OpenAI", FakeOpenAIClient)
    monkeypatch.setattr(
        "trajectory_server.get_tool_definitions",
        lambda enabled_toolsets, quiet_mode=True: list(TERMINAL_TOOL),
    )
    monkeypatch.setattr("trajectory_server._register_task_environment", lambda prompt_data, task_id: None)
    monkeypatch.setattr("trajectory_server._cleanup_task_environment", lambda task_id: None)
    monkeypatch.setattr(
        "trajectory_server.handle_function_call",
        lambda name, args, **kwargs: json.dumps({"success": True, "output": "ok", "exit_code": 0}),
    )
    return calls


def _payload(**overrides):
    payload = {
        "runner": "xml_tool_call",
        "task_contract": "on_policy",
        "distribution": "terminal_only",
        "terminal_env": "docker",
        "reward_mode": "none",
        "max_turns": 3,
        "tasks": [
            {
                "task_id": "t-1",
                "source": "unit",
                "environment_id": "env-1",
                "docker_image": "image:latest",
                "cwd": "/testbed",
                "prompt": "Fix the bug.",
                "metadata": {"requires_tool_execution": True},
            }
        ],
    }
    payload.update(overrides)
    return payload


def test_turn_length_truncation_is_not_completion(monkeypatch):
    _patch_harness(monkeypatch, [
        _fake_openai_response(content=TOOL_CALL, finish_reason="tool_calls"),
        _fake_openai_response(content="I was still writing the fix", finish_reason="length"),
    ])

    item = _run_rollouts(_payload())["results"][0]

    assert item["end_reason"] == "turn_length_truncation"
    assert item["completed"] is False
    assert item["success"] is True
    assert item["api_calls"] == 2


def test_tool_call_from_a_truncated_turn_is_not_executed(monkeypatch):
    executed = []

    def fake_call(name, args, **kwargs):
        executed.append(args)
        return json.dumps({"success": True, "output": "ok", "exit_code": 0})

    _patch_harness(monkeypatch, [
        _fake_openai_response(content=TOOL_CALL, finish_reason="tool_calls"),
        _fake_openai_response(content=TOOL_CALL, finish_reason="length"),
    ])
    monkeypatch.setattr("trajectory_server.handle_function_call", fake_call)

    item = _run_rollouts(_payload())["results"][0]

    assert item["end_reason"] == "turn_length_truncation"
    assert len(executed) == 1, "only the untruncated turn may run a tool call"


def test_turn_limit_reports_its_end_reason(monkeypatch):
    _patch_harness(monkeypatch, [
        _fake_openai_response(content=TOOL_CALL, finish_reason="tool_calls") for _ in range(3)
    ])

    item = _run_rollouts(_payload(max_turns=3))["results"][0]

    assert item["end_reason"] == "turn_limit"
    assert item["completed"] is False
    assert item["success"] is True


def test_protocol_failure_reports_its_end_reason(monkeypatch):
    _patch_harness(monkeypatch, [
        _fake_openai_response(content="Here is my plan, in prose.", finish_reason="stop"),
        _fake_openai_response(content="", finish_reason="stop"),
    ])

    item = _run_rollouts(_payload(max_turns=2))["results"][0]

    assert item["end_reason"] == "protocol_failure"
    assert item["success"] is True
    assert item["completed"] is False


def test_verifier_infrastructure_failure_is_not_a_task_outcome(monkeypatch):
    _patch_harness(monkeypatch, [
        _fake_openai_response(content=TOOL_CALL, finish_reason="tool_calls") for _ in range(2)
    ])
    monkeypatch.setattr(
        "tools.terminal_tool.terminal_tool",
        lambda *args, **kwargs: json.dumps({"output": "verifier assets unavailable", "exit_code": 125}),
    )

    payload = _payload(max_turns=2, reward_mode="verifier")
    task = payload["tasks"][0]
    task["verify_on_max_turns"] = True
    task["verifier"] = {"command": "true", "pass": 1.0, "fail": 0.0}

    item = _run_rollouts(payload)["results"][0]

    assert item["end_reason"] == "infra_error"
    assert item["success"] is False
    assert item["metadata"]["verifier"]["status"] == "infra_error"
