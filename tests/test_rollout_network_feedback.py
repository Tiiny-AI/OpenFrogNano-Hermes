"""Trusted proxy log records are attached to model-facing tool results."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import sandbox.network_feedback as feedback
import trajectory_server as server
from sandbox import session as terminal_tool


def _line(timestamp, ip, host, result="TCP_DENIED/403", method="CONNECT", elapsed_ms=0):
    return f"{timestamp:.3f} {elapsed_ms} {ip} {result} 3392 {method} {host} - HIER_NONE/- text/html\n"


@pytest.mark.parametrize("limit", [None, 50])
def test_actual_denial_reaches_xml_and_openai_tool_results(monkeypatch, limit):
    events = feedback._ProxyLog("proxy")
    tasks = {task: feedback.RolloutNetworkFeedback(events, "expected-network") for task in ("a", "b")}
    clients = {"a": "172.30.240.2", "b": "172.30.240.3"}
    inspected = []

    def inspect(operation, container_id):
        assert operation == "inspect"
        inspected.append(container_id)
        return {
            "NetworkSettings": {"Networks": {
                "wrong": {"NetworkID": "another-network", "IPAddress": clients["b"]},
                "correct": {"NetworkID": "expected-network", "IPAddress": clients[container_id]},
            }},
            "State": {"StartedAt": datetime.fromtimestamp(1000.300, tz=timezone.utc).isoformat()},
        }

    monkeypatch.setattr(feedback.rollout_egress, "docker_json", inspect)
    monkeypatch.setattr(server, "time", SimpleNamespace(time=lambda: 1000.200))
    monkeypatch.setattr(terminal_tool, "get_active_env", lambda task: SimpleNamespace(_container_id=task))
    monkeypatch.setattr(terminal_tool, "resolve_task_overrides", lambda task: {"rollout_network_feedback": tasks[task]})

    original = dict(output="" if limit is None else "x" * 500, exit_code=0, error=None)
    events.record(_line(1000.410, clients["a"], "previous-tenant.example:443", elapsed_ms=200))

    def handle(name, args, task_id, **kwargs):
        if args:
            ip = clients[task_id]
            events.record(_line(1000.400, ip, f"{task_id}.example:443"))
            events.record(_line(1000.401, ip, f"https://{task_id}.example/private?token=secret", method="GET"))
            events.record(_line(1000.402, ip, "website.example:443", result="TCP_TUNNEL/200"))
            events.record(_line(1000.403, ip, "http://website.example/path", result="TCP_MISS/403", method="GET"))
        return json.dumps(original)

    monkeypatch.setattr(server, "handle_function_call", handle)

    def run(task, denied):
        xml, messages, _ = server._execute_tool_calls(
            [dict(name="terminal", id="test", arguments={"command": "curl -s | sed"} if denied else {})],
            enabled_tool_names=["terminal"], task_id=task, tool_stats={}, max_tool_response_length=limit,
        )
        result = json.loads(messages[0]["content"]) if denied or limit is None else messages[0]["content"]
        assert result == json.loads(xml[0].splitlines()[1])["content"]
        return result

    with ThreadPoolExecutor(2) as executor:
        results = list(executor.map(lambda task: run(task, True), tasks))
    for task, result in zip(tasks, results):
        assert result["exit_code"] == 0
        assert result["network_policy_denials"]["hosts"] == [f"{task}.example"]
        assert "secret" not in json.dumps(result)
        if limit is None:
            assert result["output"] == "" and result["error"] is None
        else:
            assert "truncated" in result["output"]
        assert "network_policy_denials" not in run(task, False)
    assert sorted(inspected) == ["a", "b"]


def test_one_follower_and_bounded_wait_for_quiet_tools(monkeypatch):
    reader = feedback._ProxyLog("proxy")
    started = []
    release = threading.Event()
    stopped = threading.Event()

    class Process:
        returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            stopped.set()

        @property
        def stdout(self):
            if release.wait(timeout=2):
                yield _line(1000.5, "172.30.240.2", "denied.example:443")

        def terminate(self):
            release.set()

    def popen(command, **kwargs):
        started.append(command)
        return Process()

    monkeypatch.setattr(feedback.subprocess, "Popen", popen)
    with ThreadPoolExecutor(8) as executor:
        list(executor.map(lambda _: reader.ensure_started(), range(16)))
    try:
        assert started == [["docker", "logs", "--follow", "--since", "2s", "proxy"]]
        assert reader.collect("172.30.240.2", 1000, 0, False) == (0, [])
        # Release the line from the simulated CLI only once collect is waiting.
        wait = reader.condition.wait_for

        def wait_for(predicate, *, timeout):
            assert timeout == 0.025
            release.set()
            return wait(predicate, timeout=timeout)

        monkeypatch.setattr(reader.condition, "wait_for", wait_for)
        assert reader.collect("172.30.240.2", 1000, 0, True) == (1, ["denied.example"])
    finally:
        reader.stop()
        assert stopped.wait(timeout=2)
