"""Real SWE tool dispatch inside one disposable, preloaded Docker image."""

import os
from types import SimpleNamespace
from uuid import uuid4

import pytest

import trajectory_server as server
from tests.test_termination_contract import _fake_openai_response


def test_xml_tools_share_one_container_through_export(monkeypatch, tmp_path):
    image = os.environ.get("OPENFROGNANO_TEST_IMAGE")
    if not image:
        pytest.skip("Set OPENFROGNANO_TEST_IMAGE to a local Linux image with Bash")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_DOCKER_NETWORK", "false")
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "false")
    task_id = f"openfrognano-test-{uuid4().hex}"
    path = f"/tmp/{task_id}.txt"
    tool_calls = [
        ("write_file", {"path": path, "content": "draft"}),
        ("patch", {"mode": "replace", "path": path, "old_string": "draft", "new_string": "verified"}),
        ("read_file", {"path": path}),
        ("terminal", {"command": f"cat {path}"}),
    ]
    replies = []
    for name, args in tool_calls:
        parameters = "".join(f"<parameter={key}>{value}</parameter>" for key, value in args.items())
        replies.append(f"<tool_call><function={name}>{parameters}</function></tool_call>")
    replies.append("<final>Verified.</final>")
    turns = iter(replies)
    feedback = []

    def create(**request):
        feedback.append(request["messages"][-1]["content"])
        return _fake_openai_response(content=next(turns))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(server, "_openai_client", lambda config: client)
    result = server._run_rollouts({
        "runner": "xml_tool_call", "task_contract": "on_policy", "reward_mode": "none",
        "distribution": "terminal_only", "terminal_env": "docker", "max_turns": len(replies),
        "tasks": [{
            "task_id": task_id, "environment_id": task_id, "docker_image": image,
            "cwd": "/tmp", "prompt": "Edit and verify the task file.",
            "patch_export": {"command": f"cat {path}"},
        }],
    })["results"][0]

    assert result["completed"] and result["end_reason"] == "natural_finish", result.get("error")
    for name, _ in tool_calls:
        assert result["tool_stats"][name]["success"] == 1, "\n".join(feedback)
    assert "verified" in feedback[-2] and "verified" in feedback[-1]
    assert result["metadata"]["patch_export"]["output"].strip() == "verified"
