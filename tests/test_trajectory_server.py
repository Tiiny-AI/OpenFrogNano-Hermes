import http.client
import json
import logging
import threading
from types import SimpleNamespace

import pytest

from trajectory_server import (
    _TrajectoryRequestHandler,
    _build_prompt_metadata,
    _cleanup_task_environment,
    _normalize_task,
    _parse_preloaded_skills,
    _parse_tool_calls,
    _register_task_environment,
    _run_rollouts,
    _tool_response_xml,
    _verifier_metadata,
)


def test_rollout_cleanup_removes_its_task_sandbox(monkeypatch):
    calls = []
    monkeypatch.setattr("tools.terminal_tool.cleanup_vm", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr("tools.terminal_tool.clear_task_env_overrides", lambda task_id: None)

    _cleanup_task_environment("rollout-1")

    assert calls == [(('rollout-1',), {"force_remove": True, "wait": True})]


def test_parse_tool_calls_accepts_json_blocks():
    calls = _parse_tool_calls(
        '<tool_call>\n{"name": "terminal", "arguments": {"command": "pwd"}}\n</tool_call>'
    )

    assert calls == [
        {
            "id": "tool_0",
            "name": "terminal",
            "arguments": {"command": "pwd"},
            "raw": '{"name": "terminal", "arguments": {"command": "pwd"}}',
        }
    ]


def test_parse_tool_calls_accepts_legacy_literal_blocks():
    calls = _parse_tool_calls(
        "<tool_call>{'name': 'terminal', 'arguments': {'command': 'ls'}}</tool_call>"
    )

    assert calls[0]["name"] == "terminal"
    assert calls[0]["arguments"] == {"command": "ls"}


def test_tool_response_xml_wraps_json_content():
    value = _tool_response_xml("call-1", "terminal", {"output": "ok", "exit_code": 0})

    assert value.startswith("<tool_response>")
    assert '"tool_call_id": "call-1"' in value
    assert '"name": "terminal"' in value
    assert value.endswith("</tool_response>")


def test_parse_preloaded_skills_accepts_strings_lists_and_deduplicates():
    assert _parse_preloaded_skills(None) == []
    assert _parse_preloaded_skills("frontend-slides, other, frontend-slides, ") == [
        "frontend-slides",
        "other",
    ]
    assert _parse_preloaded_skills(["frontend-slides", "", None, "other", "frontend-slides"]) == [
        "frontend-slides",
        "other",
    ]
    assert _parse_preloaded_skills(123) == ["123"]


def test_normalize_on_policy_task_preserves_unknown_fields_and_legacy_image():
    normalized = _normalize_task(
        {
            "task_id": "python_unittest-001",
            "source": "trajectory_lab_synthetic",
            "environment_id": "python_unittest",
            "docker_image": "hermes-trajectory/python-unittest:latest",
            "cwd": "/workspace",
            "prompt": "Task ID: python_unittest-001\n...",
            "image": "s3://bucket/input.png",
            "verification_commands": ["python -m unittest"],
            "dataset_split": "train",
            "metadata": {"task_family": "unit-tests"},
        },
        prompt_index=0,
        config={"terminal_env": "docker", "task_contract": "auto"},
    )

    metadata = _build_prompt_metadata(normalized, prompt_index=0, model="test-model")

    assert normalized["task_id"] == "python_unittest-001"
    assert "image" not in normalized
    assert metadata["task_contract"] == "on_policy"
    assert metadata["environment_id"] == "python_unittest"
    assert metadata["docker_image"] == "hermes-trajectory/python-unittest:latest"
    assert metadata["source"] == "trajectory_lab_synthetic"
    assert metadata["cwd"] == "/workspace"
    assert metadata["task_context"]["verification_commands"] == ["python -m unittest"]
    assert metadata["task_context"]["dataset_split"] == "train"
    assert metadata["task_context"]["legacy_image_field"] == "s3://bucket/input.png"


def test_verifier_free_on_policy_task_requires_reward_mode_none():
    task = {
        "task_id": "python-unittest-001",
        "environment_id": "python_unittest",
        "docker_image": "hermes-trajectory/python-unittest:latest",
        "cwd": "/workspace",
        "prompt": "Create hello.txt.",
    }
    config = {"runner": "xml_tool_call", "task_contract": "on_policy", "terminal_env": "docker"}

    with pytest.raises(ValueError, match="verifier.command"):
        _normalize_task(task, prompt_index=0, config={**config, "reward_mode": "verifier"})

    normalized = _normalize_task(task, prompt_index=0, config={**config, "reward_mode": "none"})
    assert "verifier" not in normalized


def test_on_policy_task_validation_returns_task_scoped_error():
    result = _run_rollouts(
        {
            "runner": "xml_tool_call",
            "task_contract": "on_policy",
            "terminal_env": "docker",
            "tasks": [
                {
                    "task_id": "missing-env",
                    "source": "trajectory_lab_synthetic",
                    "docker_image": "hermes-trajectory/python-unittest:latest",
                    "cwd": "/workspace",
                    "prompt": "hello",
                    "metadata": {"task_family": "unit-tests"},
                }
            ],
        }
    )

    item = result["results"][0]
    assert result["success"] is False
    assert item["success"] is False
    assert item["task_id"] == "missing-env"
    assert item["completed"] is False
    assert item["conversations"] == []
    assert "environment_id" in item["error"]
    assert item["metadata"]["docker_image"] == "hermes-trajectory/python-unittest:latest"
    assert item["metadata"]["cwd"] == "/workspace"
    assert item["metadata"]["source"] == "trajectory_lab_synthetic"


def test_register_task_environment_uses_docker_image_not_image(monkeypatch):
    captured = {}

    def fake_register(task_id, overrides):
        captured["task_id"] = task_id
        captured["overrides"] = overrides

    monkeypatch.setattr("tools.terminal_tool.register_task_env_overrides", fake_register)

    _register_task_environment(
        {
            "environment_id": "python_unittest",
            "docker_image": "hermes-trajectory/python-unittest:latest",
            "image": "s3://bucket/input.png",
            "cwd": "/workspace",
            "metadata": {"task_context": {"dataset_split": "train"}},
        },
        "task-1",
    )

    assert captured["task_id"] == "task-1"
    assert captured["overrides"]["docker_image"] == "hermes-trajectory/python-unittest:latest"
    assert captured["overrides"]["container_persistent"] is False
    assert captured["overrides"]["docker_persist_across_processes"] is False
    assert captured["overrides"]["cwd"] == "/workspace"
    assert captured["overrides"]["environment_id"] == "python_unittest"
    assert captured["overrides"]["task_context"] == {"dataset_split": "train"}


def test_verifier_metadata_distinguishes_infrastructure_from_task_failure():
    failed = _verifier_metadata({"output": "assertion failed", "exit_code": 1})
    assert failed["status"] == "failed"
    assert failed["passed"] is False

    infra = _verifier_metadata({"output": "verifier assets unavailable", "exit_code": 125})
    assert infra["status"] == "infra_error"
    assert infra["passed"] is False

    network_infra = _verifier_metadata(
        {"output": "failed to download https://github.com/astral-sh/uv/releases", "exit_code": 1}
    )
    assert network_infra["status"] == "infra_error"


def test_rollout_id_is_used_for_environment_but_original_task_id_is_preserved(monkeypatch):
    requests = []
    registered = []
    cleaned = []
    verifier_calls = []

    class FakeOpenAIClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            requests.append(kwargs)
            if len(requests) == 1:
                return _fake_openai_response(
                    content="<tool_call><function=terminal><parameter=command>pwd</parameter></function></tool_call>",
                    finish_reason="tool_calls",
                )
            return _fake_openai_response(content="done")

    monkeypatch.setattr("trajectory_server.OpenAI", FakeOpenAIClient)
    monkeypatch.setattr(
        "trajectory_server.get_tool_definitions",
        lambda enabled_toolsets, quiet_mode=True: [
            {"type": "function", "function": {"name": "terminal", "parameters": {}}}
        ],
    )
    monkeypatch.setattr(
        "trajectory_server._register_task_environment",
        lambda prompt_data, task_id: registered.append(task_id),
    )
    monkeypatch.setattr(
        "trajectory_server._cleanup_task_environment",
        lambda task_id: cleaned.append(task_id),
    )
    monkeypatch.setattr(
        "trajectory_server.handle_function_call",
        lambda name, args, **kwargs: json.dumps({"success": True, "output": "ok", "exit_code": 0}),
    )
    monkeypatch.setattr(
        "tools.terminal_tool.terminal_tool",
        lambda command, **kwargs: verifier_calls.append(kwargs["task_id"])
        or json.dumps({"output": "", "exit_code": 1, "error": None}),
    )

    result = _run_rollouts(
        {
            "runner": "xml_tool_call",
            "task_contract": "on_policy",
            "reward_mode": "verifier",
            "distribution": "terminal_only",
            "terminal_env": "docker",
            "tasks": [
                {
                    "task_id": "seta-task",
                    "rollout_id": "seta-task--sample-0000",
                    "environment_id": "seta",
                    "docker_image": "image:test",
                    "cwd": "/app",
                    "prompt": "do it",
                    "verifier": {"command": "verify"},
                }
            ],
        }
    )

    item = result["results"][0]
    assert item["task_id"] == "seta-task"
    assert item["metadata"]["rollout_id"] == "seta-task--sample-0000"
    assert item["metadata"]["environment_task_id"] == "seta-task--sample-0000"
    assert registered == ["seta-task--sample-0000"]
    assert verifier_calls == ["seta-task--sample-0000"]
    assert cleaned == ["seta-task--sample-0000"]


def test_rollout_failure_preserves_task_metadata(monkeypatch):
    def raise_rollout(prompt_index, prompt_data, config):
        raise RuntimeError("boom")

    monkeypatch.setattr("trajectory_server._run_xml_tool_rollout", raise_rollout)

    result = _run_rollouts(
        {
            "runner": "xml_tool_call",
            "task_contract": "on_policy",
            "terminal_env": "docker",
            "tasks": [
                {
                    "task_id": "python_unittest-001",
                    "source": "trajectory_lab_synthetic",
                    "environment_id": "python_unittest",
                    "docker_image": "hermes-trajectory/python-unittest:latest",
                    "cwd": "/workspace",
                    "prompt": "Task ID: python_unittest-001\n...",
                    "metadata": {"task_family": "unit-tests"},
                }
            ],
        }
    )

    item = result["results"][0]
    assert item["success"] is False
    assert item["task_id"] == "python_unittest-001"
    assert item["completed"] is False
    assert item["conversations"] == []
    assert item["metadata"]["task_id"] == "python_unittest-001"
    assert item["metadata"]["environment_id"] == "python_unittest"
    assert item["metadata"]["source"] == "trajectory_lab_synthetic"
    assert item["metadata"]["docker_image"] == "hermes-trajectory/python-unittest:latest"
    assert item["metadata"]["cwd"] == "/workspace"


def _fake_openai_response(*, content="", tool_calls=None, finish_reason="stop"):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice])


def test_xml_rollout_injects_preloaded_skill_before_protocol(monkeypatch):
    requests = []

    class FakeOpenAIClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            requests.append(kwargs)
            return _fake_openai_response(content="The presentation is complete.")

    monkeypatch.setattr("tools.terminal_tool.terminal_tool",
                        lambda *args, **kwargs: json.dumps({"exit_code": 0, "output": ""}))
    monkeypatch.setattr("trajectory_server.OpenAI", FakeOpenAIClient)
    monkeypatch.setattr("trajectory_server.get_tool_definitions", lambda enabled_toolsets, quiet_mode=True: [])
    monkeypatch.setattr("trajectory_server._register_task_environment", lambda prompt_data, task_id: None)
    monkeypatch.setattr("trajectory_server._cleanup_task_environment", lambda task_id: None)
    monkeypatch.setattr(
        "agent.skill_commands.build_preloaded_skills_prompt",
        lambda skills, task_id=None: ("FRONTEND SLIDES SKILL CONTENT", ["frontend-slides"], []),
    )

    result = _run_rollouts(
        {
            "runner": "xml_tool_call",
            "task_contract": "on_policy",
            "distribution": "terminal_only",
            "terminal_env": "docker",
            "skills": "frontend-slides",
            "tasks": [
                {
                    "task_id": "slides-001",
                    "source": "trajectory_lab_synthetic",
                    "environment_id": "presentation_html",
                    "docker_image": "hermes-trajectory/presentation-html:latest",
                    "cwd": "/workspace",
                    "prompt": "Create a short HTML presentation.",
                    "metadata": {"task_family": "presentation", "requires_tool_execution": False, "verifier": {"command": "true"}},
                }
            ],
        }
    )

    item = result["results"][0]
    system_message = item["conversations"][0]["value"]
    assert result["success"] is True
    assert "FRONTEND SLIDES SKILL CONTENT" in system_message
    assert "Trajectory export format:" in system_message
    assert system_message.index("FRONTEND SLIDES SKILL CONTENT") < system_message.index("Trajectory export format:")
    assert requests[0]["messages"][0]["content"] == system_message


def test_openai_rollout_injects_preloaded_skill(monkeypatch):
    requests = []

    class FakeOpenAIClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            requests.append(kwargs)
            return _fake_openai_response(content="The presentation is complete.")

    monkeypatch.setattr("trajectory_server.OpenAI", FakeOpenAIClient)
    monkeypatch.setattr("trajectory_server.get_tool_definitions", lambda enabled_toolsets, quiet_mode=True: [])
    monkeypatch.setattr("trajectory_server._register_task_environment", lambda prompt_data, task_id: None)
    monkeypatch.setattr("trajectory_server._cleanup_task_environment", lambda task_id: None)
    monkeypatch.setattr(
        "agent.skill_commands.build_preloaded_skills_prompt",
        lambda skills, task_id=None: ("FRONTEND SLIDES SKILL CONTENT", ["frontend-slides"], []),
    )

    result = _run_rollouts(
        {
            "runner": "openai_tool_call",
            "task_contract": "on_policy",
            "distribution": "terminal_only",
            "terminal_env": "docker",
            "skills": ["frontend-slides"],
            "tasks": [
                {
                    "task_id": "slides-001",
                    "source": "trajectory_lab_synthetic",
                    "environment_id": "presentation_html",
                    "docker_image": "hermes-trajectory/presentation-html:latest",
                    "cwd": "/workspace",
                    "prompt": "Create a short HTML presentation.",
                    "metadata": {"task_family": "presentation", "requires_tool_execution": False, "verifier": {"command": "true"}},
                }
            ],
        }
    )

    item = result["results"][0]
    system_message = item["conversations"][0]["value"]
    assert result["success"] is True
    assert "FRONTEND SLIDES SKILL CONTENT" in system_message
    assert requests[0]["messages"][0]["content"] == system_message


def test_missing_preloaded_skill_fails_by_default(monkeypatch):
    monkeypatch.setattr("trajectory_server.get_tool_definitions", lambda enabled_toolsets, quiet_mode=True: [])
    monkeypatch.setattr(
        "agent.skill_commands.build_preloaded_skills_prompt",
        lambda skills, task_id=None: ("", [], ["frontend-slides"]),
    )

    result = _run_rollouts(
        {
            "runner": "xml_tool_call",
            "task_contract": "on_policy",
            "distribution": "terminal_only",
            "terminal_env": "docker",
            "skills": ["frontend-slides"],
            "tasks": [
                {
                    "task_id": "slides-001",
                    "source": "trajectory_lab_synthetic",
                    "environment_id": "presentation_html",
                    "docker_image": "hermes-trajectory/presentation-html:latest",
                    "cwd": "/workspace",
                    "prompt": "Create a short HTML presentation.",
                    "metadata": {"task_family": "presentation", "requires_tool_execution": False, "verifier": {"command": "true"}},
                }
            ],
        }
    )

    item = result["results"][0]
    assert result["success"] is False
    assert item["success"] is False
    assert item["conversations"] == []
    assert "Unknown skill(s): frontend-slides" in item["error"]


def test_run_rollouts_emits_request_and_task_summary_logs(monkeypatch, caplog):
    monkeypatch.setattr(
        "trajectory_server._run_xml_tool_rollout",
        lambda prompt_index, prompt_data, config: {
            "success": True,
            "prompt_index": prompt_index,
            "task_id": prompt_data["task_id"],
            "conversations": [],
            "completed": True,
            "partial": False,
            "api_calls": 1,
            "toolsets_used": ["terminal"],
            "tool_stats": {},
            "metadata": {"task_family": "unit-tests"},
            "runner": "xml_tool_call",
        },
    )

    with caplog.at_level(logging.INFO):
        result = _run_rollouts(
            {
                "runner": "xml_tool_call",
                "task_contract": "on_policy",
                "reward_mode": "none",
                "distribution": "terminal_only",
                "terminal_env": "docker",
                "tasks": [
                    {
                        "task_id": "python_unittest-001",
                        "source": "trajectory_lab_synthetic",
                        "environment_id": "python_unittest",
                        "docker_image": "hermes-trajectory/python-unittest:latest",
                        "cwd": "/workspace",
                        "prompt": "Task ID: python_unittest-001\nInvestigate and fix the failing Python unit test.",
                        "metadata": {"task_family": "unit-tests"},
                    }
                ],
            }
        )

    assert result["success"] is True
    assert "Trajectory rollout request started runner=xml_tool_call tasks=1" in caplog.text
    assert "Starting trajectory task task_id=python_unittest-001" in caplog.text
    assert "Finished trajectory task task_id=python_unittest-001" in caplog.text
    assert "Trajectory rollout request finished runner=xml_tool_call success=True tasks=1 succeeded=1 failed=0" in caplog.text


def test_run_rollouts_warns_when_multimodal_metadata_has_no_top_level_image_input(monkeypatch, caplog):
    monkeypatch.setattr(
        "trajectory_server._run_xml_tool_rollout",
        lambda prompt_index, prompt_data, config: {
            "success": True,
            "prompt_index": prompt_index,
            "task_id": prompt_data["task_id"],
            "conversations": [],
            "completed": True,
            "partial": False,
            "api_calls": 1,
            "toolsets_used": ["vision"],
            "tool_stats": {},
            "metadata": prompt_data.get("metadata") or {},
            "runner": "xml_tool_call",
        },
    )

    with caplog.at_level(logging.WARNING):
        result = _run_rollouts(
            {
                "runner": "xml_tool_call",
                "task_contract": "on_policy",
                "reward_mode": "none",
                "distribution": "terminal_only",
                "terminal_env": "docker",
                "tasks": [
                    {
                        "task_id": "multimodal-001",
                        "source": "trajectory_lab_nemotron_multimodal",
                        "environment_id": "multimodal_vision_brief",
                        "docker_image": "hermes-trajectory/multimodal-vision-brief:latest",
                        "cwd": "/workspace",
                        "prompt": "Describe the attached image.",
                        "metadata": {
                            "task_family": "vision-answer-only",
                            "modality": "image+text",
                            "required_toolsets": ["vision"],
                            "image_delivery": "inline_data_url",
                        },
                    }
                ],
            }
        )

    assert result["success"] is True
    assert "declares multimodal metadata but has no top-level image input" in caplog.text
    assert "metadata_keys=[" in caplog.text
    assert "image_delivery" in caplog.text
    assert "modality" in caplog.text
    assert "required_toolsets" in caplog.text
    assert "task_family" in caplog.text


def test_xml_rollout_marks_planning_only_reply_incomplete(monkeypatch):
    class FakeOpenAIClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            return _fake_openai_response(
                content="Plan: first I should inspect the repository before making any changes.",
                tool_calls=None,
                finish_reason="stop",
            )

    monkeypatch.setattr("trajectory_server.OpenAI", FakeOpenAIClient)
    monkeypatch.setattr(
        "trajectory_server.get_tool_definitions",
        lambda enabled_toolsets, quiet_mode=True: [
            {
                "type": "function",
                "function": {
                    "name": "terminal",
                    "description": "run shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            }
        ],
    )
    monkeypatch.setattr("trajectory_server._register_task_environment", lambda prompt_data, task_id: None)
    monkeypatch.setattr("trajectory_server._cleanup_task_environment", lambda task_id: None)

    result = _run_rollouts(
        {
            "runner": "xml_tool_call",
            "task_contract": "on_policy",
            "distribution": "terminal_only",
            "terminal_env": "docker",
            "tasks": [
                {
                    "task_id": "python_unittest-001",
                    "source": "trajectory_lab_synthetic",
                    "environment_id": "python_unittest",
                    "docker_image": "hermes-trajectory/python-unittest:latest",
                    "cwd": "/workspace",
                    "prompt": "Task ID: python_unittest-001\nInvestigate and fix the failing Python unit test.",
                    "metadata": {"task_family": "unit-tests", "verifier": {"command": "true"}},
                }
            ],
        }
    )

    item = result["results"][0]
    # A planning-only reply is a model-side protocol failure, not an
    # infrastructure failure: the request is still reported as processed, with an
    # explicit end reason, so the driver can score whatever the workspace holds.
    assert result["success"] is True
    assert item["success"] is True
    assert item["end_reason"] == "protocol_failure"
    assert item["completed"] is False
    assert item["partial"] is True
    assert item["error"] == "model_returned_no_tool_call_or_final"
    assert item["conversations"][-1]["value"].startswith("Plan:")


def test_openai_tool_call_rollout_inlines_local_image_path_for_user_message(monkeypatch, tmp_path):
    requests = []
    image_path = tmp_path / "sample.png"
    image_path.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
        b"\x00\x00\x00\x0cIDATx\x9cc``\x00\x00\x00\x02\x00\x01H\xaf\xa4q"
        b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    class FakeOpenAIClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            requests.append(kwargs)
            return _fake_openai_response(
                content="The image is available and I can answer from it.",
                tool_calls=None,
                finish_reason="stop",
            )

    monkeypatch.setattr("trajectory_server.OpenAI", FakeOpenAIClient)
    monkeypatch.setattr(
        "trajectory_server.get_tool_definitions",
        lambda enabled_toolsets, quiet_mode=True: [],
    )
    monkeypatch.setattr("trajectory_server._register_task_environment", lambda prompt_data, task_id: None)
    monkeypatch.setattr("trajectory_server._cleanup_task_environment", lambda task_id: None)

    result = _run_rollouts(
        {
            "runner": "openai_tool_call",
            "task_contract": "on_policy",
            "distribution": "terminal_only",
            "terminal_env": "docker",
            "tasks": [
                {
                    "task_id": "multimodal-001",
                    "source": "trajectory_lab_nemotron_multimodal",
                    "environment_id": "multimodal_vision_brief",
                    "docker_image": "hermes-trajectory/multimodal-vision-brief:latest",
                    "cwd": "/workspace",
                    "prompt": "Describe the attached image.",
                    "image_path": str(image_path),
                    "metadata": {
                        "task_family": "vision-answer-only",
                        "requires_tool_execution": False,
                    },
                }
            ],
        }
    )

    item = result["results"][0]
    assert result["success"] is True
    assert item["success"] is True
    assert item["completed"] is True
    first_user_message = requests[0]["messages"][1]
    assert first_user_message["role"] == "user"
    assert isinstance(first_user_message["content"], list)
    assert first_user_message["content"][0]["type"] == "image_url"
    assert first_user_message["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert first_user_message["content"][1] == {"type": "text", "text": "Describe the attached image."}


def test_openai_tool_call_rollout_executes_tool_and_returns_final_answer(monkeypatch):
    requests = []

    tool_calls = [
        SimpleNamespace(
            id="call-terminal-1",
            function=SimpleNamespace(
                name="terminal",
                arguments=json.dumps({"command": "pwd"}),
            ),
        )
    ]
    responses = [
        _fake_openai_response(content="", tool_calls=tool_calls, finish_reason="tool_calls"),
        _fake_openai_response(
            content="I inspected the workspace, confirmed the command output, and completed the task.",
            tool_calls=None,
            finish_reason="stop",
        ),
    ]

    class FakeOpenAIClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            requests.append(kwargs)
            return responses.pop(0)

    monkeypatch.setattr("trajectory_server.OpenAI", FakeOpenAIClient)
    monkeypatch.setattr(
        "trajectory_server.get_tool_definitions",
        lambda enabled_toolsets, quiet_mode=True: [
            {
                "type": "function",
                "function": {
                    "name": "terminal",
                    "description": "run shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            }
        ],
    )
    monkeypatch.setattr(
        "trajectory_server.handle_function_call",
        lambda name, args, **kwargs: json.dumps({"success": True, "output": "/workspace\n", "exit_code": 0}),
    )
    monkeypatch.setattr("trajectory_server._register_task_environment", lambda prompt_data, task_id: None)
    monkeypatch.setattr("trajectory_server._cleanup_task_environment", lambda task_id: None)

    result = _run_rollouts(
        {
            "runner": "openai_tool_call",
            "task_contract": "on_policy",
            "distribution": "terminal_only",
            "terminal_env": "docker",
            "model": "Qwen/Qwen3.6-27B",
            "model_base_url": "http://192.0.2.10:30000/v1",
            "api_key": "EMPTY",
            "tasks": [
                {
                    "task_id": "python_unittest-001",
                    "source": "trajectory_lab_synthetic",
                    "environment_id": "python_unittest",
                    "docker_image": "hermes-trajectory/python-unittest:latest",
                    "cwd": "/workspace",
                    "prompt": "Task ID: python_unittest-001\nInvestigate and fix the failing Python unit test.",
                    "metadata": {"task_family": "unit-tests"},
                }
            ],
        }
    )

    item = result["results"][0]
    assert result["success"] is True
    assert item["success"] is True
    assert item["completed"] is True
    assert item["partial"] is False
    assert item["tool_stats"]["terminal"]["count"] == 1
    assert item["tool_stats"]["terminal"]["success"] == 1
    assert "<tool_call>" in item["conversations"][2]["value"]
    assert "<function=terminal>" in item["conversations"][2]["value"]
    assert "<parameter=command>pwd</parameter>" in item["conversations"][2]["value"]
    assert "<tool_response>" in item["conversations"][3]["value"]
    assert "/workspace\\n" in item["conversations"][3]["value"]
    assert item["conversations"][-1]["value"].startswith("I inspected the workspace")
    assert requests[0]["tool_choice"] == "auto"
    assert requests[0]["tools"][0]["function"]["name"] == "terminal"
    tool_messages = [message for message in requests[1]["messages"] if message.get("role") == "tool"]
    assert tool_messages
    assert tool_messages[-1]["tool_call_id"] == "call-terminal-1"


def test_openai_tool_call_runner_rejects_planning_only_reply(monkeypatch):
    class FakeOpenAIClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            return _fake_openai_response(
                content="Plan: I will inspect the repository and then decide what to do.",
                tool_calls=None,
                finish_reason="stop",
            )

    monkeypatch.setattr("trajectory_server.OpenAI", FakeOpenAIClient)
    monkeypatch.setattr(
        "trajectory_server.get_tool_definitions",
        lambda enabled_toolsets, quiet_mode=True: [
            {
                "type": "function",
                "function": {
                    "name": "terminal",
                    "description": "run shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            }
        ],
    )
    monkeypatch.setattr("trajectory_server._register_task_environment", lambda prompt_data, task_id: None)
    monkeypatch.setattr("trajectory_server._cleanup_task_environment", lambda task_id: None)

    result = _run_rollouts(
        {
            "runner": "openai_tool_call",
            "task_contract": "on_policy",
            "distribution": "terminal_only",
            "terminal_env": "docker",
            "tasks": [
                {
                    "task_id": "python_unittest-001",
                    "source": "trajectory_lab_synthetic",
                    "environment_id": "python_unittest",
                    "docker_image": "hermes-trajectory/python-unittest:latest",
                    "cwd": "/workspace",
                    "prompt": "Task ID: python_unittest-001\nInvestigate and fix the failing Python unit test.",
                    "metadata": {"task_family": "unit-tests"},
                }
            ],
        }
    )

    item = result["results"][0]
    assert result["success"] is False
    assert item["success"] is False
    assert item["completed"] is False
    assert item["partial"] is True
    assert item["error"] == "model_returned_no_tool_call_or_final"
    assert item["conversations"][-1]["value"].startswith("Plan:")


def _start_test_server(monkeypatch, payload):
    from http.server import ThreadingHTTPServer

    monkeypatch.setattr("trajectory_server._run_rollouts", lambda request_payload: payload(request_payload))
    server = ThreadingHTTPServer(("127.0.0.1", 0), _TrajectoryRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _request_json(port, method, path, payload=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    body = None
    request_headers = dict(headers or {})
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        request_headers.setdefault("Content-Type", "application/json")
        request_headers["Content-Length"] = str(len(body))
    connection.request(method, path, body=body, headers=request_headers)
    response = connection.getresponse()
    raw = response.read()
    connection.close()
    return response.status, json.loads(raw.decode("utf-8"))


def test_health_endpoint_is_public(monkeypatch):
    server, thread = _start_test_server(monkeypatch, lambda request_payload: {"ok": True})
    try:
        status, payload = _request_json(server.server_port, "GET", "/health")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert status == 200
    assert payload == {"ok": True, "service": "hermes-trajectory-server"}


def test_rollout_endpoint_requires_bearer_token_when_configured(monkeypatch):
    monkeypatch.setenv("HERMES_TRAJECTORY_SERVER_TOKEN", "secret-token")
    server, thread = _start_test_server(monkeypatch, lambda request_payload: {"ok": True})
    try:
        status, payload = _request_json(server.server_port, "POST", "/v1/trajectory_rollouts", payload={"tasks": []})
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert status == 401
    assert payload == {"error": "Unauthorized"}


def test_rollout_endpoint_returns_runner_payload(monkeypatch):
    captured = {}

    def fake_run_rollouts(request_payload):
        captured.update(request_payload)
        return {"success": True, "completed": 1, "results": [{"task_id": "smoke-1"}]}

    server, thread = _start_test_server(monkeypatch, fake_run_rollouts)
    try:
        status, payload = _request_json(
            server.server_port,
            "POST",
            "/v1/trajectory_rollouts",
            payload={"tasks": [{"task_id": "smoke-1", "prompt": "hello"}], "model": "test-model"},
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert status == 200
    assert payload == {"success": True, "completed": 1, "results": [{"task_id": "smoke-1"}]}
    assert captured == {"tasks": [{"task_id": "smoke-1", "prompt": "hello"}], "model": "test-model"}
