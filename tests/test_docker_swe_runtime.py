"""Offline contracts for the tool surface and per-episode Docker lifecycle."""

from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier
from types import SimpleNamespace

import pytest

from tools import dispatch as model_tools
import trajectory_server
from tests.test_trajectory_transport import FixtureShell
from tools import files as file_tools, process as process_registry
from sandbox import session as terminal_tool


def test_fixed_catalog_and_dispatch():
    def names(**kwargs):
        return [tool["function"]["name"] for tool in model_tools.get_tool_definitions(**kwargs)]

    assert names() == ["patch", "process", "read_file", "search_files", "terminal", "write_file"]
    assert names(enabled_toolsets=["terminal"]) == ["process", "terminal"]
    assert names(disabled_toolsets=["terminal"]) == ["patch", "read_file", "search_files", "write_file"]
    assert names(enabled_toolsets=[]) == []
    for tool in ("todo", "submit_artifacts", "tool_search"):
        assert "error" in json.loads(model_tools.handle_function_call(tool, {}))
    assert "error" in json.loads(model_tools.handle_function_call("terminal", {}, enabled_tools=[]))
    missing = json.loads(model_tools.handle_function_call("terminal", {}))
    assert missing["missing_required_arguments"] == ["command"]
    assert model_tools.coerce_tool_args("read_file", {"offset": "3"}) == {"offset": 3}


def test_docker_only(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("TERMINAL_ENV", raising=False)
    assert terminal_tool.environment_config()["env_type"] == "docker"
    for other in ("local", "ssh", "modal", "singularity"):
        with pytest.raises(ValueError, match="Docker SWE"):
            trajectory_server._build_config({"terminal_env": other})
        with pytest.raises(ValueError, match="Docker SWE"):
            terminal_tool.register_task_env_overrides("rejected", {"env_type": other})
        with pytest.raises(ValueError, match="Docker SWE"):
            terminal_tool.create_environment(other, "", "/", 2)
    with pytest.raises(ValueError, match="Docker SWE"):
        monkeypatch.setenv("TERMINAL_ENV", "local")
        terminal_tool.environment_config()


def test_first_file_call_shares_workspace_with_terminal(monkeypatch, tmp_path):
    from sandbox.docker import _docker_volume_uses_host_path
    from tools import approval
    monkeypatch.setattr(approval, "_get_approval_config", lambda: {"mode": "off", "deny": ["*fixture-denied*"]})
    mount = f"{tmp_path}:/taskpilot-input:ro"
    created = []
    ready = Barrier(2)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setattr(terminal_tool, "_start_cleanup_thread", lambda: None)

    def docker(**options):
        created.append(options)
        env = FixtureShell(cwd=options["cwd"], timeout=options["timeout"])
        env.has_host_bind_mount = any(_docker_volume_uses_host_path(vol) for vol in options["volumes"])
        return env

    monkeypatch.setattr(terminal_tool, "_DockerEnvironment", docker)
    task = "first-file"
    terminal_tool.register_task_env_overrides(task, {
        "docker_image": "prepared:fixture", "cwd": str(tmp_path), "network": False,
        "docker_volumes": [mount], "docker_env": {"PIP_INDEX_URL": "fixture"}, "container_pids_limit": 55,
    })
    for filename in ("sample.txt", "other.txt"):
        (tmp_path / filename).write_text("alpha\n")
    try:
        def read(filename):
            ready.wait()
            return json.loads(model_tools.handle_function_call("read_file", {"path": filename}, task))

        with ThreadPoolExecutor(2) as pool:
            reads = list(pool.map(read, ("sample.txt", "other.txt")))
        assert all("alpha" in item.get("content", "") for item in reads), reads
        assert len(created) == 1
        assert created[0]["volumes"] == [mount]
        assert created[0]["image"] == "prepared:fixture"
        assert created[0]["network"] is False and created[0]["pids_limit"] == 55
        assert created[0]["env"] == {"PIP_INDEX_URL": "fixture"}
        def call(name, **args):
            return json.loads(model_tools.handle_function_call(name, args, task))

        # Re-registering options does not unmount volumes from a running container.
        terminal_tool.register_task_env_overrides(task, {"cwd": str(tmp_path), "docker_volumes": []})
        denied = call("terminal", command="echo fixture-denied > marker")
        assert denied["status"] == "blocked" and "fixture-denied" in denied["error"]
        assert not (tmp_path / "marker").exists()
        assert call("terminal", command="cat sample.txt")["output"].strip() == "alpha"
        assert "error" not in call("write_file", path="new.txt", content="first\n")
        assert "error" not in call("patch", mode="replace", path="new.txt", old_string="first", new_string="second")
        assert "second" in call("read_file", path="new.txt")["content"]
        assert call("read_file", path="new.txt")["status"] == "unchanged"
        assert call("terminal", command="echo third > new.txt")["exit_code"] == 0
        assert "third" in call("read_file", path="new.txt")["content"]
        assert "new.txt" in str(call("search_files", pattern="third", path=str(tmp_path)))
        assert call("process", action="list") == {"processes": []}
        background = call("terminal", command="sleep 0.1 && echo done", background=True)
        process_id = background["session_id"]
        result = call("process", action="wait", session_id=process_id, timeout=10)
        assert result["status"] == "exited" and result["exit_code"] == 0, result
        assert "done" in call("process", action="log", session_id=process_id)["output"]
        assert len(created) == 1
    finally:
        terminal_tool.cleanup_vm(task, force_remove=True, wait=True)
        terminal_tool.clear_task_env_overrides(task)
    with pytest.raises(RuntimeError, match="closed"):
        file_tools._get_file_ops(task)
    assert len(created) == 1


def test_process_access_is_scoped_to_the_task(monkeypatch):
    registry = process_registry.process_registry
    monkeypatch.setattr(registry, "get", lambda _: SimpleNamespace(task_id="owner"))
    monkeypatch.setattr(registry, "poll", lambda _: {"status": "running"})
    for task, expected in (("owner", "status"), ("other", "error")):
        result = model_tools.handle_function_call("process", {"action": "poll", "session_id": "p"}, task)
        assert expected in json.loads(result)


def test_cleanup_fences_a_file_call_during_creation(monkeypatch):
    """A timed-out file-first call must release a sandbox that finishes booting late."""
    from threading import Event

    task = "late-file"
    creating, release, cleaned = Event(), Event(), Event()
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setattr(terminal_tool, "_start_cleanup_thread", lambda: None)

    def create(**kwargs):
        creating.set()
        assert release.wait(timeout=5)
        return SimpleNamespace(cleanup=lambda *, force_remove: cleaned.set() if force_remove else None,
                               wait_for_cleanup=lambda timeout: cleaned.is_set())

    monkeypatch.setattr(terminal_tool, "create_environment", create)
    terminal_tool.register_task_env_overrides(task, {"docker_image": "fixture"})
    with ThreadPoolExecutor(2) as pool:
        opening = pool.submit(file_tools._get_file_ops, task)
        assert creating.wait(timeout=5)
        # The close fence is set before cleanup waits for the creator's lock.
        class CloseFence(set):
            def add(self, key):
                super().add(key)
                if key == task:
                    fenced.set()

        fenced = Event()
        monkeypatch.setattr(terminal_tool, "_closed_environments", CloseFence(terminal_tool._closed_environments))
        closing = pool.submit(terminal_tool.cleanup_vm, task, force_remove=True, wait=True)
        try:
            assert fenced.wait(timeout=5)
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="closed"):
            opening.result(timeout=5)
        closing.result(timeout=5)
    assert cleaned.is_set()
    assert terminal_tool.get_active_env(task) is None
    terminal_tool.clear_task_env_overrides(task)


@pytest.mark.parametrize("removed,output,code", [(True, "", 0), (False, "", 0), (True, "fixture", 0), (True, "", 1)])
def test_one_off_container_removal_is_confirmed(monkeypatch, removed, output, code):
    from sandbox import docker

    events = []
    env = SimpleNamespace(_container_id="fixture", _docker_exe="docker-fixture")
    def cleanup(*, force_remove):
        assert force_remove
        env._container_id = None
        events.append("cleanup")
    def wait(*, timeout):
        assert timeout is None
        events.append("wait")
        return removed
    def verify(args, **kwargs):
        assert args == ["docker-fixture", "ps", "-aq", "--filter", "id=fixture"]
        events.append("verify")
        return SimpleNamespace(returncode=code, stdout=output)
    env.cleanup, env.wait_for_cleanup = cleanup, wait
    monkeypatch.setattr(docker.subprocess, "run", verify)
    if not removed or output or code:
        with pytest.raises(RuntimeError):
            docker.DockerEnvironment.remove_and_verify(env)
    else:
        docker.DockerEnvironment.remove_and_verify(env)
    assert events == (["cleanup", "wait", "verify"] if removed else ["cleanup", "wait"])


def test_parallel_rollouts_keep_their_own_tool_deadlines(monkeypatch):
    from sandbox.limits import episode_timeouts
    from tools.dispatch import _get_tool_call_timeout

    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_TIMEOUT", "98")
    monkeypatch.setenv("HERMES_TOOL_CALL_TIMEOUT", "99")
    barrier = Barrier(2)
    seen = {}

    def observe(index, task, config):
        barrier.wait(timeout=5)
        seen[task["task_id"]] = (terminal_tool.environment_config()["timeout"], _get_tool_call_timeout())
        return {"success": True}

    api = trajectory_server.service
    monkeypatch.setattr(api, "run_xml", observe)
    def rollout(t):
        payload = dict(tasks=[dict(task_id=str(t), prompt="Check the fixture")], task_contract="legacy",
                       reward_mode="none", command_timeout=t, tool_call_timeout=t+5)
        assert api.run_rollouts(payload)["success"]
        assert episode_timeouts.get() is None
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(rollout, (12, 42)))
    assert seen == {"12": (12, 17), "42": (42, 47)}
    assert terminal_tool.environment_config()["timeout"] == 98
    assert _get_tool_call_timeout() == 99


@pytest.mark.parametrize("mode", ["smart", "manual"])
@pytest.mark.parametrize("choice,allowed", [("deny", False), ("once", True)])
def test_mounted_command_manual_review(monkeypatch, mode, choice, allowed):
    from tools import approval, tirith_security

    monkeypatch.setattr(approval, "_get_approval_config", lambda: {"mode": mode})
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(approval, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(approval, "_command_matches_permanent_allowlist", lambda _: False)
    monkeypatch.setattr(approval, "detect_dangerous_command", lambda _: (True, "fixture-pattern", "test rule"))
    monkeypatch.setattr(tirith_security, "check_command_security", lambda _: {"action": "allow"})
    decisions = []
    def decide(command, description, **kwargs):
        decisions.append(command)
        return choice
    outcome = approval.check_all_command_guards("echo check", "docker", approval_callback=decide,
                                                has_host_access=True)
    assert outcome["approved"] is allowed
    assert decisions == ["echo check"]


@pytest.mark.parametrize("subdir,profile", [(".", "default"), ("profiles/team-1", "team-1"),
                                             ("profiles/INVALID", "custom")])
def test_docker_profile_label_survives_cli_removal(monkeypatch, tmp_path, subdir, profile):
    from sandbox.docker import _get_active_profile_name
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / subdir))
    assert _get_active_profile_name() == profile


@pytest.mark.parametrize("source,bind", [("/fixture/input", True), ("fixture-volume", False)])
def test_command_guard_records_mounts_from_docker_run(monkeypatch, source, bind):
    from sandbox import docker

    volume = f"{source}:/taskpilot-input:ro"
    monkeypatch.setattr(docker, "_ensure_docker_available", lambda: None)
    monkeypatch.setattr(docker, "find_docker", lambda: "docker-fixture")
    monkeypatch.setattr(docker, "_image_uses_init_entrypoint", lambda *args: False)
    monkeypatch.setattr(docker, "_egress_proxy_args_for_docker", lambda: ([], {}, []))

    class ReachedDockerRun(BaseException):
        pass

    env = docker.DockerEnvironment.__new__(docker.DockerEnvironment)
    def capture(args, **kwargs):
        assert args[:2] == ["docker-fixture", "run"]
        assert any(a == "-v" and b == volume for a, b in zip(args, args[1:]))
        assert env.has_host_bind_mount is bind
        raise ReachedDockerRun()
    monkeypatch.setattr(docker.subprocess, "run", capture)
    with pytest.raises(ReachedDockerRun):
        env.__init__("prepared:fixture", volumes=[volume], mount_hermes_resources=False,
                     persist_across_processes=False, preserve_image_home=True)
