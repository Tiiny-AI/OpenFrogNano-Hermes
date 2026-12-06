"""Artifact integrity and burst acceptance at the real transport boundaries."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import shlex
import socket
import sys

import pytest

from trajectory_server import _TrajectoryHTTPServer, _TrajectoryRequestHandler, _run_patch_export

from tools.environments.base import BaseEnvironment, _popen_bash


class FixtureShell(BaseEnvironment):
    """Exercise the production shell transport using a temporary test workspace."""

    def get_temp_dir(self):
        return self.cwd

    def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
        return _popen_bash(["bash", "-c", cmd_string], stdin_data=stdin_data,
                           start_new_session=True)

    def cleanup(self):
        for path in (self._snapshot_path, self._cwd_file):
            Path(path).unlink(missing_ok=True)


def test_listener_accepts_a_batch_before_request_dispatch():
    # Hold off serve_forever: a batch must fit in the pending-connection queue
    # even when dispatch is temporarily busy. No model or Docker is involved.
    clients = []
    with _TrajectoryHTTPServer(("127.0.0.1", 0), _TrajectoryRequestHandler) as server:
        try:
            for _ in range(64):
                clients.append(socket.create_connection(server.server_address, timeout=5))
        finally:
            for client in clients:
                client.close()


@pytest.mark.parametrize("already_initialized", [True, False])
@pytest.mark.parametrize("deleted_cwd", [True, False])
def test_patch_export_preserves_large_compressed_artifact(tmp_path, monkeypatch, already_initialized, deleted_cwd):

    # Incompressible enough to exceed both the 50 KB terminal cap and the
    # default 4 KB verifier metadata cap. Compare decoded bytes, not lengths.
    patch = b"".join(hashlib.sha256(str(i).encode()).digest() for i in range(10000))
    payload = ("FN_PATCH_SHA256=" + hashlib.sha256(patch).hexdigest() + "\n"
               "FN_PATCH_GZIP_BASE64=" + base64.b64encode(gzip.compress(patch)).decode() + "\n"
               "FN_PATCH_BYTES=" + str(len(patch)) + "\n")
    artifact = tmp_path / "artifact.txt"
    artifact.write_text(payload)
    env = FixtureShell(cwd=str(tmp_path), timeout=15)
    if deleted_cwd:
        gone = tmp_path / "temporary-workdir"
        gone.mkdir()
        assert env.execute("cd " + shlex.quote(str(gone)))["returncode"] == 0
        gone.rmdir()
    lookups = iter([env] if already_initialized else [None, env])
    monkeypatch.setattr("tools.terminal_tool.get_active_env", lambda _: next(lookups))
    initialized = []
    monkeypatch.setattr("tools.terminal_tool.terminal_tool", lambda command, **kw:
                        initialized.append(command) or '{"exit_code": 0}')
    monkeypatch.setenv("HERMES_VERIFIER_OUTPUT_LIMIT", "4000")
    command = shlex.join([sys.executable, "-c", "import sys; print(open(sys.argv[1]).read(), end='')", str(artifact)])
    try:
        result = _run_patch_export({"command": command}, "artifact-test", 15, cwd=str(tmp_path))
    finally:
        env.cleanup()
    assert result["status"] == "passed"
    assert result["output"] == payload
    fields = dict(line.split("=", 1) for line in result["output"].splitlines())
    assert gzip.decompress(base64.b64decode(fields["FN_PATCH_GZIP_BASE64"])) == patch
    assert initialized == ([] if already_initialized else ["true"])


def test_patch_export_reports_failed_bootstrap(monkeypatch):
    monkeypatch.setattr("tools.terminal_tool.get_active_env", lambda _: None)
    monkeypatch.setattr("tools.terminal_tool.terminal_tool", lambda *a, **k:
                        '{"exit_code": -1, "error": "sandbox unavailable"}')
    assert _run_patch_export({"command": "unused"}, "missing", 15)["status"] == "infra_error"


def test_patch_export_streams_large_stdin_without_truncation(tmp_path, monkeypatch):
    payload = json.dumps(dict(tests=["case-%04d-" % i + "x" * 100 for i in range(2225)],
                              note="Unicode 输入\nsecond line"), ensure_ascii=False)
    assert len(payload.encode()) > 128 * 1024
    program = ("import sys,json,hashlib; raw=sys.stdin.buffer.read(); "
               "p=json.loads(raw); print(json.dumps(dict(count=len(p['tests']),"
               "sha256=hashlib.sha256(raw).hexdigest(),note=p['note'])))")
    command = shlex.join([sys.executable, "-c", program])
    env = FixtureShell(cwd=str(tmp_path), timeout=15)
    monkeypatch.setattr("tools.terminal_tool.get_active_env", lambda _: env)
    try:
        result = _run_patch_export(dict(command=command, stdin_data=payload), "stdin-export", 15,
                                   cwd=str(tmp_path))
        assert result["status"] == "passed"
        output = json.loads(result["output"])
        assert output == dict(count=2225, sha256=hashlib.sha256(payload.encode()).hexdigest(),
                              note="Unicode 输入\nsecond line")
        # Incomplete input returns a failure; it cannot masquerade as a complete export.
        broken = _run_patch_export(dict(command=command, stdin_data=payload[:-10]), "stdin-export", 15,
                                   cwd=str(tmp_path))
        assert not broken["passed"]
    finally:
        env.cleanup()


@pytest.mark.parametrize("stdin_data", [123, {}, [], b"bytes"])
def test_patch_export_rejects_invalid_stdin_before_initializing(monkeypatch, stdin_data):
    monkeypatch.setattr("tools.terminal_tool.get_active_env", lambda _: pytest.fail("Unexpected initialization"))
    with pytest.raises(ValueError, match="patch_export.stdin_data"):
        _run_patch_export(dict(command="unused", stdin_data=stdin_data), "bad-input", 15)


def test_patch_export_collects_output_after_shell_exit(tmp_path, monkeypatch):

    payload = "FN_PATCH_BYTES=0\nFN_PATCH_SHA256=" + hashlib.sha256(b"").hexdigest() + "\n"
    payload += "FN_PATCH_GZIP_BASE64=" + base64.b64encode(gzip.compress(b"")).decode() + "\n"
    child = "import time; time.sleep(0.8); print(" + repr(payload) + ", end='')"
    program = "import subprocess,sys; subprocess.Popen([sys.executable,'-c'," + repr(child) + "])"
    env = FixtureShell(cwd=str(tmp_path), timeout=10)
    monkeypatch.setattr("tools.terminal_tool.get_active_env", lambda _: env)
    try:
        result = _run_patch_export(
            {"command": shlex.join([sys.executable, "-c", program])}, "late-export", 10,
            cwd=str(tmp_path),
        )
        assert result["passed"] and result["status"] == "passed"
        assert result["output"] == payload
    finally:
        env.cleanup()


@pytest.mark.parametrize("returncode", [0, 124])
def test_patch_export_incomplete_output_is_infrastructure_error(monkeypatch, returncode):
    from types import SimpleNamespace

    def execute(command, **kwargs):
        assert kwargs["require_complete_output"] is True
        return dict(returncode=returncode, output="partial export", output_complete=False)

    monkeypatch.setattr("tools.terminal_tool.get_active_env", lambda _: SimpleNamespace(execute=execute))
    result = _run_patch_export({"command": "trusted export"}, "incomplete-export", 10)
    assert result["status"] == "infra_error" and not result["passed"]
    assert result["exit_code"] == returncode and result["output"] == "partial export"
