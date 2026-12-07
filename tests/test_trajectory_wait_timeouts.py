"""RL opts into zero-scored wait timeouts; teacher/default callers keep their contract."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace as NS

import httpx
from openai import APITimeoutError
import pytest

import trajectory_server as server
from tests.test_termination_contract import _patch_harness, _payload, _fake_openai_response, TOOL_CALL


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('error', ['sdk', 'http', 'builtin'])
def test_llm_timeout_is_a_zero_outcome_only_when_requested(monkeypatch, enabled, error):
    _patch_harness(monkeypatch, [])
    cleaned = []
    monkeypatch.setattr(server, '_cleanup_task_environment', lambda _: cleaned.append(True))
    exc = {'sdk': APITimeoutError(request=httpx.Request('POST', 'http://test/v1')),
           'http': httpx.ReadTimeout('wait'), 'builtin': TimeoutError('wait')}[error]
    def create(**kwargs):
        raise exc
    monkeypatch.setattr(server, '_openai_client', lambda _: NS(chat=NS(completions=NS(create=create))))
    result = server._run_rollouts(_payload(
        timeout_as_failure=enabled, tool_timeout_as_failure=False))['results'][0]
    assert cleaned == [True]
    assert result['success'] is enabled
    if enabled:
        assert result['end_reason'] == 'time_limit' and result['score'] == result['reward'] == 0
        assert result['metadata']['wait_timeout'] and result['metadata']['timeout_stage'] == 'llm'
    else:
        assert 'wait_timeout' not in result['metadata']


@pytest.mark.parametrize('content', [dict(timeout=True, error='Tool execution exceeded timeout of 300s'),
    dict(exit_code=124, error='Command timed out after 300 seconds'),
    dict(exit_code=124, output='prefix\n[Command timed out after 300s]')])
@pytest.mark.parametrize('enabled', [False, True])
def test_tool_timeout_ends_only_opted_in_rollouts(monkeypatch, content, enabled):
    calls = _patch_harness(monkeypatch, [_fake_openai_response(content=TOOL_CALL),
                                       _fake_openai_response(content='<final>done</final>')])
    monkeypatch.setattr(server, 'handle_function_call', lambda *a, **k: json.dumps(content))
    result = server._run_rollouts(_payload(timeout_as_failure=enabled))['results'][0]
    assert result['success']
    assert len(calls) == (1 if enabled else 2)
    if enabled:
        assert result['end_reason'] == 'time_limit' and result['metadata']['timeout_stage'] == 'tool'
    else:
        assert not result['metadata'].get('wait_timeout')


def test_tool_timeout_override_returns_feedback_to_next_model_turn(monkeypatch):
    _patch_harness(monkeypatch, [])
    responses = iter([
        _fake_openai_response(content=TOOL_CALL),
        _fake_openai_response(content=TOOL_CALL.replace('>pwd<', '>echo recovered<')),
        _fake_openai_response(content='<final>done</final>'),
    ])
    observed = []
    commands = []

    def create(**kwargs):
        observed.append(kwargs['messages'][-1]['content'])
        return next(responses)

    def handle(name, args, **kwargs):
        commands.append(args['command'])
        if args['command'] == 'pwd':
            return json.dumps(dict(timeout=True, error='Tool execution exceeded timeout of 300s'))
        return json.dumps(dict(exit_code=0, output='recovered'))

    monkeypatch.setattr(server, 'handle_function_call', handle)
    monkeypatch.setattr(server, '_openai_client', lambda _: NS(chat=NS(completions=NS(create=create))))
    result = server._run_rollouts(_payload(
        timeout_as_failure=True, tool_timeout_as_failure=False))['results'][0]
    assert result['success'] and result['end_reason'] == 'natural_finish'
    assert 'wait_timeout' not in result['metadata']
    assert commands == ['pwd', 'echo recovered']
    assert 'Tool execution exceeded timeout of 300s' in observed[1]


@pytest.mark.parametrize('content', [dict(exit_code=124, output='normal user output'),
    dict(error='missing dependency timeout_helpers'), dict(output='timeout=True is text', exit_code=0)])
def test_non_timeout_tool_errors_are_not_reclassified(monkeypatch, content):
    _patch_harness(monkeypatch, [_fake_openai_response(content=TOOL_CALL),
                               _fake_openai_response(content='<final>done</final>')])
    monkeypatch.setattr(server, 'handle_function_call', lambda *a, **k: json.dumps(content))
    result = server._run_rollouts(_payload(timeout_as_failure=True))['results'][0]
    assert result['end_reason'] == 'natural_finish' and not result['metadata'].get('wait_timeout')


def test_timeout_stops_later_tools_in_same_turn(monkeypatch):
    seen = []
    def handle(name, args, **kwargs):
        seen.append(name)
        return json.dumps(dict(timeout=True, error='tool timeout'))
    monkeypatch.setattr(server, 'handle_function_call', handle)
    _, messages, count = server._execute_tool_calls(
        [dict(name='terminal', id=str(i), arguments={}) for i in range(2)],
        enabled_tool_names=['terminal'], task_id='t', tool_stats={}, stop_on_timeout=True)
    assert seen == ['terminal'] and len(messages) == count == 1


def test_model_client_keeps_requested_timeout_without_retrying(monkeypatch):
    calls = []
    monkeypatch.setattr(server, 'OpenAI', lambda **kwargs: calls.append(kwargs))
    server._openai_client(server._build_config(_payload(
        timeout_as_failure=True, tool_timeout_as_failure=False, request_timeout=600)))
    assert calls[-1]['timeout'] == 600 and calls[-1]['max_retries'] == 0
    server._openai_client(server._build_config(_payload(request_timeout=600)))
    assert 'max_retries' not in calls[-1]


def test_real_http_timeout_returns_valid_zero_without_api_retry(monkeypatch):
    _patch_harness(monkeypatch, [])
    # Restore the real SDK after the harness's local fake; only the model endpoint
    # is a real, owned loopback listener. No Docker/model/production calls occur.
    from openai import OpenAI
    monkeypatch.setattr(server, 'OpenAI', OpenAI)
    release, requests = threading.Event(), []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(self.path)
            release.wait(5)
        def log_message(self, *args):
            pass
    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        result = server._run_rollouts(_payload(timeout_as_failure=True, request_timeout=1,
            model_base_url=f'http://127.0.0.1:{http.server_port}/v1'))['results'][0]
        assert result['success'] and result['metadata']['timeout_stage'] == 'llm'
        assert result['score'] == result['reward'] == 0 and len(requests) == 1
    finally:
        release.set()
        http.shutdown()
        http.server_close()
        thread.join(timeout=2)


def test_patch_export_timeout_exception_keeps_a_structured_marker(monkeypatch):
    _patch_harness(monkeypatch, [_fake_openai_response(content='<final>done</final>')])
    def export(*args, **kwargs):
        raise TimeoutError('export wait expired')
    monkeypatch.setattr(server, '_run_patch_export', export)
    payload = _payload(timeout_as_failure=True, tool_timeout_as_failure=False)
    payload['tasks'][0]['patch_export'] = {'command': 'fixed export'}
    result = server._run_rollouts(payload)['results'][0]
    assert result['metadata']['patch_export']['wait_timeout']


@pytest.mark.parametrize('timeout', [True, False])
def test_patch_export_preserves_only_recognized_timeout_markers(monkeypatch, timeout):
    from sandbox import session as terminal_tool
    output = '[Command timed out after 300s]' if timeout else 'ordinary program exit'
    env = NS(execute=lambda *args, **kwargs: dict(returncode=124, output=output))
    monkeypatch.setattr(terminal_tool, 'get_active_env', lambda _: env)
    verdict = server._run_patch_export({'command': 'fixed export'}, 'owned-test', 300)
    assert bool(verdict.get('wait_timeout')) is timeout
