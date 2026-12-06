"""Real standard compression and local Chat HTTP; no model or sandbox services."""

from collections import Counter
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace as NS

import pytest

import trajectory_server as server
from trajectory_compression import TrajectoryCompression


@pytest.fixture
def backend(monkeypatch):
    from agent import context_compressor
    from agent.model_metadata import estimate_messages_tokens_rough

    def forbidden(*args, **kwargs):
        raise AssertionError('Trajectory summaries must use the episode transport')

    monkeypatch.setattr(context_compressor, 'call_llm', forbidden)
    state = NS(requests=[], counts=Counter(), mode='success', events=[], thinking=None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            assert self.path == '/v1/chat/completions'
            assert self.headers['Authorization'] == 'Bearer fixture-key'
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert all(not any(key.startswith('_') for key in message) for message in body['messages'])
            state.requests.append(deepcopy(body))
            if state.thinking is not None:
                assert body['thinking'] == dict(type='enabled' if state.thinking else 'disabled')
                assert body['reasoning_effort'] == 'high'
                if state.thinking and 'tools' in body:
                    for row in body['messages']:
                        if row['role'] != 'assistant':
                            continue
                        assert isinstance(row['reasoning_content'], str)
                        assert '<think>' not in (row.get('content') or '')
                        for call in row.get('tool_calls', []):
                            assert row['reasoning_content'] == '\n reasoning for ' + call['id'] + ' \n'
            else:
                assert 'thinking' not in body
            summary = 'tools' not in body
            state.counts['summary' if summary else 'agent'] += 1
            if summary and state.mode == 'http_error':
                self.send_response(503)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"fixture summary failure","type":"server_error"}}')
                return
            message = dict(role='assistant', content='done')
            finish, spent = 'stop', 8
            if summary:
                message['content'] = ('## Active Task\nImplement the requested behavior.\n'
                    '## Completed Actions\nInspected code and ran terminal checks.\n'
                    '## Key Decisions\nKeep repository requirements and existing tests.\n')
                spent = body.get('max_tokens', 64) if state.mode == 'spend_remaining' else 64
                if state.mode == 'unfinished':
                    finish = 'length'
            elif state.counts['agent'] <= 8:
                index = state.counts['agent']
                message.update(content=f'Observed step {index}. ' + ('repository evidence ' * 8000),
                    tool_calls=[dict(id=f'call-{index}', type='function',
                        function=dict(name='terminal', arguments=json.dumps(dict(command=f'check-{index}'))))])
            if state.thinking:
                message['reasoning_content'] = ('\n reasoning for call-' + str(state.counts['agent']) + ' \n'
                                                if not summary else 'summary reasoning')
            prompt_tokens = estimate_messages_tokens_rough(body['messages'])
            response = dict(id='fixture', object='chat.completion', created=0, model='fixture-teacher',
                choices=[dict(index=0, message=message, finish_reason=finish)],
                usage=dict(prompt_tokens=prompt_tokens, completion_tokens=spent, total_tokens=prompt_tokens+spent))
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    state.url = f'http://127.0.0.1:{http.server_port}/v1'
    monkeypatch.setattr(server, 'get_tool_definitions', lambda **kw: [dict(type='function', function=dict(
        name='terminal', description='Run a command', parameters=dict(type='object', properties={})) )])
    monkeypatch.setattr(server, '_register_task_environment', lambda *args: None)
    monkeypatch.setattr(server, '_cleanup_task_environment', lambda *args: state.events.append('cleanup'))
    monkeypatch.setattr(server, '_run_patch_export', lambda *args, **kwargs:
                        state.events.append('export') or dict(passed=True))

    def execute(calls, **kwargs):
        value = 'terminal evidence ' * 1000
        return [value], [dict(role='tool', tool_call_id=calls[0]['id'], content=value)], 1

    monkeypatch.setattr(server, '_execute_tool_calls', execute)
    try:
        yield state
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=5)


def settings(backend, **overrides):
    payload = dict(runner='openai_tool_call', api_mode='chat_completions', model='fixture-teacher',
        model_base_url=backend.url, model_api_key='fixture-key', model_trust_env=False,
        distribution='terminal_only', reward_mode='none', max_turns=12, max_tokens=4096,
        max_context_tokens=200000, max_time_seconds=60, request_timeout=10,
        compression=dict(protect_first_n=1, protect_last_n=2))
    payload.update(overrides)
    return server._build_config(payload)


def rollout(backend, **overrides):
    return server._run_openai_tool_rollout(0, dict(task_id='teacher-task', prompt='Implement the requested behavior.',
        cwd='/testbed', patch_export=dict(command='fixture export')), settings(backend, **overrides))


def assert_valid_tool_pairs(messages):
    pending = set()
    for message in messages:
        if message['role'] == 'assistant':
            pending.update(call['id'] for call in message.get('tool_calls', []))
        if message['role'] == 'tool':
            assert message['tool_call_id'] in pending
            pending.remove(message['tool_call_id'])
    assert not pending


def test_real_compressor_summarizes_over_local_chat_http_and_keeps_full_trace(backend):
    result = rollout(backend)
    assert result['success'] and result['completed'], result.get('error')
    stats = result['metadata']['compression']
    assert stats['summary_calls'] >= 1
    assert stats['summary_calls'] == backend.counts['summary']
    assert stats['summary_completion_tokens'] == 64 * backend.counts['summary']
    assert backend.events == ['export', 'cleanup']
    assert result['api_calls'] == backend.counts['agent'] == 9
    assert len([row for row in result['conversations'] if row['from'] == 'gpt']) == 9
    for event in stats['events']:
        if event['status'] == 'compressed':
            assert event['input_tokens_after'] < event['input_tokens_before']
            assert_valid_tool_pairs(event['messages'])
    assert any(event['status'] == 'compressed' for event in stats['events'])
    assert_valid_tool_pairs(result['metadata']['messages'])
    assert any('## Active Task' in str(message.get('content'))
               for message in result['metadata']['messages'])
    assert backend.requests[-1]['messages'][1]['content'] == 'Implement the requested behavior.'
    assert all(request['model'] == 'fixture-teacher' for request in backend.requests)
    assert any('fixed task' in request['messages'][0]['content']
               for request in backend.requests if 'tools' in request)


@pytest.mark.parametrize('compress', [False, True])
def test_explicit_thinking_keeps_native_reasoning_across_tools_and_compression(backend, compress):
    backend.thinking = True
    result = rollout(backend, thinking=True, reasoning_effort='high',
                     max_context_tokens=200000 if compress else None)
    assert result['success'] and result['completed'], result.get('error')
    assert backend.counts['agent'] == 9
    assert bool(backend.counts['summary']) == compress
    histories = [r['messages'] for r in backend.requests if 'tools' in r]
    assert any(any('reasoning for call-' in m.get('reasoning_content', '')
                   for m in rows) for rows in histories)
    if compress:
        # The compressor's synthetic assistant has no model reasoning, but the
        # strict API still requires an explicit empty field in tool histories.
        assert any(any(m.get('role') == 'assistant' and not m.get('tool_calls')
                       and m.get('reasoning_content') == '' for m in rows) for rows in histories)
    assert all('<think>' not in m.get('content', '') for m in result['metadata']['messages']
               if m['role'] == 'assistant')
    assert '<think>' in str(result['conversations'])


def test_explicit_disabled_thinking_is_forwarded_without_native_reasoning(backend):
    backend.thinking = False
    result = rollout(backend, thinking=False, reasoning_effort='high', max_context_tokens=None)
    assert result['success'] and result['completed']
    assert all('reasoning_content' not in row for request in backend.requests
               for row in request['messages'] if row['role'] == 'assistant')


@pytest.mark.parametrize('overrides', [
    dict(thinking='true'), dict(thinking=True, api_mode='responses'),
    dict(thinking=True, runner='xml_tool_call'),
    dict(thinking=True, reasoning_effort='none'), dict(thinking=True, reasoning_disabled=True),
])
def test_invalid_thinking_config_fails_before_any_model_request(backend, overrides):
    with pytest.raises(ValueError):
        settings(backend, **overrides)
    assert not backend.requests


@pytest.mark.parametrize('mode', ['http_error', 'unfinished'])
def test_failed_summary_is_single_attempt_and_keeps_original_history(backend, mode):
    backend.mode = mode
    result = rollout(backend)
    assert not result['success'] and result['partial']
    assert backend.counts['summary'] == 1
    stats = result['metadata']['compression']
    assert stats['events'][-1]['status'] == 'failed'
    messages = result['metadata']['messages']
    assistants = [row for row in messages if row['role'] == 'assistant']
    assert len(assistants) == backend.counts['agent']
    assert all(len(row['content']) > 100000 for row in assistants)
    assert len([row for row in messages if row['role'] == 'tool']) == backend.counts['agent']
    assert backend.events == ['export', 'cleanup']


def test_summary_uses_and_exhausts_same_total_generation_budget(backend):
    backend.mode = 'spend_remaining'
    result = rollout(backend, max_total_tokens=100)
    assert not result['completed'] and result['error'] == 'max_total_tokens_exhausted'
    assert backend.counts['summary'] == 1
    spent = result['metadata']['compression']['summary_completion_tokens']
    assert spent + 8 * backend.counts['agent'] == 100
    assert 'tools' not in backend.requests[-1]
    assert backend.events == ['export', 'cleanup']


def test_compression_state_is_per_episode(backend):
    cfg = settings(backend)
    client = NS(max_retries=2)
    first, second = {}, {}
    a = TrajectoryCompression(cfg, client, None, first, lambda *args: 0)
    b = TrajectoryCompression(cfg, client, None, second, lambda *args: 0)
    a.engine._previous_summary = 'first task evidence'
    assert b.engine._previous_summary is None
    assert first['compression'] is not second['compression']


def test_taskpilot_generator_adapter_uses_real_server_compression(backend, monkeypatch):
    generator_server = pytest.importorskip('taskpilot.adapters.generator_server')

    # Register originals for restoration after the adapter's process-local install.
    for name in ('_build_config', '_openai_client', '_run_patch_export',
                 '_artifact_submission_validator', '_run_rollouts'):
        monkeypatch.setattr(server, name, getattr(server, name))
    monkeypatch.setattr(server, '_TrajectoryRequestHandler', None)
    generator_server.install(server)
    result = rollout(backend)
    assert result['success'] and result['completed'], result.get('error')
    assert result['metadata']['compression']['summary_calls'] == backend.counts['summary'] > 0
    assert backend.requests[-1]['messages'][1]['content'] == 'Implement the requested behavior.'
    assert backend.events == ['export', 'cleanup']


def test_summary_cannot_continue_past_episode_deadline(backend, monkeypatch):
    import trajectory_compression as compression
    clock = [0.0]
    monkeypatch.setattr(compression, 'time', NS(monotonic=lambda: clock[0]))
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        clock[0] = 5.0
        return NS(choices=[NS(message=NS(content='summary'), finish_reason='stop')])

    client = NS(chat=NS(completions=NS(create=create)), max_retries=2)
    compressor = TrajectoryCompression(settings(backend), client, 5, {}, lambda *args: 1)
    with pytest.raises(TimeoutError):
        compressor._summary_call(messages=[dict(role='user', content='summarize')])
    assert len(calls) == 1 and calls[0]['timeout'] == 5


@pytest.mark.parametrize('options', [dict(threshold=0), dict(threshold=True), dict(threshold=float('nan')),
    dict(target_ratio=.01), dict(protect_last_n=0), dict(protect_first_n=True), dict(enabled='yes'), dict(unknown=1)])
def test_invalid_compression_settings_fail_before_execution(options):
    with pytest.raises(ValueError):
        server._build_config(dict(runner='openai_tool_call', max_context_tokens=200000, compression=options))


def test_opt_in_chat_only_and_xml_solver_is_unchanged():
    assert server._build_config(dict(runner='openai_tool_call'))['compression'] is None
    assert server._build_config(dict(runner='xml_tool_call', max_context_tokens=65536))['compression'] is None
    assert server._build_config(dict(runner='openai_tool_call', max_context_tokens=200000,
                                     compression=dict(enabled=False)))['compression'] is None
    with pytest.raises(ValueError, match='Chat Completions'):
        server._build_config(dict(runner='openai_tool_call', api_mode='responses', max_context_tokens=200000))
