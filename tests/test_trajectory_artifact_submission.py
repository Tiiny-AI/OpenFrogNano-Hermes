"""Request-scoped submission through the real native loop and SDK adapters.

No service, Docker, subprocess or network is used. The fake local environment
captures real temporary files through the existing host patch-export function.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import socket
import subprocess
from types import SimpleNamespace

import httpx
from openai import OpenAI
import pytest

import trajectory_server as server


SPEC = dict(version=2, role='initial', input_digest='a'*64, context={'task': 'opaque'})
TOOLS = [dict(type='function', function=dict(name='terminal', description='Edit files',
    parameters=dict(type='object', properties=dict(command=dict(type='string')))))]


def call(name='submit_artifacts', arguments='{}', call_id='submit'):
    return dict(id=call_id, type='function', function=dict(name=name, arguments=arguments))


def chat(calls=None, content='', finish='tool_calls', refusal=None):
    return dict(id='chat_1', object='chat.completion', created=0, model='fixture',
        choices=[dict(index=0, finish_reason=finish, message=dict(role='assistant',
            content=content, tool_calls=calls or [], refusal=refusal))],
        usage=dict(prompt_tokens=10, completion_tokens=4, total_tokens=14))


def responses(calls=None, *, status='completed', refusal=None, item_status='completed'):
    output = [dict(type='function_call', id='fc_'+c['id'], call_id=c['id'],
        name=c['function']['name'], arguments=c['function']['arguments'], status=item_status)
        for c in (calls or [])]
    if refusal:
        output.append(dict(type='message', id='refusal', role='assistant', status='completed',
                           content=[dict(type='refusal', refusal=refusal)]))
    return dict(id='resp_1', object='response', created_at=0, model='fixture', status=status,
        error=None, incomplete_details=None, output=output, parallel_tool_calls=True,
        tool_choice='auto', tools=[], usage=dict(input_tokens=10, output_tokens=4, total_tokens=14))


def validate(export, spec):
    envelope = json.loads(export['output'])
    if envelope.get('background'):
        return dict(accepted=False, recoverable=True,
                    error=dict(code='background_process', message='Wait for active processes.'))
    if not envelope.get('files'):
        return dict(accepted=False, recoverable=True,
                    error=dict(code='missing_files', message='Write statement.md before submitting.'))
    if envelope.get('schema') != 2:
        return dict(accepted=False, recoverable=True,
                    error=dict(code='invalid_schema', message='Correct the artifact schema.'))
    return dict(accepted=True, artifact_digests={name: hashlib.sha256(text.encode()).hexdigest()
                                               for name, text in envelope['files'].items()})


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    # run_tests.sh deliberately discards caller environment guards. Keep these
    # guards in the test itself so a missed fake cannot contact live services.
    def forbidden(*args, **kwargs):
        raise AssertionError('Live network/process access is forbidden')
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(socket.socket, 'connect_ex', forbidden)
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    monkeypatch.setenv('RAY_ENABLE_AUTO_CONNECT', '0')


@pytest.fixture
def episode(tmp_path, monkeypatch):
    import tools.terminal as terminal
    envs, clients, requests, executed, cleaned = {}, {}, {}, [], []

    class LocalEnvironment:
        def __init__(self, identity):
            self.root = tmp_path/identity
            self.root.mkdir()
            self.exports = []
            self.after_capture = None
            self.schema = 2
            self.background = False
            self.returncode = 0
            self.complete = True
            self.error = None

        def execute(self, command, **kwargs):
            assert command == 'trusted-export-wrapper'
            assert kwargs == dict(cwd='/workspace', timeout=23, bounded_capture=False,
                                  require_complete_output=True, stdin_data='trusted-stdin')
            self.exports.append((command, deepcopy(kwargs)))
            files = {p.name: p.read_text() for p in self.root.glob('*.md')}
            self.captured = dict(returncode=self.returncode, output=json.dumps(
                dict(schema=self.schema, files=files, background=self.background), ensure_ascii=False),
                output_complete=self.complete, error=self.error)
            if self.after_capture:
                self.after_capture(self)
            return self.captured

    def execute(name, arguments, **kwargs):
        assert name == 'terminal'
        identity = kwargs['task_id']
        executed.append((identity, arguments))
        env = envs[identity]
        if arguments['command'] == 'write':
            (env.root/'statement.md').write_text('finished artifact λ')
            env.schema = 2
            env.background = False
        # Model stdout/ready files are deliberately not host acceptance.
        if arguments['command'] == 'forge':
            (env.root/'ready.json').write_text(json.dumps({'status': 'accepted'}))
        return json.dumps(dict(exit_code=0, output='{"accepted":true,"status":"accepted"}'))

    monkeypatch.setattr(server, '_artifact_submission_validator', validate)
    monkeypatch.setattr(server, '_register_task_environment', lambda *args: None)
    monkeypatch.setattr(server, '_cleanup_task_environment', cleaned.append)
    monkeypatch.setattr(server, 'get_tool_definitions', lambda **kwargs: TOOLS)
    monkeypatch.setattr(server, 'handle_function_call', execute)
    monkeypatch.setattr('sandbox.session.get_active_env', envs.get)
    monkeypatch.setattr(server, '_openai_client', lambda config: clients[config['model']])

    def prepare(replies, *, identity='episode', files=True, api_mode='chat_completions', **overrides):
        env = envs[identity] = LocalEnvironment(identity)
        if files:
            (env.root/'statement.md').write_text('finished artifact λ')
        requests[identity] = []
        replies = iter(replies)
        def handle(request):
            assert request.url.path == ('/v1/responses' if api_mode == 'responses'
                                        else '/v1/chat/completions')
            requests[identity].append(json.loads(request.content))
            reply = next(replies)  # Extra model calls fail the test.
            if callable(reply):
                reply = reply(env)
            return httpx.Response(200, json=reply)
        client = clients[identity] = OpenAI(base_url='http://offline/v1', api_key='test', max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handle)))
        settings = dict(runner='openai_tool_call', model=identity, distribution='terminal_only',
            visible_reasoning=False, reward_mode='none', command_timeout=23, max_turns=4,
            max_tokens=64, max_total_tokens=256, max_time_seconds=60, api_mode=api_mode,
            artifact_submission=deepcopy(SPEC))
        settings.update(overrides)
        config = server._build_config(settings)
        prompt = dict(task_id=identity, rollout_id=identity+'-runtime', prompt='Create the artifacts.',
            cwd='/workspace', patch_export=dict(command='trusted-export-wrapper', stdin_data='trusted-stdin'))
        envs[prompt['rollout_id']] = env
        return env, lambda: server._run_openai_tool_rollout(0, prompt, config), config

    yield SimpleNamespace(prepare=prepare, requests=requests, executed=executed,
                          cleaned=cleaned, envs=envs)
    for client in clients.values():
        client.close()


def test_missing_then_corrected_submission_is_one_episode_with_stable_prefix(episode):
    shared_tools = deepcopy(TOOLS)
    env, run, _ = episode.prepare([chat([call()]), chat([call('terminal', '{"command":"write"}', 'edit')]),
                                 chat([call(call_id='corrected')])], files=False)
    result = run()
    assert result['success'] and result['completed'] and result['api_calls'] == 3
    assert len(env.exports) == 2 and episode.cleaned == ['episode-runtime']
    assert result['metadata']['artifact_submission']['status'] == 'accepted'
    first, second, third = episode.requests['episode']
    assert first['tools'] == second['tools'] == third['tools']
    assert first['messages'] == second['messages'][:2] == third['messages'][:2]
    feedback = json.loads(second['messages'][-1]['content'])
    assert feedback == dict(accepted=False, recoverable=True,
        error=dict(code='missing_files', message='Write statement.md before submitting.'))
    assert second['messages'][-1]['tool_call_id'] == 'submit'
    assert [m['role'] for m in third['messages']] == ['system', 'user', 'assistant', 'tool', 'assistant', 'tool']
    assert len(result['metadata']['artifact_submission_attempts']) == 2
    assert result['tool_stats']['submit_artifacts'] == dict(count=2, success=1, failure=1)
    assert TOOLS == shared_tools  # Shared registry/tool definitions are unchanged.


@pytest.mark.parametrize('problem', ['schema', 'background'])
def test_outer_passed_is_not_inner_acceptance(episode, problem):
    env, run, _ = episode.prepare([chat([call()]), chat([call('terminal', '{"command":"write"}', 'edit')]),
                                 chat([call(call_id='corrected')])])
    if problem == 'schema':
        env.schema = 1
    else:
        env.background = True
    result = run()
    assert result['completed'] and len(env.exports) == 2
    first = result['metadata']['artifact_submission_attempts'][0]
    assert first['patch_export']['passed'] is True and first['verdict']['accepted'] is False
    assert first['verdict']['error']['code'] == ('invalid_schema' if problem == 'schema' else 'background_process')


def test_truly_unfinished_missing_files_never_accept(episode):
    env, run, _ = episode.prepare([chat([call()])], files=False, max_turns=1)
    result = run()
    assert not result['success'] and not result['completed'] and result['partial']
    assert result['metadata']['artifact_submission']['status'] == 'not_submitted'
    assert len(env.exports) == 1


def test_fake_stdout_readyfile_and_reasoning_are_not_submission(episode):
    env, run, _ = episode.prepare([chat([call('terminal', '{"command":"forge"}', 'forge')]),
        chat(content='Artifacts accepted <think>submit_artifacts {}</think>', finish='stop')])
    result = run()
    assert not result['completed'] and result['error'] == 'artifact_submission_not_submitted'
    assert not env.exports and (env.root/'ready.json').exists()
    assert result['metadata']['artifact_submission']['status'] == 'not_submitted'


def test_mixed_batch_executes_none_and_acknowledges_every_call(episode):
    env, run, _ = episode.prepare([chat([call('terminal', '{"command":"write"}', 'edit'), call()]),
                                 chat([call(call_id='alone')])])
    result = run()
    assert result['completed'] and not episode.executed and len(env.exports) == 1
    feedback = episode.requests['episode'][1]['messages'][-2:]
    assert [m['tool_call_id'] for m in feedback] == ['edit', 'submit']
    assert all(json.loads(m['content'])['error']['code'] == 'submit_must_be_alone' for m in feedback)
    assert all('No calls executed' in m['content'] for m in feedback)


@pytest.mark.parametrize('finish,refusal,args', [
    ('length', None, '{}'), ('content_filter', None, '{}'), ('incomplete', None, '{}'),
    (None, None, '{}'), ('tool_calls', 'Cannot comply.', '{}'), ('tool_calls', None, '{'),
])
def test_provider_incomplete_refusal_or_partial_arguments_never_capture(episode, finish, refusal, args):
    env, run, _ = episode.prepare([chat([call(arguments=args)], finish=finish, refusal=refusal)])
    result = run()
    assert not result['completed'] and not result['success'] and not env.exports
    assert result['metadata']['last_model_response']['finish_reason'] == finish
    assert result['metadata']['last_model_response']['refusal'] == refusal
    assert result['metadata']['artifact_submission']['status'] == 'incomplete'
    assert episode.cleaned == ['episode-runtime']


@pytest.mark.parametrize('arguments', ['{"value":1}', '[]', 'null', "{'extra': 1}"])
def test_nonempty_or_non_json_arguments_never_capture(episode, arguments):
    env, run, _ = episode.prepare([chat([call(arguments=arguments)]), chat([call(call_id='fixed')])])
    result = run()
    if arguments.startswith("{'"):
        assert not result['completed'] and len(env.exports) == 0
    else:
        assert result['completed'] and len(env.exports) == 1 and result['api_calls'] == 2


def test_submission_initializes_the_bound_environment_through_existing_exporter(episode, monkeypatch):
    import tools.terminal as terminal
    env, run, _ = episode.prepare([chat([call()])])
    active, initializations = {}, []
    monkeypatch.setattr('sandbox.session.get_active_env', active.get)
    def initialize(command, *, timeout, task_id):
        initializations.append((command, timeout, task_id))
        active[task_id] = env
        return json.dumps(dict(exit_code=0, output='initialized'))
    monkeypatch.setattr(terminal, 'terminal_tool', initialize)
    result = run()
    assert result['completed'] and len(env.exports) == 1
    assert initializations == [('true', 23, 'episode-runtime')]


def test_accepted_capture_is_immutable_and_exporter_runs_once(episode, monkeypatch):
    env, run, config = episode.prepare([chat([call()])])
    original = server._run_patch_export
    exports = []
    def wrapped(*args, **kwargs):
        exports.append((deepcopy(args), kwargs))
        return original(*args, **kwargs)
    monkeypatch.setattr(server, '_run_patch_export', wrapped)
    original_validator = server._artifact_submission_validator
    def hostile_validator(export, spec):
        verdict = original_validator(export, spec)
        export['output'] = 'mutated callback input'
        spec['role'] = 'mutated'
        return verdict
    monkeypatch.setattr(server, '_artifact_submission_validator', hostile_validator)
    def cleanup(identity):
        env.captured['output'] = 'mutated environment output'
        (env.root/'statement.md').write_text('late changes')
        episode.cleaned.append(identity)
    monkeypatch.setattr(server, '_cleanup_task_environment', cleanup)
    result = run()
    metadata = result['metadata']
    receipt = metadata['artifact_submission']
    assert result['completed'] and result['api_calls'] == 1 and len(exports) == len(env.exports) == 1
    assert receipt == dict(version=2, status='accepted', episode_id='episode', role=SPEC['role'],
        input_digest=SPEC['input_digest'], artifact_digests={'statement.md': hashlib.sha256(
            'finished artifact λ'.encode()).hexdigest()}, export_sha256=hashlib.sha256(
                metadata['patch_export']['output'].encode()).hexdigest())
    assert json.loads(metadata['patch_export']['output'])['files']['statement.md'] == 'finished artifact λ'
    assert config['artifact_submission'] == SPEC
    assert metadata['patch_export'] == metadata['artifact_submission_attempts'][0]['patch_export']
    assert 'mutated' not in json.dumps(metadata)
    assert metadata['last_model_response']['finish_reason'] == 'tool_calls'


@pytest.mark.parametrize('when', ['before', 'after_capture', 'after_validation'])
def test_deadline_checks_do_not_accept_or_repeat(episode, monkeypatch, when):
    env, run, _ = episode.prepare([chat([call()])])
    clock = [0.0]
    monkeypatch.setattr(server.time, 'monotonic', lambda: clock[0])
    if when == 'before':
        # The actual model reply consumes the original episode budget.
        env, run, _ = episode.prepare([lambda _: clock.__setitem__(0, 61.0) or chat([call()])], identity='late')
    elif when == 'after_capture':
        env.after_capture = lambda _: clock.__setitem__(0, 61.0)
    else:
        def late_validator(export, spec):
            clock[0] = 61.0
            return validate(export, spec)
        monkeypatch.setattr(server, '_artifact_submission_validator', late_validator)
    result = run()
    assert not result['completed'] and not result['success']
    assert result['metadata']['end_reason'] == 'max_time'
    assert result['metadata']['artifact_submission']['status'] != 'accepted'
    assert len(env.exports) == (0 if when == 'before' else 1)


@pytest.mark.parametrize('failure', ['returncode', 'complete', 'error', 'validator', 'integrity'])
def test_infra_integrity_and_callback_failure_are_terminal(episode, monkeypatch, failure):
    env, run, _ = episode.prepare([chat([call()])])
    if failure == 'returncode':
        env.returncode = 1
    elif failure == 'complete':
        env.complete = False
    elif failure == 'error':
        env.error = 'private exporter failure secret'
    elif failure == 'validator':
        def fail(*args):
            raise RuntimeError('private validator secret')
        monkeypatch.setattr(server, '_artifact_submission_validator', fail)
    else:
        monkeypatch.setattr(server, '_artifact_submission_validator', lambda *args: dict(
            accepted=False, recoverable=False, error=dict(code='sha_mismatch', message='Digest mismatch.')))
    result = run()
    assert not result['completed'] and not result['success'] and result['api_calls'] == 1
    assert len(env.exports) == 1 and episode.cleaned == ['episode-runtime']
    assert result['metadata']['artifact_submission']['status'] == 'incomplete'
    assert 'secret' not in result['error']


def test_normal_stop_with_files_but_no_submit_is_incomplete(episode):
    env, run, _ = episode.prepare([chat(content='Done.', finish='stop')])
    result = run()
    assert not result['success'] and not result['completed'] and not env.exports
    assert result['error'] == 'artifact_submission_not_submitted'


@pytest.mark.parametrize('bad', [None, {}, dict(SPEC, version=1), dict(SPEC, version=True),
    dict(SPEC, context={'validator': lambda: None}), dict(SPEC, input_digest='bad'), dict(SPEC, callback='caller')])
def test_invalid_opt_in_rejected_before_startup(monkeypatch, bad):
    monkeypatch.setattr(server, '_artifact_submission_validator', validate)
    with pytest.raises(ValueError, match='artifact_submission'):
        server._build_config(dict(runner='openai_tool_call', artifact_submission=bad))


def test_no_validator_or_non_native_flag_rejected_before_startup(monkeypatch):
    monkeypatch.setattr(server, '_artifact_submission_validator', None)
    with pytest.raises(ValueError, match='validator'):
        server._build_config(dict(runner='openai_tool_call', artifact_submission=SPEC))
    monkeypatch.setattr(server, '_artifact_submission_validator', validate)
    with pytest.raises(ValueError, match='native'):
        server._build_config(dict(artifact_submission=SPEC))
    assert 2 in server.ARTIFACT_SUBMISSION_PROTOCOLS


@pytest.mark.parametrize('bad_verdict', [None, {}, dict(accepted=True, artifact_digests={}),
    dict(accepted=True, artifact_digests={'x':'bad'}), dict(accepted=False, recoverable=True)])
def test_invalid_callback_contract_fails_closed(episode, monkeypatch, bad_verdict):
    env, run, _ = episode.prepare([chat([call()])])
    monkeypatch.setattr(server, '_artifact_submission_validator', lambda *args: bad_verdict)
    result = run()
    assert not result['success'] and not result['completed'] and len(env.exports) == 1
    assert result['metadata']['artifact_submission']['status'] == 'incomplete'


def test_responses_complete_submission_uses_same_loop_and_receipt(episode):
    env, run, _ = episode.prepare([responses([call()])], api_mode='responses')
    result = run()
    assert result['completed'] and result['metadata']['artifact_submission']['status'] == 'accepted'
    assert result['metadata']['last_model_response']['finish_reason'] == 'tool_calls'
    assert len(env.exports) == 1
    tool = next(t for t in episode.requests['episode'][0]['tools'] if t['name'] == 'submit_artifacts')
    assert tool['parameters'] == dict(type='object', properties={}, required=[], additionalProperties=False)
    assert tool['strict'] is True


def test_responses_invalid_then_corrected_keeps_original_items_and_budgets(episode):
    env, run, _ = episode.prepare([responses([call()]),
        responses([call('terminal', '{"command":"write"}', 'edit')]),
        responses([call(call_id='fixed')])], files=False, api_mode='responses', max_turns=3)
    result = run()
    assert result['completed'] and result['api_calls'] == 3 and len(env.exports) == 2
    first, second, third = episode.requests['episode']
    assert first['tools'] == second['tools'] == third['tools']
    assert first['instructions'] == second['instructions'] == third['instructions']
    assert second['input'][:1] == first['input']
    assert second['input'][-1]['type'] == 'function_call_output'
    assert second['input'][-1]['call_id'] == 'submit'
    assert json.loads(second['input'][-1]['output'])['error']['code'] == 'missing_files'
    assert third['input'][:len(second['input'])] == second['input']
    assert result['metadata']['policy_usage']['api_calls'] == 3


def test_chat_schema_is_strict_empty_and_stop_with_real_call_is_allowed(episode):
    env, run, _ = episode.prepare([chat([call()], finish='stop')])
    result = run()
    assert result['completed'] and len(env.exports) == 1
    tool = next(t['function'] for t in episode.requests['episode'][0]['tools']
                if t['function']['name'] == 'submit_artifacts')
    assert tool['strict'] is True
    assert tool['parameters'] == dict(type='object', properties={}, required=[], additionalProperties=False)


@pytest.mark.parametrize('bad', [responses([call()], status='incomplete'),
    responses([call()], item_status='incomplete'), responses([call()], refusal='Cannot comply.')])
def test_responses_refusal_and_incomplete_cannot_submit(episode, bad):
    env, run, _ = episode.prepare([bad], api_mode='responses')
    result = run()
    assert not result['completed'] and not env.exports
    if bad['output'][-1]['type'] == 'message':
        assert result['metadata']['last_model_response']['refusal'] == 'Cannot comply.'


def test_concurrent_requests_have_no_cross_receipts(episode):
    first, run_a, _ = episode.prepare([chat([call()])], identity='first')
    second, run_b, _ = episode.prepare([chat([call()])], identity='second',
        artifact_submission=dict(SPEC, role='refinement', input_digest='b'*64))
    (second.root/'statement.md').write_text('second independent artifact')
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = list(pool.map(lambda run: run(), [run_a, run_b]))
    receipt_a, receipt_b = [r['metadata']['artifact_submission'] for r in (a,b)]
    assert a['completed'] and b['completed']
    assert receipt_a['episode_id'] == 'first' and receipt_b['episode_id'] == 'second'
    assert receipt_a['input_digest'] == 'a'*64 and receipt_b['input_digest'] == 'b'*64
    assert receipt_a['artifact_digests'] != receipt_b['artifact_digests']
    assert len(first.exports) == len(second.exports) == 1


@pytest.mark.parametrize('path', ['/health', '/v1/health'])
@pytest.mark.parametrize('validator,protocols,advertised', [
    (None, (2,), False), (object(), (2,), False),
    (validate, (), False), (validate, (2,), True),
])
def test_health_advertises_submission_only_after_adapter_registration(
        monkeypatch, path, validator, protocols, advertised):
    monkeypatch.setattr(server, '_artifact_submission_validator', validator)
    monkeypatch.setattr(server, 'ARTIFACT_SUBMISSION_PROTOCOLS', protocols)
    # Exercise real HTTP request parsing, dispatch and serialization in memory.
    # No listener/client socket is opened, including for the legacy case.
    class Connection:
        def __init__(self):
            self.output = BytesIO()
        def makefile(self, mode, *args):
            assert mode == 'rb'
            return BytesIO(f'GET {path} HTTP/1.0\r\nHost: offline\r\n\r\n'.encode())
        def sendall(self, data):
            self.output.write(data)
    connection = Connection()
    server._TrajectoryRequestHandler(connection, ('offline', 0), SimpleNamespace())
    headers, body = connection.output.getvalue().split(b'\r\n\r\n', 1)
    assert headers.startswith(b'HTTP/1.0 200 ')
    expected = dict(ok=True, service='hermes-trajectory-server')
    if advertised:
        expected['artifact_submission_protocols'] = [2]
    assert json.loads(body) == expected


def test_legacy_keeps_tools_and_finally_export_without_validator(episode, monkeypatch):
    env, run, config = episode.prepare([chat(content='Done.', finish='stop')])
    config.pop('artifact_submission')
    monkeypatch.setattr(server, '_artifact_submission_validator', None)
    result = run()
    assert result['completed'] and result['success'] and len(env.exports) == 1
    assert 'artifact_submission' not in result['metadata']
    assert episode.requests['episode'][0]['tools'] == TOOLS
    assert result['metadata']['patch_export']['passed']
