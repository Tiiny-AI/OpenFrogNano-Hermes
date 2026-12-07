"""Host policy validation and task-specific propagation; no live Docker in unit tests."""
import hashlib
import json

import pytest

from sandbox import rollout_egress as egress


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    monkeypatch.setattr(egress, 'STATE_ROOT', tmp_path)
    directory = tmp_path / 'fixture'
    directory.mkdir()
    (directory / 'squid.conf').write_text('fixture')
    digest = hashlib.sha256(b'fixture').hexdigest()
    policy = dict(version=1, name='fixture', sha256=digest, network_id='network',
                  proxy_id='proxy', image_id='image', proxy_ip='172.30.240.1')
    (directory / 'policy.json').write_text(json.dumps(policy))
    network = dict(Name='sandbox', Internal=True, EnableIPv6=False, Driver='bridge',
                   Options={'com.docker.network.bridge.gateway_mode_ipv4': 'isolated'},
                   Labels={egress.LABEL: digest})
    proxy = dict(State=dict(Running=True), Config=dict(Labels={egress.LABEL: digest}), Image='image',
                 HostConfig=dict(Sysctls={'net.ipv4.ip_forward': '0'}),
                 NetworkSettings=dict(Networks={'sandbox': dict(IPAddress='172.30.240.1'), 'outbound': {}}))
    monkeypatch.setattr(egress, 'docker_json', lambda *args: network if args[0]=='network' else proxy)
    return directory, network, proxy


def test_original_and_rl_registration_are_separate(deployment, monkeypatch):
    import sandbox.network_feedback as feedback
    import trajectory_server
    from sandbox import session as terminal_tool
    monkeypatch.setattr(feedback, '_readers', {})
    monkeypatch.setattr(feedback._ProxyLog, 'ensure_started', lambda self: None)
    monkeypatch.setenv('TERMINAL_DOCKER_ENV', json.dumps({
        'PIP_INDEX_URL': 'https://mirror.example/simple',
        'PIP_EXTRA_INDEX_URL': '',
        'HTTPS_PROXY': 'http://other-proxy.example:3128',
        'NO_PROXY': '*',
    }))
    captured = {}
    monkeypatch.setattr(terminal_tool, 'register_task_env_overrides',
                        lambda task, overrides: captured.update(overrides))
    task = dict(docker_image='original', cwd='/testbed', docker_init_command='install')
    trajectory_server._register_task_environment(task, 'taskpilot')
    assert 'docker_extra_args' not in captured and 'docker_env' not in captured
    assert 'rollout_network_feedback' not in captured
    trajectory_server._register_task_environment(dict(task, rollout_network_policy='fixture'), 'rl')
    assert captured['docker_image'] == 'original' and captured['docker_init_command'] == 'install'
    assert captured['docker_env']['PIP_INDEX_URL'] == 'https://mirror.example/simple'
    assert captured['docker_env']['PIP_EXTRA_INDEX_URL'] == ''
    assert captured['docker_env']['HTTPS_PROXY'] == 'http://172.30.240.1:3128'
    assert captured['docker_env']['NO_PROXY'] == 'localhost,127.0.0.1,::1'
    assert captured['docker_extra_args'][:4] == ['--network', 'network', '--dns', '127.0.0.1']
    assert captured['docker_persist_across_processes'] is False
    assert captured['env_type'] == 'docker'
    first = captured['rollout_network_feedback']
    trajectory_server._register_task_environment(dict(task, rollout_network_policy='fixture'), 'rl-2')
    assert captured['rollout_network_feedback'] is not first
    assert captured['rollout_network_feedback'].reader is first.reader
    with pytest.raises(ValueError, match='requires a Docker image'):
        trajectory_server._register_task_environment(dict(rollout_network_policy='fixture'), 'no-image')


@pytest.mark.parametrize('failure', ['changed_config', 'external_network', 'ipv6', 'host_gateway',
                                    'proxy_stopped', 'proxy_replaced', 'forwarding'])
def test_invalid_deployment_fails_closed(deployment, failure):
    directory, network, proxy = deployment
    if failure == 'changed_config':
        (directory/'squid.conf').write_text('changed')
    elif failure == 'external_network': network['Internal'] = False
    elif failure == 'ipv6': network['EnableIPv6'] = True
    elif failure == 'host_gateway': network['Options'].clear()
    elif failure == 'proxy_stopped': proxy['State']['Running'] = False
    elif failure == 'proxy_replaced': proxy['Image'] = 'another'
    elif failure == 'forwarding': proxy['HostConfig']['Sysctls']['net.ipv4.ip_forward'] = '1'
    with pytest.raises(ValueError):
        egress.policy_overrides('fixture')


def test_missing_policy_is_not_an_unrestricted_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(egress, 'STATE_ROOT', tmp_path)
    with pytest.raises(FileNotFoundError):
        egress.policy_overrides('missing')
    with pytest.raises(ValueError):
        egress.policy_directory('../elsewhere')
