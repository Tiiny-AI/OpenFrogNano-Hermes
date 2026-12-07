"""Exercise registration and missing-image fallback with the real catalog resolver."""
import asyncio
import json

import pytest

import trajectory_server as server
pytest.importorskip('swe_sandbox')
from swe_sandbox import offline_train as offline
from swe_sandbox.consumer import attach_prepared
from swe_sandbox.spec import PreparationError
from swe_sandbox.training_preparation import recipe


@pytest.fixture
def environment(tmp_path, monkeypatch):
    from sandbox import session as terminal
    t = dict(task_id='fixture', docker_image='fixture/source@sha256:'+'a'*64,
             base_commit='b'*40, cwd='/testbed', docker_init_command='pip install -e .',
             patch_export=dict(command='original-export'))
    document = offline.make_catalog([(recipe(t),t['docker_init_command'])])
    path=tmp_path/'catalog.json';path.write_text(json.dumps(document))
    monkeypatch.setenv('SWE_SANDBOX_TRAIN_CATALOG',str(path))
    monkeypatch.delenv('SWE_SANDBOX_WORKFLOW',raising=False)
    entry=document['catalog']['environments'][0]
    state=dict(missing=False,label=False,daemon=False,calls=[],catalog_path=path)
    class Docker:
        def inspect(self,name):
            assert name==entry['tag']
            if state['missing']:raise PreparationError('No such image: '+name)
            if state['daemon']:raise PreparationError('Docker daemon unavailable')
            return dict(Id='sha256:'+'c'*64,Config=dict(Labels={
                'frognano.prepared-key':'bad' if state['label'] else entry['key']}))
    monkeypatch.setattr(offline,'Docker',Docker)
    monkeypatch.setattr(offline,'docker_for_target',lambda _:Docker())
    monkeypatch.setattr(terminal,'register_task_env_overrides',lambda tid,overrides:state['calls'].append(overrides))
    return t,state,asyncio.run(attach_prepared(t))


def test_hit_uses_lightweight_start_and_fixed_id(environment):
    original,state,attached=environment
    audit=server._register_task_environment(attached,'fixture')
    actual=state['calls'][0]
    assert actual['docker_image']=='sha256:'+'c'*64
    assert 'pip install' not in actual['docker_init_command']
    assert actual['mount_hermes_resources'] is False
    assert audit['mode']=='offline_train'
    assert attached['patch_export']!=original['patch_export']


@pytest.mark.parametrize('absence', ['image', 'catalog'])
def test_image_disappearing_after_dispatch_restores_init_and_export(environment, absence):
    original,state,attached=environment
    if absence == 'image':
        state['missing']=True
    else:
        state['catalog_path'].unlink()
    audit=server._register_task_environment(attached,'fixture')
    actual=state['calls'][0]
    assert actual['docker_image']==original['docker_image']
    assert actual['docker_init_command']==original['docker_init_command']
    assert attached['patch_export']==original['patch_export']
    assert 'prepared_environment' not in attached
    assert audit['mode']=='original'


@pytest.mark.parametrize('failure',['label','daemon'])
def test_backend_does_not_hide_identity_or_daemon_failure(environment,failure):
    _,state,attached=environment
    state[failure]=True
    with pytest.raises(PreparationError):
        server._register_task_environment(attached,'fixture')
    assert not state['calls']
