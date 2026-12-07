"""Isolated controller tests; run via runtime/python.sh on the BioAlgo server.

These tests never launch BioAlgo or a model request. They use a temporary engine
fixture, temporary ownership roots and fake engine observations. Do not execute
them on the desktop: server-only development/testing is the user's policy.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import uuid

import pytest

if not sys.platform.startswith('linux') or os.getuid() == 0:
    pytest.skip('Run only under the ordinary BioAlgo user on the server.', allow_module_level=True)


def request(action, **fields):
    return {'action': action, 'request_id': str(uuid.uuid4()), **fields}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / 'src/remote_control.py'
    spec = importlib.util.spec_from_file_location('studio_controller_under_test', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / 'fixture'
    state = root / 'runtime/studio'
    runs = root / 'external_runs/cna_wgd_agent'
    project = root / 'cna_wgd_agent'
    for directory in (state, runs, project / 'src'):
        directory.mkdir(parents=True)
    for name, value in (('ROOT', root), ('STATE', state), ('RUNS', runs), ('PROJECT', project)):
        monkeypatch.setattr(module, name, value)
    engine_source = b'# isolated engine fixture, never a scientific launch\n'
    (state / 'engine.py').write_bytes(engine_source)
    (root / 'runtime/python.sh').write_text('# isolated fixture\n')
    (project / 'src/example.py').write_text('# canonical fingerprint fixture\n')
    profile = {'schema_version': 1, 'reviewed': True, 'server_tests_passed': True,
               'stop_semantics': 'checkpoint', 'bounded_invocation': True, 'auto_restart': False,
               'capabilities': dict.fromkeys(module.MUTATIONS, True),
               'engine_sha256': hashlib.sha256(engine_source).hexdigest(),
               'source_bindings': {'runtime/python.sh': hashlib.sha256((root / 'runtime/python.sh').read_bytes()).hexdigest()},
               'canonical_python_inventory': {'cna_wgd_agent/src/example.py': hashlib.sha256((project / 'src/example.py').read_bytes()).hexdigest()}}
    module.write_json(state / 'engine-profile.json', profile)
    calls = []
    settings = {'external': [], 'pending': [], 'fail': None, 'identities': []}

    def engine(payload):
        action = payload['action']
        calls.append(action)
        if settings['fail'] == action:
            raise module.ControlError('outcome_unknown', 'fixture interrupted')
        if action == 'preflight':
            options = (payload.get('request') or {}).get('options', {})
            return {'schema_version': 1, 'ready': True, 'external_active': settings['external'],
                    'model_config': {'api_profile': options.get('api_profile', 'openai-relay'),
                                     'model': options.get('model', 'fixture-default'),
                                     'base_url': 'http://127.0.0.1:18765/v1'}}
        if action == 'status':
            return {'schema_version': 1, 'external_active': settings['external'], 'invocations': []}
        row = payload['invocation']
        if action == 'start':
            for name in row['run_ids']:
                directory = runs / name
                directory.mkdir()
                module.write_json(directory / 'studio-owner.json', {
                    'invocation_id': row['invocation_id'], 'ownership_token': row['ownership_token']})
                (directory / 'private-test-result.txt').write_text('delete only with this invocation')
        lifecycle = 'stopped' if action in ('stop', 'reset_prepare') else 'running'
        return {'schema_version': 1, 'status': 'succeeded', 'invocation_id': row['invocation_id'],
                'state': lifecycle, 'resumable': lifecycle == 'stopped',
                'pending_external_calls': settings['pending'], 'process_identities': settings['identities'],
                'quiescent': True, 'containers': []}

    controller = module.Controller(engine_runner=engine)
    return module, controller, root, state, runs, calls, settings, profile


def start(rig, **options):
    result = rig[1].handle(request('start', options=options))
    assert result['status'] == 'succeeded'
    return result['invocation']


def test_model_selection_persisted_and_exposed_without_key(rig):
    row=start(rig,api_profile='openai-relay',model='model-B')
    assert row['model_config']['model']=='model-B'
    stored=rig[1].manifest(row['invocation_id'])
    assert stored['options']['api_profile']=='openai-relay'
    assert stored['options']['model']=='model-B'
    assert set(row['model_config'])=={'api_profile','model','base_url'}


def test_invalid_model_selection_rejected_before_engine(rig):
    for options in [{'api_profile':'openai'}, {'model':'x'},
                    {'api_profile':'../secret','model':'x'}, {'api_profile':'openai','model':'x\ny'}]:
        with pytest.raises(rig[0].ControlError):
            rig[1].handle(request('start',options=options))
    assert rig[5]==[]


@pytest.mark.parametrize('bad', [
    {'action': 'run-shell'}, {'action': 'status', 'path': '/etc/passwd'},
    {'action': 'start', 'request_id': '../bad'},
    {'action': 'start', 'request_id': str(uuid.uuid4()), 'options': {'max_rounds': True}},
    {'action': 'start', 'request_id': str(uuid.uuid4()), 'options': {'max_rounds': 21}},
    {'action': 'start', 'request_id': str(uuid.uuid4()), 'options': {'route': 'arbitrary'}},
    {'action': 'start', 'request_id': str(uuid.uuid4()), 'options': {'label': 'bad\nlabel'}},
    {'action': 'start', 'request_id': str(uuid.uuid4()), 'options': {'command': 'bash'}},
])
def test_rejects_untrusted_requests(rig, bad):
    with pytest.raises(rig[0].ControlError):
        rig[1].handle(bad)
    assert rig[5] == []


def test_missing_profile_is_disabled_without_creating_run_state(rig):
    (rig[3] / 'engine-profile.json').unlink()
    result = rig[1].handle(request('start'))
    assert result['status'] == 'rejected'
    assert not result['capabilities']['start']
    assert not (rig[3] / 'invocations').exists()
    assert rig[5] == []


def test_defaults_are_bounded_and_one_request_launches_exactly_once(rig):
    call = request('start')
    first = rig[1].handle(call)
    second = rig[1].handle(call)
    assert first == second
    assert first['invocation']['max_rounds'] == 5
    assert first['invocation']['route'] == 'dual'
    assert len(first['invocation']['run_ids']) == 2
    assert rig[5].count('start') == 1
    row = rig[1].manifest(first['invocation']['invocation_id'])
    assert row['auto_restart'] is False
    assert all(name.startswith(row['run_prefix']) for name in row['run_ids'])


def test_request_id_cannot_be_rebound(rig):
    call = request('start', options={'max_rounds': 1})
    rig[1].handle(call)
    with pytest.raises(rig[0].ControlError, match='different input'):
        rig[1].handle({**call, 'options': {'max_rounds': 2}})
    assert rig[5].count('start') == 1


def test_source_edit_and_new_unbound_source_disable_control(rig):
    source = rig[2] / 'cna_wgd_agent/src/new_unreviewed.py'
    source.write_text('# added since engine validation\n')
    assert rig[1].capabilities()['start'] is False
    assert rig[1].handle(request('start'))['status'] == 'rejected'
    assert rig[5] == []


def test_engine_change_disables_control(rig):
    (rig[3] / 'engine.py').write_text('# changed\n')
    assert rig[1].capabilities()['reason'] == 'engine_changed'


def test_external_campaign_prevents_start(rig):
    rig[6]['external'] = [{'run_id': 'existing-C21'}]
    with pytest.raises(rig[0].ControlError, match='active campaign'):
        rig[1].handle(request('start'))
    assert 'start' not in rig[5]
    assert list(rig[4].iterdir()) == []


def test_stopped_invocation_can_resume_with_same_id(rig):
    row = start(rig, route='parent', max_rounds=2)
    stopped = rig[1].handle(request('stop', invocation_id=row['invocation_id']))
    assert stopped['invocation']['state'] == 'stopped'
    resumed = rig[1].handle(request('resume', invocation_id=row['invocation_id']))
    assert resumed['invocation']['state'] == 'running'
    assert resumed['invocation']['run_ids'] == row['run_ids']
    assert rig[5].count('start') == 1


def test_unknown_remote_call_is_never_described_as_cancelled_or_resumed(rig):
    row = start(rig)
    rig[6]['pending'] = [{'request_id': 'provider-opaque', 'status': 'unknown'}]
    stopped = rig[1].handle(request('stop', invocation_id=row['invocation_id']))
    assert stopped['invocation']['pending_external_calls'][0]['status'] == 'unknown'
    with pytest.raises(rig[0].ControlError, match='External call'):
        rig[1].handle(request('resume', invocation_id=row['invocation_id']))
    assert 'resume' not in rig[5]


def test_running_reset_rejected_without_deletion(rig):
    row = start(rig)
    with pytest.raises(rig[0].ControlError, match='Stop the invocation'):
        rig[1].handle(request('reset', invocation_id=row['invocation_id']))
    assert all((rig[4] / name).exists() for name in row['run_ids'])


def test_reset_removes_owned_results_but_preserves_shared_history_and_opaque_replay_barriers(rig):
    shared = rig[4] / 'cluster-dual-bin25-20261023-c21-parent'
    shared.mkdir()
    (shared / 'keep.txt').write_text('shared scientific history')
    initial = request('start', options={'label': 'private-label'})
    row = rig[1].handle(initial)['invocation']
    rig[1].handle(request('stop', invocation_id=row['invocation_id']))
    reset = request('reset', invocation_id=row['invocation_id'])
    assert rig[1].handle(reset)['reset_complete'] is True
    assert all(not (rig[4] / name).exists() for name in row['run_ids'])
    assert not (rig[3] / 'invocations' / row['invocation_id']).exists()
    assert (shared / 'keep.txt').read_text() == 'shared scientific history'
    assert list((rig[3] / 'requests').iterdir()) == []
    for barrier in (rig[3] / 'tombstones').iterdir():
        assert set(json.loads(barrier.read_text())) == {'action', 'forgotten'}
        assert row['invocation_id'] not in barrier.read_text()
        assert 'private-label' not in barrier.read_text()
    assert rig[1].handle({'action': 'command_status', 'request_id': reset['request_id']})['reset_complete'] is True
    assert rig[1].handle(initial)['error']['code'] == 'forgotten_after_reset'
    assert rig[5].count('start') == 1


def test_reset_refuses_symlink_without_deleting_any_output(rig):
    row = start(rig)
    rig[1].handle(request('stop', invocation_id=row['invocation_id']))
    shared = rig[2] / 'shared-data'
    shared.mkdir()
    (shared / 'keep.txt').write_text('keep')
    (rig[4] / row['run_ids'][0] / 'link').symlink_to(shared, target_is_directory=True)
    result = rig[1].handle(request('reset', invocation_id=row['invocation_id']))
    assert result['status'] == 'unknown'
    assert result['error']['code'] == 'unsafe_path'
    assert (shared / 'keep.txt').exists()
    assert all((rig[4] / name).exists() for name in row['run_ids'])
    assert list((rig[3] / 'tombstones').iterdir()) == []


def test_reset_refuses_live_immutable_process(rig):
    row = start(rig)
    rig[6]['identities'] = [rig[0].process_identity(os.getpid())]
    rig[1].handle(request('stop', invocation_id=row['invocation_id']))
    result = rig[1].handle(request('reset', invocation_id=row['invocation_id']))
    assert result['status'] == 'unknown'
    assert result['error']['code'] == 'still_running'
    assert all((rig[4] / name).exists() for name in row['run_ids'])


def test_unknown_action_is_not_automatically_replayed(rig):
    rig[6]['fail'] = 'start'
    call = request('start')
    result = rig[1].handle(call)
    assert result['status'] == 'unknown'
    assert rig[1].handle(call) == result
    assert rig[5].count('start') == 1
    rig[6]['fail'] = None
    reconciled = rig[1].handle({'action': 'command_status', 'request_id': call['request_id']})
    assert reconciled['command_status'] == 'succeeded'
    assert rig[5].count('start') == 1


def test_partial_reset_cannot_publish_a_completion_receipt(rig, monkeypatch):
    row = start(rig)
    rig[1].handle(request('stop', invocation_id=row['invocation_id']))
    original = rig[0].shutil.rmtree
    removed = []

    def partial(path):
        if removed:
            raise OSError('fixture disk interruption')
        original(path)
        removed.append(path)

    partial.avoids_symlink_attacks = True
    monkeypatch.setattr(rig[0].shutil, 'rmtree', partial)
    call = request('reset', invocation_id=row['invocation_id'])
    result = rig[1].handle(call)
    assert result['status'] == 'unknown'
    assert list((rig[3] / 'tombstones').iterdir()) == []
    outcome = rig[1].handle({'action': 'command_status', 'request_id': call['request_id']})
    assert outcome['command_status'] == 'unknown'
    assert outcome.get('reset_complete') is not True
