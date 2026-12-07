"""Docker command/ownership tests; no process, container, or model is executed."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bioalgo import execution as ex


@pytest.fixture
def planned_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(ex.threading.Thread, 'start', lambda self: None)
    monkeypatch.setattr(ex.shutil, 'which', lambda name: '/fixture/docker')
    registry = ex.EnvironmentRegistry()
    registry.register(ex.EnvironmentSpec('candidate', image='sha256:' + 'a' * 64))

    def create(workspace_name='workspace', root_name='jobs', job_id='candidate'):
        workspace = tmp_path / workspace_name
        workspace.mkdir(exist_ok=True)
        (workspace / 'candidate.py').write_text('raise RuntimeError("Must not execute")\n')
        runner = ex.JobRunner(tmp_path / root_name, registry)
        job = runner.submit_job('candidate', workspace, 'candidate.py', job_id=job_id)
        return runner, job

    return create


@pytest.mark.parametrize('workspace_b', ['workspace', 'workspace-b'])
def test_container_names_are_unique_across_job_roots(planned_jobs, workspace_b):
    first, a = planned_jobs()
    second, b = planned_jobs(workspace_b, 'jobs-b')
    assert a['id'] == b['id'] == 'candidate'
    assert a['container']['name'] != b['container']['name']
    if workspace_b == 'workspace':
        assert a['fingerprint'] == b['fingerprint']
    for runner, job in ((first, a), (second, b)):
        container = job['container']
        assert container['name'] != 'bioalgo-candidate'
        assert container['name'] == job['command'][job['command'].index('--name') + 1]
        assert 'bioalgo.job-identity=' + container['identity_sha256'] in job['command']
        assert container['job_record_path'] == str(runner._path(job['id']))
        assert json.loads(runner._path(job['id']).read_text())['container'] == container
        assert job['fingerprint'] == hashlib.sha256(json.dumps(job['spec'], sort_keys=True).encode()).hexdigest()


def test_repeated_submission_preserves_name_and_record(planned_jobs):
    runner, job = planned_jobs()
    original_bytes = runner._path(job['id']).read_bytes()
    repeated = runner.submit_job('candidate', job['cwd'], 'candidate.py', job_id=job['id'])
    assert repeated['container'] == job['container']
    assert repeated['created_at'] == job['created_at']
    assert runner._path(job['id']).read_bytes() == original_bytes


def test_cancel_and_terminate_target_only_own_record(planned_jobs, monkeypatch):
    first, a = planned_jobs()
    second, b = planned_jobs('workspace-b', 'jobs-b')
    commands = []
    def cleanup(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(ex.subprocess, 'run', cleanup)
    # A finished fake process avoids all OS signal operations.
    process = SimpleNamespace(poll=lambda: 0)
    assert first.cancel_job('candidate')['cancellation_requested'] is True
    assert (first._path('candidate').parent / 'cancel.requested').is_file()
    assert not (second._path('candidate').parent / 'cancel.requested').exists()
    first._terminate('candidate', process, a)
    assert commands == [['/fixture/docker', 'rm', '-f', a['container']['name']]]
    assert second.cancel_job('candidate')['cancellation_requested'] is True
    second._terminate('candidate', process, b)
    assert commands[-1] == ['/fixture/docker', 'rm', '-f', b['container']['name']]
    assert all('bioalgo-candidate' not in command for command in commands)


def test_restarted_runner_can_request_its_persisted_container(planned_jobs):
    runner, job = planned_jobs()
    restarted = ex.JobRunner(runner.root, runner.registry)
    assert restarted._owned_container_name(restarted.get_job_status(job['id'])) == job['container']['name']
    assert restarted.cancel_job(job['id'])['cancellation_requested'] is True


@pytest.mark.parametrize('mutation', ['legacy', 'wrong_name', 'wrong_hash', 'wrong_record_path'])
def test_legacy_and_invalid_container_ownership_are_read_only(planned_jobs, monkeypatch, mutation):
    runner, job = planned_jobs()
    job = copy.deepcopy(job)
    if mutation == 'legacy':
        job.pop('container')
        job['command'][job['command'].index('--name') + 1] = 'bioalgo-candidate'
    else:
        key = {'wrong_name': 'name', 'wrong_hash': 'identity_sha256',
               'wrong_record_path': 'job_record_path'}[mutation]
        job['container'][key] = 'not-this-job'
    runner._save(job)
    original_bytes = runner._path('candidate').read_bytes()
    monkeypatch.setattr(ex.subprocess, 'run', lambda *args, **kwargs: pytest.fail('Unowned Docker cleanup'))
    assert runner.get_job_status('candidate')['fingerprint'] == job['fingerprint']
    cancellation = runner.cancel_job('candidate')
    assert cancellation['cancellation_requested'] is False
    assert cancellation['cancellation_confirmed'] is False
    assert not (runner._path('candidate').parent / 'cancel.requested').exists()
    assert 'candidate' not in runner._cancelled
    with pytest.raises(ex.UnresolvedJobError, match='ownership is unverified'):
        runner._terminate('candidate', SimpleNamespace(poll=lambda: 0), job)
    assert runner._path('candidate').read_bytes() == original_bytes


def test_copied_record_cannot_cancel_original_container(planned_jobs, tmp_path, monkeypatch):
    original, job = planned_jobs()
    copied = ex.JobRunner(tmp_path / 'copied-jobs', original.registry)
    copied._save(job)
    monkeypatch.setattr(ex.subprocess, 'run', lambda *args, **kwargs: pytest.fail('Copied record cleanup'))
    assert copied.get_job_status('candidate')['container']['name'] == job['container']['name']
    assert copied.cancel_job('candidate')['cancellation_requested'] is False
    assert not (copied._path('candidate').parent / 'cancel.requested').exists()
    assert not (original._path('candidate').parent / 'cancel.requested').exists()


def test_container_identity_preserves_resource_and_mount_restrictions(planned_jobs):
    _, job = planned_jobs()
    command = job['command']
    assert command[command.index('--cpus') + 1] == '1'
    assert command[command.index('--memory') + 1] == '1g'
    assert command[command.index('--pids-limit') + 1] == '64'
    assert command[command.index('--network') + 1] == 'none'
    assert command[command.index('--cap-drop') + 1] == 'ALL'
    assert command[command.index('--security-opt') + 1] == 'no-new-privileges'
    assert command[command.index('--pull=never') + 1] == '--rm'
    assert '--read-only' in command
    assert f"type=bind,source={job['cwd']},target=/work,readonly" in command
    assert f"type=bind,source={job['output_dir']},target=/output" in command


def test_unverified_cleanup_stays_unresolved(planned_jobs, monkeypatch):
    runner, job = planned_jobs()
    job.pop('container')
    runner._save(job)
    runner._cancelled.add(job['id'])
    process = SimpleNamespace(pid=99999999, poll=lambda: None)
    monkeypatch.setattr(ex.subprocess, 'Popen', lambda *args, **kwargs: process)
    monkeypatch.setattr(ex.subprocess, 'run', lambda *args, **kwargs: pytest.fail('Unowned Docker cleanup'))
    monkeypatch.setattr(ex.os, 'killpg', lambda *args: None)
    runner._run(job)
    saved = json.loads(runner._path(job['id']).read_text())
    assert saved['status'] == 'unknown_after_restart'
    assert saved['cancellation_confirmed'] is False
    assert 'ownership is unverified' in saved['recovery']
