"""Docker cleanup needs affirmative confirmation; all process/CLI calls are fake."""
from pathlib import Path
import subprocess

import pytest

from bioalgo import execution
from bioalgo.execution import EnvironmentRegistry, JobRunner, UnresolvedJobError


class FakeProcess:
    pid = 987654321

    def __init__(self):
        self.returncode = None
        self.kill_calls = 0
        self.wait_calls = 0

    def poll(self):
        return self.returncode

    def kill(self):
        self.kill_calls += 1
        self.returncode = -9

    def wait(self, timeout):
        self.wait_calls += 1
        assert self.returncode is not None
        return self.returncode


@pytest.fixture
def cleanup(tmp_path, monkeypatch):
    runner = JobRunner(tmp_path/'jobs', EnvironmentRegistry(tmp_path/'environments.json'))
    folder = runner.root/'probe'
    folder.mkdir()
    output = folder/'output'
    output.mkdir()
    job = {'id': 'probe', 'fingerprint': 'fixture-fingerprint', 'status': 'running',
           'spec': {'environment': {'kind': 'docker'}, 'timeout': 30, 'expected_artifacts': []},
           'command': ['/fixture/docker', 'run', 'fixture-image'], 'cwd': str(tmp_path),
           'output_dir': str(output), 'log_path': str(folder/'process.log'),
           'created_at': 0, 'exit_code': None, 'artifacts': []}
    job['container'] = runner._container_identity(job['id'], job['fingerprint'])
    process = FakeProcess()
    signals, commands = [], []
    state = {'behavior': 'success'}

    def killpg(pid, signal):
        assert pid == process.pid  # No real process or unrelated identity is signalled.
        signals.append((pid, signal))
        process.returncode = -9

    def run(command, **kwargs):
        commands.append(list(command))
        assert command[0] == '/fixture/docker'
        assert command[-1] == job['container']['name']
        assert 0 < kwargs['timeout'] <= 20
        behavior = state['behavior']
        if command[1:3] == ['rm', '-f']:
            if behavior == 'timeout':
                raise subprocess.TimeoutExpired(command, kwargs['timeout'])
            if behavior == 'os_error':
                raise OSError('fixture daemon transport unavailable')
            code = 0 if behavior == 'success' else 1
            return subprocess.CompletedProcess(command, code, stdout=b'', stderr=b'fixture rm response')
        if command[1] == 'inspect':
            # An optional future recovery check must distinguish absence from
            # daemon errors. Current conservative contract accepts neither
            # from an unsuccessful rm: it leaves the lifecycle unresolved.
            if behavior == 'nonzero_absent':
                return subprocess.CompletedProcess(command, 1, stdout=b'', stderr=b'Error: No such object')
            if behavior == 'nonzero_daemon':
                return subprocess.CompletedProcess(command, 1, stdout=b'', stderr=b'Cannot connect to Docker daemon')
            if behavior == 'nonzero_running':
                return subprocess.CompletedProcess(command, 0, stdout=b'[{"State":{"Running":true}}]', stderr=b'')
        raise AssertionError('Unexpected command: ' + repr(command))

    monkeypatch.setattr(execution.shutil, 'which', lambda name: None if state['behavior'] == 'missing_cli' else '/fixture/docker')
    monkeypatch.setattr(execution.subprocess, 'run', run)
    monkeypatch.setattr(execution.subprocess, 'Popen', lambda *args, **kwargs: process)
    monkeypatch.setattr(execution.os, 'killpg', killpg)
    return runner, job, process, commands, signals, state


FAILURES = ['nonzero_absent', 'nonzero_daemon', 'nonzero_running', 'missing_cli', 'timeout', 'os_error']


def test_successful_rm_confirms_only_owned_container_then_cleans_client(cleanup):
    runner, job, process, commands, signals, _ = cleanup
    runner._terminate(job['id'], process, job)
    assert commands == [['/fixture/docker', 'rm', '-f', job['container']['name']]]
    assert signals and process.poll() is not None


@pytest.mark.parametrize('behavior', FAILURES)
def test_unconfirmed_rm_raises_unresolved_not_cleanup_success(cleanup, behavior):
    runner, job, process, commands, _, state = cleanup
    state['behavior'] = behavior
    with pytest.raises(UnresolvedJobError) as error:
        runner._terminate(job['id'], process, job)
    assert error.value.job is job
    if behavior == 'missing_cli':
        assert commands == []
    else:
        assert commands[0] == ['/fixture/docker', 'rm', '-f', job['container']['name']]
    assert job['status'] not in {'timed_out', 'cancelled', 'completed'}


@pytest.mark.parametrize('trigger', ['timeout', 'cancel'])
@pytest.mark.parametrize('behavior', FAILURES)
def test_runner_preserves_unconfirmed_cleanup_as_unknown_not_terminal(cleanup, monkeypatch, trigger, behavior):
    runner, job, process, commands, _, state = cleanup
    state['behavior'] = behavior
    times = iter([0.0, 31.0])
    monkeypatch.setattr(execution.time, 'monotonic', lambda: next(times, 31.0))
    if trigger == 'cancel':
        runner._cancelled.add(job['id'])
    runner._run(job)
    saved = runner.get_job_status(job['id'])
    assert saved['status'] == 'unknown_after_restart'
    assert saved['cancellation_confirmed'] is False
    assert saved['error_type'] == 'UnresolvedJobError'
    assert saved['status'] not in execution.TERMINAL_JOB_STATES
    assert process.wait_calls == 0  # Killing a local client is not daemon-state proof.
    with pytest.raises(UnresolvedJobError):
        runner.wait_until_terminal(job['id'], observation_seconds=.01)
    rm_calls = [command for command in commands if command[1:3] == ['rm', '-f']]
    assert len(rm_calls) == (0 if behavior == 'missing_cli' else 1)


@pytest.mark.parametrize('trigger,expected', [('timeout', 'timed_out'), ('cancel', 'cancelled')])
def test_runner_terminal_cleanup_requires_successful_rm(cleanup, monkeypatch, trigger, expected):
    runner, job, process, commands, _, _ = cleanup
    times = iter([0.0, 31.0])
    monkeypatch.setattr(execution.time, 'monotonic', lambda: next(times, 31.0))
    if trigger == 'cancel':
        runner._cancelled.add(job['id'])
    runner._run(job)
    saved = runner.get_job_status(job['id'])
    assert saved['status'] == expected
    assert process.wait_calls == 1
    assert commands == [['/fixture/docker', 'rm', '-f', job['container']['name']]]
    assert runner.wait_until_terminal(job['id'], observation_seconds=.01)['status'] == expected
