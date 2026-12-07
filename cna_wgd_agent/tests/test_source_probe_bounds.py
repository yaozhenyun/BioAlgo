"""Probe limits hold under concurrent tool calls and execution failures."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import pytest

from bioalgo import source_probe as probes
from bioalgo.execution import EnvironmentRegistry, EnvironmentSpec, JobRunner, UnresolvedJobError


SOURCE = 'def transform(x):\n    return x + 1\n'
PROBE = 'def probe(module):\n    return {"offset": module.transform(2) - 2}\n'
IMAGE = 'sha256:' + 'a' * 64


def bound_tool(tmp_path):
    directory = tmp_path / 'workers/session'
    directory.mkdir(parents=True)
    (directory / 'parent.py').write_text(SOURCE)
    tool = probes.make_source_probe(directory, {'parent.py': SOURCE}, IMAGE)
    args = dict(source_name='parent.py', source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(),
                probe_code=PROBE, expected_fields=['offset'])
    return tool, args


def test_concurrent_calls_reserve_exactly_two_distinct_probes(tmp_path, monkeypatch):
    calls = []

    def run(source, code, fields, output, *, image):
        output.mkdir(parents=True, exist_ok=False)
        calls.append(output.name)
        result = {'status': 'completed', 'scalars': {'offset': 1}}
        (output / 'evidence.json').write_text(json.dumps(result))
        return result

    monkeypatch.setattr(probes, 'run_source_probe', run)
    tool, args = bound_tool(tmp_path)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: json.loads(tool.invoke(args)), range(3)))
    assert sorted(calls) == ['probe-001', 'probe-002']
    assert sorted(r['probe_number'] for r in results if r['accepted']) == [1, 2]
    assert [r['category'] for r in results if not r['accepted']] == ['probe_budget_exhausted']


def test_unresolved_job_prevents_subsequent_launch(tmp_path, monkeypatch):
    calls = []

    def run(*args, **kwargs):
        calls.append(True)
        raise UnresolvedJobError({'id': 'fixture'}, 'unresolved fixture')

    monkeypatch.setattr(probes, 'run_source_probe', run)
    tool, args = bound_tool(tmp_path)
    with pytest.raises(UnresolvedJobError):
        tool.invoke(args)
    assert json.loads(tool.invoke(args))['category'] == 'prior_probe_unresolved'
    assert len(calls) == 1


@pytest.fixture
def runner_setup(tmp_path, monkeypatch):
    registry = EnvironmentRegistry(tmp_path / 'environments.json')
    registry.register(EnvironmentSpec('docker', image=IMAGE))
    registry.register(EnvironmentSpec('local', kind='local', interpreter=sys.executable))
    workspace = tmp_path / 'source'
    workspace.mkdir()
    (workspace / 'main.py').write_text('raise AssertionError("never execute on host")\n')
    runner = JobRunner(tmp_path / 'jobs', registry, allow_local_execution=True)
    monkeypatch.setattr('bioalgo.execution.shutil.which', lambda _: '/fixture/docker')
    monkeypatch.setattr(runner, '_run', lambda job: None)
    return runner, workspace


def test_single_file_bind_is_precreated_and_fingerprinted(runner_setup):
    runner, workspace = runner_setup
    job = runner.submit_job('docker', workspace, 'main.py', args=['{output_file}'],
                           expected_artifacts=['result.json'], single_output_file='result.json')
    command = job['command']
    mounts = [command[i + 1] for i, token in enumerate(command) if token == '--mount']
    assert mounts == [f'type=bind,source={workspace},target=/work,readonly',
                      f'type=bind,source={job["output_dir"]}/result.json,target=/probe-output.json']
    assert command[-1] == '/probe-output.json'
    assert Path(job['output_dir'], 'result.json').is_file()
    assert job['spec']['single_output_file'] == 'result.json'
    default = runner.submit_job('docker', workspace, 'main.py', args=['{output_file}'],
                               expected_artifacts=['result.json'])
    assert default['fingerprint'] != job['fingerprint']
    assert f'type=bind,source={default["output_dir"]},target=/output' in default['command']
    assert 'single_output_file' not in default['spec']
    assert not Path(default['output_dir'], 'result.json').exists()


@pytest.mark.parametrize('environment,name,artifacts,measured', [
    ('local', 'result.json', ['result.json'], False),
    ('docker', '../result.json', ['../result.json'], False),
    ('docker', '/result.json', ['/result.json'], False),
    ('docker', 'result.json', ['result.json', 'extra.json'], False),
    ('docker', 'result.json', [], False),
    ('docker', 'result.json', ['result.json'], True),
])
def test_invalid_single_file_modes_fail_before_job_creation(runner_setup, environment, name, artifacts, measured):
    runner, workspace = runner_setup
    with pytest.raises(ValueError, match='Single-file'):
        runner.submit_job(environment, workspace, 'main.py', expected_artifacts=artifacts,
                          single_output_file=name, measure_resources=measured)
    assert list(runner.root.glob('*/job.json')) == []
