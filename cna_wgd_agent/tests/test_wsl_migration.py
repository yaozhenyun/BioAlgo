"""Platform migration contracts; scientific behavior is covered by existing tests."""
import json
import os
from pathlib import Path
import sys
import time

import pytest
from bioalgo.paths import resolve_artifact, artifact_ref
from bioalgo.execution import EnvironmentRegistry, JobRunner, active_host_environment


def test_legacy_paths_are_resolved_without_rewriting_records(tmp_path):
    record = {'path': r'D:\BioAlgo\cna_wgd_agent\data\P6\manifest.json',
              'url': 'https://example.org/a', 'text': r'ordinary\text'}
    before = json.dumps(record)
    assert resolve_artifact(record['path'], root=tmp_path) == tmp_path / 'data/P6/manifest.json'
    assert resolve_artifact(r'data\P6\manifest.json', root=tmp_path) == tmp_path / 'data/P6/manifest.json'
    assert artifact_ref(tmp_path / 'data/P6', root=tmp_path) == 'data/P6'
    assert json.dumps(record) == before


@pytest.mark.parametrize('path', [r'C:\other\artifact.json', r'D:\BioAlgo\cna_wgd_agent_other\x',
                                 r'D:\BioAlgo\cna_wgd_agent\..\outside', r'..\outside',
                                 'https://example.org/a'])
def test_unknown_or_escaping_paths_are_errors(tmp_path, path):
    with pytest.raises(ValueError):
        resolve_artifact(path, root=tmp_path)


@pytest.fixture
def conda_runner(tmp_path):
    if sys.platform != 'linux' or not (Path(sys.prefix) / 'conda-meta').is_dir():
        pytest.skip('Linux Conda integration requires the supported runtime')
    registry = EnvironmentRegistry()
    registry.register(active_host_environment('approved-conda'))
    return JobRunner(tmp_path / 'jobs', registry, allow_local_execution=True)


def test_conda_job_arguments_environment_and_identity(conda_runner, tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-secret')
    workspace = tmp_path / 'workspace with spaces'
    workspace.mkdir()
    (workspace / 'main.py').write_text(
        "import os,sys,json,pathlib\nassert 'LLM_API_KEY' not in os.environ\n"
        "assert sys.argv[2] == 'literal spaces ; $HOME'\n"
        "pathlib.Path(sys.argv[1]).write_text(json.dumps({'python':sys.executable,'prefix':sys.prefix}))\n")
    kwargs = dict(environment_id='approved-conda', workspace=workspace, script='main.py',
                  args=['{output}/actual.json', 'literal spaces ; $HOME'],
                  expected_artifacts=['actual.json'], job_id='stable-conda', timeout=30)
    submitted = conda_runner.submit_job(**kwargs)
    result = conda_runner.wait(submitted['id'])
    assert result['status'] == 'completed', conda_runner.read_job_log(submitted['id'])
    actual = json.loads(resolve_artifact(result['artifacts'][0]['path']).read_text())
    assert actual['prefix'] == sys.prefix and '.venv' not in actual['python']
    environment=conda_runner.registry.resolve('approved-conda')
    if environment.conda_executable:
        assert result['command'][1:5] == ['run', '--no-capture-output', '-p', sys.prefix]
    else:
        assert (Path(sys.prefix)/'.bioalgo-project').is_file()
        assert result['command'][0] == sys.executable
    assert conda_runner.submit_job(**kwargs)['created_at'] == result['created_at']


@pytest.mark.parametrize('operation', ['cancel', 'timeout'])
def test_conda_process_group_terminates_descendants(conda_runner, tmp_path, operation):
    workspace = tmp_path / 'candidate'
    workspace.mkdir()
    marker = tmp_path / 'descendant-survived'
    child = f"import time,pathlib; time.sleep(7); pathlib.Path({str(marker)!r}).write_text('leaked')"
    (workspace / 'main.py').write_text('import subprocess,sys,time\nsubprocess.Popen([sys.executable,"-c",' + repr(child) + '])\nprint("started",flush=True)\ntime.sleep(30)\n')
    job = conda_runner.submit_job('approved-conda', workspace, 'main.py', timeout=5 if operation == 'timeout' else 20)
    deadline = time.monotonic() + 4
    while 'started' not in conda_runner.read_job_log(job['id']) and time.monotonic() < deadline:
        time.sleep(.05)
    assert 'started' in conda_runner.read_job_log(job['id'])
    if operation == 'cancel':
        conda_runner.cancel_job(job['id'])
    assert conda_runner.wait(job['id'])['status'] == ('cancelled' if operation == 'cancel' else 'timed_out')
    time.sleep(7.2)
    assert not marker.exists()


def test_packed_runtime_requires_marker_and_same_prefix(tmp_path, monkeypatch):
    import bioalgo.execution as execution
    prefix=tmp_path/'packed';(prefix/'conda-meta').mkdir(parents=True)
    interpreter=prefix/'bin/python';interpreter.parent.mkdir();interpreter.write_text('fixture')
    monkeypatch.setattr(execution.sys,'prefix',str(prefix));monkeypatch.setattr(execution.sys,'executable',str(interpreter))
    monkeypatch.delenv('CONDA_EXE',raising=False)
    # An arbitrary incomplete Conda directory is not silently accepted.
    with pytest.raises(ValueError):EnvironmentRegistry().register(active_host_environment('unmarked'))
    (prefix/'.bioalgo-project').write_text(str(tmp_path/'project'))
    environment=active_host_environment('marked')
    assert environment.conda_executable is None and environment.interpreter==str(interpreter)
    EnvironmentRegistry().register(environment)
