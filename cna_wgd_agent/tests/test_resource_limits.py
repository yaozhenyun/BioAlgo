"""Frozen resource options and provenance; no candidate or model is executed."""
from dataclasses import asdict
import io
import zipfile

import numpy as np
import pytest

from bioalgo import execution as ex
from bioalgo import real_execution as rx
from bioalgo.util import read_json, sha256, write_json


@pytest.mark.parametrize('limits', [
    {'memory_limit': '0g'}, {'memory_limit': '-1g'}, {'memory_limit': '17g'},
    {'memory_limit': '16385m'}, {'memory_limit': '1g --privileged'},
    {'memory_limit': '1g\n'}, {'memory_limit': 1024}, {'memory_limit': True},
    {'cpu_limit': 0}, {'cpu_limit': -1}, {'cpu_limit': 17},
    {'cpu_limit': float('nan')}, {'cpu_limit': float('inf')},
    {'cpu_limit': True}, {'cpu_limit': '1 --privileged'}, {'cpu_limit': '1'},
    {'network': 'host'}, {'pids_limit': 1024}, [], '8g',
])
def test_rejects_unbounded_or_injected_resources(limits):
    with pytest.raises(ValueError):
        ex.validate_execution_limits(limits)


def test_limits_validate_on_environment_load_and_preserve_defaults(tmp_path):
    default = ex.EnvironmentSpec('default', image='fixture')
    assert default.memory_limit == '1g' and default.cpu_limit == 1
    explicit = ex.EnvironmentSpec('large', image='fixture', memory_limit='8192M', cpu_limit=.5)
    assert explicit.memory_limit == '8192m' and explicit.cpu_limit == .5
    assert ex.validate_execution_limits({'memory_limit': '16g', 'cpu_limit': 16}) == {
        'memory_limit': '16g', 'cpu_limit': 16}
    path = write_json(tmp_path / 'environments.json', [asdict(default) | {'memory_limit': '17g'}])
    with pytest.raises(ValueError, match='16g'):
        ex.EnvironmentRegistry(path)


def test_docker_options_and_job_fingerprint_bind_limits(tmp_path, monkeypatch):
    # Inspect planned argv without starting a thread, process or container.
    monkeypatch.setattr(ex.threading.Thread, 'start', lambda self: None)
    monkeypatch.setattr(ex.shutil, 'which', lambda name: '/usr/bin/docker')
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'candidate.py').write_text('raise RuntimeError("Must never execute in this test")')
    registry = ex.EnvironmentRegistry()
    registry.register(ex.EnvironmentSpec('candidate', image='sha256:' + 'a' * 64))
    runner = ex.JobRunner(tmp_path / 'jobs', registry)
    old = runner.submit_job('candidate', workspace, 'candidate.py', job_id='old')
    cmd = old['command']
    assert cmd[cmd.index('--cpus') + 1] == '1'
    assert cmd[cmd.index('--memory') + 1] == '1g'
    assert cmd[cmd.index('--pids-limit') + 1] == '64'
    registry.register(ex.EnvironmentSpec('candidate', image='sha256:' + 'a' * 64, memory_limit='8g', cpu_limit=2))
    with pytest.raises(ValueError, match='different specification'):
        runner.submit_job('candidate', workspace, 'candidate.py', job_id='old')
    new = runner.submit_job('candidate', workspace, 'candidate.py', job_id='new')
    cmd = new['command']
    assert cmd[cmd.index('--cpus') + 1] == '2'
    assert cmd[cmd.index('--memory') + 1] == '8g'
    assert cmd[cmd.index('--network') + 1] == 'none'
    assert '--read-only' in cmd and 'no-new-privileges' in cmd
    assert cmd[cmd.index('--cap-drop') + 1] == 'ALL'
    assert cmd[cmd.index('--pids-limit') + 1] == '64'
    assert old['fingerprint'] != new['fingerprint']
    assert new['spec']['environment']['memory_limit'] == '8g'


@pytest.fixture
def resource_protocol(tmp_path, monkeypatch):
    obs = write_json(tmp_path / 'obs.json', {'id': 'fixture', 'real_data': True})
    write_json(tmp_path / 'data/st_cnabench/upstream.json', {'fixture': True})
    path = write_json(tmp_path / 'protocol.json', {'schema_version': '1.0', 'image': 'fixture',
        'scope': 'Schema fixture, not a biological benchmark', 'required_tasks': ['cna_profile'],
        'execution_limits': {'memory_limit': '8g', 'cpu_limit': 1},
        'datasets': [{'id': 'Case', 'observation': str(obs), 'patient_id': 'fixture', 'section_id': 's',
            'evaluations': [{'task': 'cna_profile', 'unavailable_reason': 'No truth in fixture'}]}]})
    monkeypatch.setattr(rx.subprocess, 'check_output', lambda *a, **k: 'sha256:' + 'a' * 64)
    return path, obs


def test_frozen_protocol_detects_resource_mutation(resource_protocol, tmp_path):
    path, _ = resource_protocol
    frozen = rx.freeze_protocol(tmp_path, path)
    assert frozen['protocol']['execution_limits'] == {'memory_limit': '8g', 'cpu_limit': 1}
    rx.verify_frozen(frozen)
    frozen['protocol']['execution_limits']['cpu_limit'] = 2
    with pytest.raises(ValueError, match='protocol changed'):
        rx.verify_frozen(frozen)


@pytest.mark.parametrize('limits', [{'cpu_limit': 17}, {'privileged': True}, None, '8g'])
def test_protocol_rejects_bad_limits_before_inspecting_image(resource_protocol, tmp_path, monkeypatch, limits):
    path, _ = resource_protocol
    spec = read_json(path)
    spec['execution_limits'] = limits
    write_json(path, spec)
    monkeypatch.setattr(rx.subprocess, 'check_output', lambda *a, **k: pytest.fail('Invalid limits precede image lookup'))
    with pytest.raises(ValueError):
        rx.freeze_protocol(tmp_path, path)


def test_panel_forwards_identical_limits_to_every_candidate(resource_protocol, tmp_path, monkeypatch):
    path, _ = resource_protocol
    frozen = rx.freeze_protocol(tmp_path, path)
    candidates, seen = [], []
    for name in ('Baseline', 'NewCandidate'):
        code = tmp_path / (name + '.py')
        code.write_text('raise RuntimeError("Must never execute in this test")')
        candidates.append({'id': name, 'code_artifact': str(code), 'code_sha256': sha256(code),
            'origin': 'build_time_reference', 'io_contract': 'npz_v1', 'arguments': []})

    def fake_apply(observation, candidate, output, **kwargs):
        seen.append((candidate['id'], kwargs['execution_limits']))
        result = {'status': 'failed', 'reason': 'Fixture only; no container started', 'job': {}}
        write_json(output / 'application.json', result)
        return result

    monkeypatch.setattr(rx, 'apply_candidate', fake_apply)
    result = rx.run_real_panel(tmp_path, frozen, candidates, tmp_path / 'panel')
    assert seen == [('Baseline', {'memory_limit': '8g', 'cpu_limit': 1}),
                    ('NewCandidate', {'memory_limit': '8g', 'cpu_limit': 1})]
    assert result['completed_pairs'] == 0 and result['planned_pairs'] == 2


def test_application_and_measurement_record_enforced_limits(tmp_path, monkeypatch):
    from bioalgo import live
    observation = write_json(tmp_path / 'observation.json', {'storage_format': 'npz'})
    code = tmp_path / 'candidate.py'
    code.write_text('raise RuntimeError("Must never execute in this test")')
    candidate = {'id': 'Candidate', 'code_artifact': str(code), 'code_sha256': sha256(code),
        'origin': 'build_time_reference', 'io_contract': 'npz_v1', 'arguments': []}
    perf = tmp_path / 'fixture.perf'
    perf.write_text('Fixture capture, parsing is tested separately')

    def export(observation, workspace, *, io_contract):
        assert io_contract == 'npz_v1'
        workspace.mkdir()
        path = workspace / 'input.npz'
        np.savez_compressed(path, counts=np.zeros((2, 3), dtype=int))
        return path

    class NoExecutionRunner:
        def __init__(self, root, registry):
            spec = registry.resolve('real-candidate')
            assert spec.memory_limit == '8g' and spec.cpu_limit == .5

        def submit_job(self, *args, **kwargs):
            return {'id': 'candidate', 'status': 'running'}

        def wait_until_terminal(self, *args, **kwargs):
            return {'id': 'candidate', 'status': 'failed', 'fingerprint': 'fixture',
                'resource_measurement': {'status': 'captured', 'path': str(perf), 'sha256': sha256(perf)}}

    monkeypatch.setattr(live, 'export_candidate_inputs', export)
    monkeypatch.setattr(rx, 'JobRunner', NoExecutionRunner)
    output = tmp_path / 'application'
    result = rx.apply_candidate(observation, candidate, output, image='fixture',
        execution_limits={'memory_limit': '8g', 'cpu_limit': .5})
    assert result['status'] == 'failed'
    assert result['hardware']['memory_limit'] == '8g'
    assert result['hardware']['cpu_limit'] == .5
    assert read_json(output / 'application.json') == result
    measurement = read_json(rx.measurement_manifest(result, output / 'application.json', 'fixture', tmp_path / 'measurement'))
    assert measurement['execution_limits'] == {'memory_limit': '8g', 'cpu_limit': .5}
    assert measurement['hardware'] == result['hardware']
    assert measurement['status'] == 'failed'


@pytest.mark.parametrize('shape,expected', [
    ((48, 120), 128 * 1024**2),
    ((3712, 19755), 3712 * 19755 * 9 + 16 * 1024**2),
    ((100_000, 20_000), 1024**3),
])
def test_archive_bound_uses_header_without_allocating_counts(tmp_path, shape, expected):
    path = tmp_path / 'input.npz'
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {'shape': shape, 'fortran_order': False, 'descr': '<i8'})
    # Deliberately no array body: this test must only inspect a small NPY header.
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('counts.npy', header.getvalue())
    assert rx.dense_prediction_archive_limit(path) == expected


@pytest.mark.parametrize('shape,expected',[
    ((4000,20_000),80_000_000*9+16*1024**2),
    ((6600,20_000),132_000_000*9+16*1024**2),
    ((16_000,20_000),320_000_000*9+16*1024**2),
    ((100_000,20_000),4*1024**3),
])
def test_multimodal_full_matrix_output_budget_uses_header_only(tmp_path,shape,expected):
    path=tmp_path/'input.npz'; header=io.BytesIO()
    np.lib.format.write_array_header_1_0(header,{'shape':shape,'fortran_order':False,'descr':'<i8'})
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('counts.npy',header.getvalue())
    assert rx.dense_prediction_archive_limit(path,io_contract='npz_multimodal_v2')==expected
    if shape[0]*shape[1]<=80_000_000:
        assert rx.dense_prediction_archive_limit(path)==expected


@pytest.mark.parametrize('contract,budget,valid',[
    ('npz_multimodal_v2',3*1024**3,True),
    ('npz_multimodal_v2',4*1024**3+1,False),
    ('npz_v1',1024**3+1,False),
])
def test_assembler_honors_scoped_output_budget_without_large_allocation(tmp_path,contract,budget,valid):
    from pathlib import Path
    from bioalgo import live
    from bioalgo.simulation import generate_world
    world=generate_world(tmp_path/'world',9,'cna',n_spots=24,n_genes=30)
    raw=tmp_path/'predictions.npz'
    np.savez_compressed(raw,relative_cna=np.zeros((24,30)),callable_mask=np.ones((24,30),bool))
    if valid:
        result=live.assemble_prediction(world['observation_manifest'],raw,tmp_path/'result','fixture',
            io_contract=contract,max_archive_bytes=budget)
        assert Path(result).is_file()
    else:
        with pytest.raises(ValueError,match='archive budget'):
            live.assemble_prediction(world['observation_manifest'],raw,tmp_path/'result','fixture',
                io_contract=contract,max_archive_bytes=budget)
