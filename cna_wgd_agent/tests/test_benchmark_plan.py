"""Planning fixtures exercise denominators without running candidate code."""
from collections import namedtuple
from pathlib import Path

import pytest

from bioalgo import benchmark_plan as bp
from bioalgo import real_execution as rx
from bioalgo.cli import parser, dispatch
from bioalgo.simulation import generate_world
from bioalgo.util import read_json, sha256, write_json


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    world = generate_world(tmp_path / 'data', 7, 'cna', n_spots=24, n_genes=30)
    obs = Path(world['observation_manifest'])
    meta = read_json(obs)
    meta.update(origin='real', real_data=True)
    write_json(obs, meta)
    task = {'task': 'cna_profile', 'unavailable_kind': 'blocked', 'unavailable_reason': 'No real DNA in fixture'}
    cases = [{'id': name, 'observation': str(obs), 'patient_id': 'Fixture', 'section_id': 'one-section',
              'evaluations': [task]} for name in ('native', 'grid')]
    protocol = write_json(tmp_path / 'protocol.json', {'schema_version': '1.0', 'scope': 'Fixture only',
        'image': 'fixture', 'required_tasks': ['cna_profile'], 'datasets': cases})
    code = tmp_path / 'candidate.py'
    code.write_text('raise AssertionError("Planning must never execute me")\n')
    panel = write_json(tmp_path / 'panel.json', [{'id': 'CSR', 'code_artifact': str(code), 'code_sha256': sha256(code),
        'origin': 'build_time_reference', 'io_contract': 'bioalgo_csr_v1', 'observation_conversion': 'npz_to_csr'}])
    write_json(tmp_path / 'data/st_cnabench/upstream.json', {'fixture': True})
    monkeypatch.setattr(rx.subprocess, 'check_output', lambda *a, **k: 'sha256:' + 'a' * 64)
    monkeypatch.setattr(rx, 'apply_candidate', lambda *a, **k: pytest.fail('No execution during planning'))
    disk = namedtuple('usage', 'total used free')
    monkeypatch.setattr(bp.shutil, 'disk_usage', lambda p: disk(100, 99, 1))
    return protocol, panel, obs


def test_complete_denominators_repeated_views_and_storage(fixture, tmp_path):
    protocol, panel, obs = fixture
    result = bp.plan_benchmark(tmp_path, protocol, panel, tmp_path / 'plan')
    assert result['planned_pairs'] == result['compatible_pairs'] == 2
    assert result['declared_tasks'] == 2 and result['task_declarations'] == {'blocked': 2}
    assert result['declared_section_groups'] == 1
    assert result['repeated_section_views'][0]['cases'] == ['native', 'grid']
    assert result['storage']['known_full_retention_single_prediction_payload_bytes'] == 2 * 24 * 30 * 5
    assert result['storage']['full_retention_payload_exceeds_available']
    assert result['inference_runs'] == result['api_calls'] == 0
    with pytest.raises(FileExistsError):
        bp.plan_benchmark(tmp_path, protocol, panel, tmp_path / 'plan')


def test_incompatible_pair_remains_in_plan(fixture, tmp_path):
    protocol, panel, _ = fixture
    values = read_json(panel)
    del values[0]['observation_conversion']
    write_json(panel, values)
    result = bp.plan_benchmark(tmp_path, protocol, panel, tmp_path / 'plan')
    assert result['planned_pairs'] == 2 and result['compatible_pairs'] == 0
    assert result['storage']['pairs_without_payload_estimate'] == 2
    assert 'npz_to_csr' in (tmp_path / 'plan/applications.tsv').read_text()


def test_changed_counts_rejected_before_plan_artifacts(fixture, tmp_path):
    protocol, panel, obs = fixture
    meta = read_json(obs)
    arrays = obs.parent / meta['arrays_file']
    meta['arrays_sha256'] = sha256(arrays)
    write_json(obs, meta)
    with arrays.open('ab') as handle:
        handle.write(b'changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        bp.plan_benchmark(tmp_path, protocol, panel, tmp_path / 'plan')
    assert not (tmp_path / 'plan').exists()


def test_cli_plans_without_inference(fixture, tmp_path):
    protocol, panel, _ = fixture
    args = parser().parse_args(['benchmark', 'plan', '--protocol', str(protocol),
        '--candidates', str(panel), '--output', str(tmp_path / 'cli-plan')])
    assert dispatch(args, tmp_path)['status'] == 'planned'
