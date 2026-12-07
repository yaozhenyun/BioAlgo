"""Engineering fixtures: no mock is a live model or biological accuracy result."""
import json
from pathlib import Path

import numpy as np
import pytest

from bioalgo import real_execution as rx
from bioalgo.simulation import generate_world
from bioalgo.util import read_json, sha256, write_json


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    world = generate_world(tmp_path / 'data', 7, 'cna', n_spots=24, n_genes=30)
    obs = Path(world['observation_manifest'])
    meta = read_json(obs)
    meta.update(origin='real', real_data=True)
    write_json(obs, meta)  # Test-only schema fixture, not purported public data.
    path = write_json(tmp_path / 'protocol.json', {'schema_version': '1.0', 'image': 'fixture',
        'scope': 'Synthetic fixture flagged real solely to test orchestration', 'required_tasks': ['cna_profile'],
        'datasets': [{'id': 'case', 'observation': str(obs), 'patient_id': 'fixture', 'section_id': 's',
            'evaluations': [{'task': 'cna_profile', 'unavailable_reason': 'Fixture: no real DNA'}]}]})
    write_json(tmp_path / 'data/st_cnabench/upstream.json', {'fixture': True})
    monkeypatch.setattr(rx.subprocess, 'check_output', lambda *a, **k: 'sha256:' + 'a' * 64)
    return path, obs


def candidate(tmp_path, name='Candidate', contract='npz_v1'):
    source = tmp_path / (name + '.py')
    source.write_text('raise SystemExit(1)\n')
    return {'id': name, 'code_artifact': str(source), 'code_sha256': sha256(source),
            'origin': 'build_time_reference', 'io_contract': contract, 'arguments': []}


def test_freeze_rejects_mutated_counts_even_legacy_without_hash(protocol, tmp_path):
    path, obs = protocol
    frozen = rx.freeze_protocol(tmp_path, path)
    rx.verify_frozen(frozen)
    arrays = obs.parent / read_json(obs)['arrays_file']
    with arrays.open('ab') as out:
        out.write(b'changed')
    with pytest.raises(ValueError, match='Frozen benchmark input changed'):
        rx.verify_frozen(frozen)


def test_partition_requires_verified_identity(protocol, tmp_path):
    path, _ = protocol
    spec = read_json(path)
    spec['datasets'][0]['partition'] = 'evaluation'
    write_json(path, spec)
    with pytest.raises(ValueError, match='source-verified'):
        rx.freeze_protocol(tmp_path, path)


@pytest.mark.parametrize('mismatch', ['path', 'hash', None])
def test_expanded_hcc_truth_must_match_verified_identity(protocol, tmp_path, monkeypatch, mismatch):
    from bioalgo import sample_identity
    path, _ = protocol
    identity_path = write_json(tmp_path / 'identity.json', {'fixture': True})
    vcf = tmp_path / 'fixture.vcf'
    vcf.write_text('fixture reference; no biological result\n')
    truth = write_json(tmp_path / 'truth.json', {'facets_vcf': vcf.name, 'sha256': sha256(vcf)})
    different = write_json(tmp_path / 'different-truth.json', read_json(truth))
    identity = {'study_id': 'HRA000437', 'identity_kind': 'zzh_hcc_expansion_v1',
        'patient_id': 'fixture', 'section_id': 's', 'truth_manifest_path': str(truth),
        'truth_manifest_sha256': ('0' * 64 if mismatch == 'hash' else sha256(truth))}
    monkeypatch.setattr(sample_identity, 'checked_identity', lambda *args: (identity, {str(identity_path): sha256(identity_path)}))
    spec = read_json(path)
    spec['datasets'][0].update(identity=str(identity_path), partition='development',
        evaluations=[{'task': 'cna_profile', 'truth': str(different if mismatch == 'path' else truth)}])
    write_json(path, spec)
    if mismatch:
        with pytest.raises(ValueError, match='scoring truth differs from source-verified identity'):
            rx.freeze_protocol(tmp_path, path)
    else:
        frozen = rx.freeze_protocol(tmp_path, path)
        assert frozen['files'][str(truth)] == sha256(truth)


def test_patient_leakage_across_replicates_rejected(protocol, tmp_path, monkeypatch):
    from bioalgo import sample_identity
    path, _ = protocol
    identity = write_json(tmp_path / 'identity.json', {'fixture': True})
    def checked(*args):
        return {'study_id': 'FixtureStudy', 'patient_id': 'fixture', 'section_id': 's'}, {str(identity): sha256(identity)}
    monkeypatch.setattr(sample_identity, 'checked_identity', checked)
    spec = read_json(path)
    case = spec['datasets'][0]
    case.update(identity=str(identity), partition='development')
    spec['datasets'].append(dict(case, id='replicate', partition='evaluation'))
    write_json(path, spec)
    with pytest.raises(ValueError, match='Patient leakage'):
        rx.freeze_protocol(tmp_path, path)
    spec['datasets'][1]['partition'] = 'development'
    write_json(path, spec)
    frozen = rx.freeze_protocol(tmp_path, path)
    assert len(frozen['source_verified_identities']) == 2
    write_json(identity, {'changed': True})
    with pytest.raises(ValueError, match='Frozen benchmark input changed'):
        rx.verify_frozen(frozen)


@pytest.mark.parametrize('edit', ['omitted_task', 'duplicate', 'unsupported_export', 'bad_image'])
def test_protocol_refuses_ambiguous_or_incomplete_plan(protocol, tmp_path, monkeypatch, edit):
    path, _ = protocol
    spec = read_json(path)
    if edit == 'omitted_task':
        spec['required_tasks'].append('cn_loh')
    elif edit == 'duplicate':
        spec['datasets'].append(spec['datasets'][0])
    elif edit == 'unsupported_export':
        spec['required_tasks'] = ['cn_loh']
        spec['datasets'][0]['evaluations'] = [{'task': 'cn_loh'}]
    else:
        monkeypatch.setattr(rx.subprocess, 'check_output', lambda *a, **k: 'mutable-tag')
    write_json(path, spec)
    with pytest.raises(ValueError):
        rx.freeze_protocol(tmp_path, path)


@pytest.mark.parametrize('argument', ['--input=elsewhere', '--out', '--i=x', '{workspace}/truth'])
def test_reject_io_override(protocol, tmp_path, argument):
    item = candidate(tmp_path)
    item['arguments'] = [argument]
    with pytest.raises(ValueError, match='cannot override'):
        rx.validate_candidates(tmp_path, [item])


def test_candidate_change_and_duplicate_are_rejected(tmp_path):
    item = candidate(tmp_path)
    with pytest.raises(ValueError, match='duplicate'):
        rx.validate_candidates(tmp_path, [item, item])
    Path(item['code_artifact']).write_text('different code')
    with pytest.raises(ValueError, match='frozen hash'):
        rx.validate_candidates(tmp_path, [item])


def test_npz_csr_mismatch_never_executes(tmp_path, monkeypatch):
    obs = write_json(tmp_path / 'obs.json', {'storage_format': 'h5ad_csr_view'})
    monkeypatch.setattr(rx, 'JobRunner', lambda *a: pytest.fail('Must not submit incompatible contract'))
    result = rx.apply_candidate(obs, candidate(tmp_path), tmp_path / 'out', image='fixture')
    assert result['status'] == 'unsupported'
    assert not (tmp_path / 'out/workspace').exists()
    assert read_json(tmp_path / 'out/application.json') == result


def test_npz_to_csr_needs_explicit_conversion(protocol, tmp_path, monkeypatch):
    _, obs = protocol
    item = candidate(tmp_path, contract='bioalgo_csr_v1')
    monkeypatch.setattr(rx, 'JobRunner', lambda *a: pytest.fail('Undeclared conversion must not submit'))
    result = rx.apply_candidate(obs, item, tmp_path / 'undeclared', image='fixture')
    assert result['status'] == 'unsupported'
    item['observation_conversion'] = 'npz_to_csr'
    assert rx.validate_candidates(tmp_path, [item])[0]['observation_conversion'] == 'npz_to_csr'
    item['io_contract'] = 'npz_v1'
    with pytest.raises(ValueError, match='NPZ-to-CSR'):
        rx.validate_candidates(tmp_path, [item])


def test_explicit_npz_to_csr_preserves_counts_and_axes(protocol, tmp_path):
    from bioalgo.observations import ObservationReader
    from bioalgo.sparse_inputs import export_sparse_candidate_inputs
    _, obs = protocol
    meta = read_json(obs)
    meta['information_tier'] = 'reference_free'
    write_json(obs, meta)
    with ObservationReader(obs) as reader:
        expected = np.concatenate([block.toarray() for _, _, block in reader.blocks(5)])
        axes = {key: reader.axes[key].copy() for key in ('spot_ids', 'gene_ids', 'section_ids', 'starts', 'ends')}
    path = export_sparse_candidate_inputs(obs, tmp_path / 'sparse', block_rows=5)
    manifest = read_json(path)
    with np.load(path.parent / manifest['axes_file'], allow_pickle=False) as source:
        reread = {key: source[key] for key in source.files}
    from scipy.sparse import csr_matrix
    values = np.fromfile(path.parent / manifest['data_file'], dtype='<i8')
    indices = np.fromfile(path.parent / manifest['indices_file'], dtype='<i4')
    pointers = np.load(path.parent / manifest['indptr_file'], allow_pickle=False)
    actual = csr_matrix((values, indices, pointers), shape=manifest['shape']).toarray()
    assert np.array_equal(actual, expected)
    for key, value in axes.items():
        assert np.array_equal(reread[key], value)


def test_failed_jobs_stay_in_planned_panel(protocol, tmp_path, monkeypatch):
    path, _ = protocol
    frozen = rx.freeze_protocol(tmp_path, path)
    calls = []

    def failure(observation, item, output, **kwargs):
        calls.append(item['id'])
        result = {'status': 'timed_out', 'reason': 'Fixture timeout', 'job': {}}
        write_json(output / 'application.json', result)
        return result

    monkeypatch.setattr(rx, 'apply_candidate', failure)
    panel = [candidate(tmp_path, 'A'), candidate(tmp_path, 'B')]
    result = rx.run_real_panel(tmp_path, frozen, panel, tmp_path / 'out')
    for name, digest in frozen['evaluator_files'].items():
        assert sha256(tmp_path / 'out/code_snapshot/bioalgo' / name) == digest
    assert calls == ['A', 'B']
    assert result['status'] == 'partial'
    assert result['planned_pairs'] == 2 and result['completed_pairs'] == 0
    assert len(result['applications']) == 2
    coverage = result['datasets'][0]['method_coverage'][0]
    assert coverage['planned_methods'] == coverage['excluded_methods'] == ['A', 'B']
    assert result['datasets'][0]['counts'] == {'blocked': 1}
    with pytest.raises(FileExistsError):
        rx.run_real_panel(tmp_path, frozen, panel, tmp_path / 'out')
    assert calls == ['A', 'B']  # No silent relaunch on an existing output.


def test_submit_workspace_contains_no_private_truth(protocol, tmp_path, monkeypatch):
    _, obs = protocol
    seen = []

    class Runner:
        def __init__(self, *args):
            pass

        def submit_job(self, env, workspace, script, **kwargs):
            seen.extend(p.name for p in workspace.iterdir())
            assert set(seen) == {'input.npz', 'candidate.py'}
            with np.load(workspace / 'input.npz', allow_pickle=False) as data:
                assert not {'tumor_label', 'clone_labels', 'coordinates', 'total_copy'} & set(data.files)
            assert kwargs['measure_resources'] is True
            return {'id': 'candidate', 'status': 'running'}

        def wait_until_terminal(self, *a, **k):
            return {'id': 'candidate', 'status': 'failed'}

    monkeypatch.setattr(rx, 'JobRunner', Runner)
    result = rx.apply_candidate(obs, candidate(tmp_path), tmp_path / 'out', image='fixture')
    assert result['status'] == 'failed' and seen


def test_failed_measurement_not_presented_as_success(tmp_path):
    perf = tmp_path / 'run.perf'
    perf.write_text('Fixture measurement; parsing tested separately')
    application = write_json(tmp_path / 'application.json', {'status': 'failed'})
    app = {'status': 'failed', 'input_sha256': 'abc', 'image': 'fixture', 'hardware': {'cpu': 1},
        'candidate_sha256': 'def', 'candidate_origin': 'build_time_reference', 'candidate_arguments': [],
        'job': {'status': 'failed', 'fingerprint': 'ghi', 'resource_measurement': {'status': 'captured',
            'path': str(perf), 'sha256': sha256(perf)}}}
    path = rx.measurement_manifest(app, application, 'case', tmp_path / 'measurement')
    assert read_json(path)['status'] == 'failed'


def test_critic_receives_rna_coverage_and_oracle_policy():
    detailed = {'scope': 'RNA consensus only', 'reference_bins': 100, 'common_bins': 48,
        'common_reference_coverage': .48, 'threshold_policy': 'Evaluation oracle, not deployable',
        'zero_policy': 'Neutral or uncertain', 'metrics': [{'Metric': 'PCC', 'Value': .01}]}
    summary = rx.task_summary({'task': 'rna_proxy_profile', 'status': 'completed'}, detailed)
    assert summary['common_reference_coverage'] == .48
    assert summary['reference_bins'] == 100 and summary['common_bins'] == 48
    assert 'oracle' in summary['threshold_policy']
    assert 'uncertain' in summary['zero_policy']
    assert 'common_truth_coverage' not in summary  # RNA coverage is not DNA truth coverage.
