"""Engineering fixtures, not evidence of biological accuracy or a live run."""
from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
import pytest

from bioalgo import supplemental_real as sr
from bioalgo import real_execution as rx
from bioalgo import sample_identity
from bioalgo.live import export_candidate_inputs
from bioalgo.simulation import generate_world
from bioalgo.util import read_json, write_json, sha256


@pytest.fixture
def source(tmp_path, monkeypatch):
    world = generate_world(tmp_path / 'world', 7, 'cna', n_spots=24, n_genes=30)
    observation = Path(world['observation_manifest'])
    meta = read_json(observation)
    meta.update(origin='real', real_data=True, morphology_kind='absent')
    write_json(observation, meta)
    identity = write_json(tmp_path / 'source-identity.json', {'fixture': True})
    vcf = tmp_path / 'DNA.vcf'
    vcf.write_text('EXPLICIT TEST FIXTURE NOT BIOLOGICAL DNA\n')
    truth = write_json(tmp_path / 'truth.json', {'facets_vcf': vcf.name, 'sha256': sha256(vcf)})
    protocol = write_json(tmp_path / 'protocol.json', {'schema_version': '1.0', 'image': 'fixture',
        'scope': 'Explicit synthetic engineering fixture, not public data',
        'required_tasks': ['cna_profile', 'computational_efficiency'],
        'datasets': [{'id': 'FixtureRegion', 'patient_id': 'FixturePatient', 'section_id': 'section-0',
            'observation': str(observation), 'identity': str(identity), 'partition': 'development',
            'evaluations': [{'task': 'cna_profile', 'truth': str(truth), 'parameters': {'bin_size': 100000}},
                            {'task': 'computational_efficiency'}]}]})
    write_json(tmp_path / 'data/st_cnabench/upstream.json', {'fixture': True})
    checked = []
    def fake_identity(root, path, obs):
        checked.append((str(path), str(obs)))
        assert Path(path) == identity and Path(obs) == observation
        return {'study_id': 'FixtureStudy', 'patient_id': 'FixturePatient', 'section_id': 'section-0'}, {str(identity): sha256(identity)}
    monkeypatch.setattr(sample_identity, 'checked_identity', fake_identity)
    monkeypatch.setattr(rx.subprocess, 'check_output', lambda *a, **k: 'sha256:' + 'a' * 64)
    return {'protocol': protocol, 'observation': observation, 'identity': identity, 'truth': truth, 'checked': checked}


def prepare(tmp_path, source, **kwargs):
    return sr.prepare_supplemental_real(tmp_path, source['protocol'], tmp_path / 'prepared',
                                        image='sha256:' + 'a' * 64, **kwargs)


def test_full_view_retains_source_identity_all_counts_axes_and_absent_image(tmp_path, source):
    originals = {str(p): sha256(p) for p in (source['protocol'], source['observation'], source['identity'], source['truth'])}
    prepared = prepare(tmp_path, source)
    assert source['checked'] == [(str(source['identity']), str(source['observation']))]
    assert originals == {p: sha256(p) for p in originals}
    view = prepared['cases'][0]
    receipt = read_json(view['receipt']['path'])
    assert receipt['source_identity'] == sr.bound_file(source['identity'])
    assert receipt['shape'] == [24, 30]
    assert receipt['filtered_rows'] == receipt['filtered_genes'] == 0
    assert receipt['truth_used'] is False
    with sr.ObservationReader(source['observation']) as original, sr.ObservationReader(view['observation']) as converted:
        assert np.array_equal(original.axes['counts'], converted.axes['counts'])
        assert all(np.array_equal(original.axes[k], converted.axes[k]) for k in sr.AXES)
    path = export_candidate_inputs(view['observation'], tmp_path / 'candidate-input', io_contract='npz_multimodal_v2')
    with np.load(path) as values:
        assert not bool(values['image_available'])
        assert values['image_rgb'].shape == (0, 0, 3)
        assert not {'truth', 'DNA', 'identity', 'source_files', 'patient_id'} & set(values.files)
    assert source['truth'].name not in path.read_bytes().decode('latin1')
    assert prepared['independent_patient_count'] == 1
    assert sr.validate_supplemental_real(prepared)


@pytest.mark.parametrize('partition,identity', [('evaluation', True), ('development', False), ('unspecified', True)])
def test_only_explicit_identity_verified_development_data_allowed(tmp_path, source, partition, identity):
    spec = read_json(source['protocol'])
    spec['datasets'][0]['partition'] = partition
    if not identity:
        del spec['datasets'][0]['identity']
    write_json(source['protocol'], spec)
    with pytest.raises(ValueError, match='source-verified development'):
        prepare(tmp_path, source)


def test_dense_ceiling_fails_without_downsampling(tmp_path, source):
    before = sha256(source['observation'])
    with pytest.raises(ValueError, match='entry limit'):
        prepare(tmp_path, source, maximum_entries=24 * 30 - 1)
    assert sha256(source['observation']) == before


def test_explicit_larger_full_input_ceiling_is_supported(tmp_path, source):
    prepared = prepare(tmp_path, source, maximum_entries=320_000_000)
    assert prepared['maximum_entries'] == 320_000_000
    assert prepared['limits'] == {'memory_limit': '16g', 'cpu_limit': 2}


def test_sparse_input_converts_complete_rows_and_columns(tmp_path, source):
    import h5py
    from scipy.sparse import csr_matrix
    meta = read_json(source['observation'])
    arrays_path = source['observation'].parent / meta['arrays_file']
    with np.load(arrays_path) as saved:
        arrays = {key: saved[key] for key in sr.AXES}
        counts = saved['counts'].copy()
    sparse = csr_matrix(counts)
    count_path = source['observation'].parent / 'source_counts.h5ad'
    with h5py.File(count_path, 'w') as h5:
        x = h5.create_group('X')
        x.attrs['encoding-type'] = 'csr_matrix'
        x.attrs['shape'] = counts.shape
        for name in ('data', 'indices', 'indptr'):
            x.create_dataset(name, data=getattr(sparse, name))
    arrays.update(source_row_indices=np.arange(counts.shape[0]), source_gene_indices=np.arange(counts.shape[1]))
    np.savez_compressed(arrays_path, **arrays)
    meta.update(storage_format='h5ad_csr_view', counts_file=count_path.name,
                counts_sha256=sha256(count_path), arrays_sha256=sha256(arrays_path), count_mask_kind='all_assayed')
    write_json(source['observation'], meta)
    prepared = prepare(tmp_path, source)
    with sr.ObservationReader(prepared['cases'][0]['observation']) as converted:
        assert np.array_equal(counts, converted.axes['counts'])
        assert converted.axes['count_mask'].all()


def test_independent_round_trip_detects_corrupted_serialization(tmp_path, source, monkeypatch):
    original_save = sr.np.savez_compressed
    def corrupt(path, **arrays):
        arrays['counts'][0, 0] += 1
        return original_save(path, **arrays)
    monkeypatch.setattr(sr.np, 'savez_compressed', corrupt)
    with pytest.raises(ValueError, match='changed counts'):
        prepare(tmp_path, source)


@pytest.mark.parametrize('target', ['identity', 'truth', 'observation', 'derived_arrays', 'prepared_case'])
def test_source_or_derived_changes_fail_closed(tmp_path, source, target):
    prepared = prepare(tmp_path, source)
    if target == 'prepared_case':
        prepared['cases'][0]['patient_id'] = 'ReplacementPatient'
    else:
        if target == 'derived_arrays':
            view = Path(prepared['cases'][0]['observation'])
            path = view.parent / read_json(view)['arrays_file']
        else:
            path = source[target]
        with Path(path).open('ab') as stream:
            stream.write(b'changed')
    with pytest.raises(ValueError, match='changed'):
        sr.validate_supplemental_real(prepared)


def candidate(tmp_path):
    code = tmp_path / 'candidate.py'
    code.write_text('# Exact synthetic test-only candidate\n')
    return {'id': 'CandidateFixture', 'code_artifact': str(code), 'code_sha256': sha256(code),
            'io_contract': 'npz_multimodal_v2', 'origin': 'runtime_api_generated', 'arguments': []}


def fake_execution(tmp_path, source, monkeypatch, *, complete=True):
    calls = []
    def apply(observation, selected, output, **kwargs):
        calls.append(('execute', observation, selected.copy(), kwargs))
        output.mkdir(parents=True)
        app = {'status': 'completed' if complete else 'failed', 'prediction': '/private/prediction',
            'validation': {'performance_comparison_eligible': complete, 'n_callable': 720, 'n_entries': 720},
            'candidate_sha256': selected['code_sha256']}
        write_json(output / 'application.json', app)
        return app
    def profile(observation, prediction, output, **kwargs):
        calls.append(('profile', observation, kwargs))
        write_json(output / 'profile.json', {'fixture': True})
    def score(root, profiles, truth, output, **kwargs):
        calls.append(('score', truth, kwargs))
        record = {'status': 'completed', 'metrics': [{'Method': 'Candidate', 'Metric': 'PCC', 'Value': .2,
            'private_truth_path': str(source['truth'])}], 'common_bins': 20, 'truth_bins': 22,
            'common_truth_coverage': 20 / 22, 'truth': {'PRIVATE_RAW_TRUTH': 'never in feedback'}}
        write_json(output / 'result.json', record)
        return record
    monkeypatch.setattr(sr, 'apply_candidate', apply)
    monkeypatch.setattr(sr, 'export_profile', profile)
    monkeypatch.setattr(sr, 'evaluate_cna_profile', score)
    monkeypatch.setattr(sr, 'measurement_manifest', lambda app, path, dataset, output:
                        write_json(output / 'measurement.json', {'fixture': True}))
    return calls


def test_evaluates_same_bytes_and_original_truth_with_sanitized_feedback(tmp_path, source, monkeypatch):
    prepared = prepare(tmp_path, source)
    selected = candidate(tmp_path)
    calls = fake_execution(tmp_path, source, monkeypatch)
    result = sr.evaluate_supplemental_real(tmp_path, prepared, selected, tmp_path / 'evaluation')
    assert calls[0][2]['code_sha256'] == selected['code_sha256']
    assert calls[0][1] == prepared['cases'][0]['observation']
    assert calls[0][3]['execution_limits'] == {'memory_limit': '16g', 'cpu_limit': 2}
    assert calls[-1] == ('score', str(source['truth']), {'bin_size': 100000})
    assert result['status'] == 'completed'
    public = json.dumps(result['summary'])
    assert 'PRIVATE_RAW_TRUTH' not in public and str(source['truth']) not in public
    assert result['summary']['regions'][0]['metrics'][0]['Value'] == .2
    assert result['summary']['held_out_validation'] is False
    assert result['summary']['qualification_policy_changed'] is False


def test_failed_application_not_hidden_or_scored(tmp_path, source, monkeypatch):
    prepared = prepare(tmp_path, source)
    calls = fake_execution(tmp_path, source, monkeypatch, complete=False)
    result = sr.evaluate_supplemental_real(tmp_path, prepared, candidate(tmp_path), tmp_path / 'evaluation')
    assert result['status'] == 'partial'
    assert [call[0] for call in calls] == ['execute']
    assert result['summary']['regions'][0]['scoring_status'] == 'not_scored'


def test_scoring_failure_retained_as_partial(tmp_path, source, monkeypatch):
    prepared = prepare(tmp_path, source)
    fake_execution(tmp_path, source, monkeypatch)
    def fail(*args, **kwargs):
        raise ValueError('Private evaluator failure at ' + str(source['truth']))
    monkeypatch.setattr(sr, 'evaluate_cna_profile', fail)
    result = sr.evaluate_supplemental_real(tmp_path, prepared, candidate(tmp_path), tmp_path / 'evaluation')
    assert result['status'] == 'partial'
    assert result['rows'][0]['error']
    assert str(source['truth']) not in json.dumps(result['summary'])


def test_low_callability_reported_without_inventing_new_qualification_gate(tmp_path, source, monkeypatch):
    prepared = prepare(tmp_path, source)
    fake_execution(tmp_path, source, monkeypatch)
    original = sr.apply_candidate
    def partial_calls(*args, **kwargs):
        app = original(*args, **kwargs)
        app['validation']['n_callable'] = 10
        write_json(args[2] / 'application.json', app)
        return app
    monkeypatch.setattr(sr, 'apply_candidate', partial_calls)
    result = sr.evaluate_supplemental_real(tmp_path, prepared, candidate(tmp_path), tmp_path / 'evaluation')
    assert result['status'] == 'completed'
    assert result['summary']['regions'][0]['full_input_call_fraction'] == 10 / 720


def test_undefined_metrics_are_not_completed_evidence():
    summary = sr._public_score({'id': 'region', 'patient_id': 'patient', 'section_id': 'section'},
        {'status': 'completed'}, {'status': 'completed', 'metrics': [{'Metric': 'PCC', 'Value': float('nan')}]})
    assert summary['scoring_status'] == 'undefined_metrics'
    assert summary['metrics'][0]['Value'] is None


def test_public_resource_feedback_uses_allowlisted_scalars_without_logs_or_paths(tmp_path):
    output=tmp_path/'HOST_ONLY_JOB'; output.mkdir()
    (output/'resource_usage.perf').write_text('Maximum resident set size (kbytes): 12345\nPRIVATE_RAW_TRUTH\n')
    summary=sr._public_score({'id':'region','patient_id':'patient','section_id':'section'},
        {'status':'completed','job':{'output_dir':str(output),'exit_code':0,'elapsed_seconds':3.5}},
        {'status':'completed','metrics':[{'Metric':'PCC','Value':-.2}]})
    assert summary['execution_summary']['max_rss_kib']==12345
    assert summary['execution_summary']['elapsed_seconds']==3.5
    assert summary['execution_summary']['oom_confirmed'] is None
    public=json.dumps(summary)
    assert 'HOST_ONLY_JOB' not in public and 'PRIVATE_RAW_TRUTH' not in public


def test_release_requires_verified_job_before_rescoring(tmp_path, source, monkeypatch):
    prepared = prepare(tmp_path, source)
    selected = candidate(tmp_path)
    fake_execution(tmp_path, source, monkeypatch)
    result = sr.evaluate_supplemental_real(tmp_path, prepared, selected, tmp_path / 'evaluation')
    # The synthetic application lacks a persisted, isolated Docker job. Real
    # release verification must reject it even though its summary says complete.
    with pytest.raises(ValueError, match='execution timeout'):
        sr.recompute_supplemental_real(tmp_path, prepared, selected, result, tmp_path / 'recompute')


def test_recomputed_score_disagreement_rejected(tmp_path, source, monkeypatch):
    prepared = prepare(tmp_path, source)
    selected = candidate(tmp_path)
    fake_execution(tmp_path, source, monkeypatch)
    result = sr.evaluate_supplemental_real(tmp_path, prepared, selected, tmp_path / 'evaluation')
    checks = []
    monkeypatch.setattr(sr, 'check_bounded_application', lambda app, binding: checks.append(binding))
    verified = sr.recompute_supplemental_real(tmp_path, prepared, selected, result, tmp_path / 'good-recompute')
    assert verified['status'] == 'verified' and len(checks) == 1
    result['rows'][0]['summary']['metrics'][0]['Value'] = .9
    with pytest.raises(ValueError, match='recomputed metrics differ'):
        sr.recompute_supplemental_real(tmp_path, prepared, selected, result, tmp_path / 'bad-recompute')


def unavailable_coordinates(source):
    meta = read_json(source['observation'])
    path = source['observation'].parent / meta['arrays_file']
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key].copy() for key in loaded.files}
    mask = np.arange(len(arrays['spot_ids'])) % 2 == 0
    arrays['spatial_valid_mask'] = mask
    arrays['coordinates'][~mask] = 0
    np.savez_compressed(path, **arrays)
    meta.update(arrays_sha256=sha256(path), source_quality_policy='rna_only_spatial_unverified')
    write_json(source['observation'], meta)
    return mask


def test_unavailable_coordinates_preserve_full_rna_and_freeze_coordinate_only_probes(tmp_path, source):
    mask = unavailable_coordinates(source)
    prepared = prepare(tmp_path, source, maximum_entries=256_000_000)
    case = prepared['cases'][0]
    assert case['spatial_validity'] == {'declared': True, 'verified_rows': 12, 'unavailable_rows': 12}
    assert [probe['name'] for probe in case['spatial_probes']] == list(sr.SPATIAL_PROBES)
    with sr.ObservationReader(case['observation']) as original:
        for probe in case['spatial_probes']:
            with sr.ObservationReader(probe['observation']) as transformed:
                for key in (*sr.AXES, 'counts', 'count_mask', 'spatial_valid_mask'):
                    if key != 'coordinates':
                        assert np.array_equal(original.axes[key], transformed.axes[key])
                assert np.array_equal(original.axes['coordinates'][mask], transformed.axes['coordinates'][mask])
                assert not np.array_equal(original.axes['coordinates'][~mask], transformed.axes['coordinates'][~mask])
            assert read_json(probe['receipt']['path'])['truth_used'] is False
    assert sr.validate_supplemental_real(prepared)
    path = export_candidate_inputs(case['observation'], tmp_path / 'candidate-spatial-input', io_contract='npz_multimodal_v2')
    with np.load(path) as exported:
        assert np.array_equal(exported['spatial_valid_mask'], mask)


@pytest.mark.parametrize('mask,policy,morphology', [
    (None, 'rna_only_spatial_unverified', 'absent'),
    (np.array([1, 0]), 'rna_only_spatial_unverified', 'absent'),
    (np.array([True]), 'rna_only_spatial_unverified', 'absent'),
    (np.array([True, False]), None, 'absent'),
    (np.array([True, False]), 'rna_only_spatial_unverified', 'actual_he')])
def test_unavailable_coordinates_need_valid_explicit_declaration(mask, policy, morphology):
    reader = SimpleNamespace(shape=(2, 3), axes={'spatial_valid_mask': mask},
                             manifest={'source_quality_policy': policy, 'morphology_kind': morphology})
    with pytest.raises(ValueError):
        sr._spatial_validity(reader)


def test_expansion_identity_binds_exact_matched_dna(tmp_path, source):
    case = read_json(source['protocol'])['datasets'][0]
    write_json(source['identity'], {'identity_kind': 'zzh_hcc_expansion_v1',
        'truth_manifest_path': str(source['truth']), 'truth_manifest_sha256': '0' * 64})
    with pytest.raises(ValueError, match='DNA reference differs'):
        sr._check_identity_truth(case)
    record = read_json(source['identity'])
    record['truth_manifest_sha256'] = sha256(source['truth'])
    write_json(source['identity'], record)
    sr._check_identity_truth(case)


@pytest.mark.parametrize('uses_invalid_coordinates', [False, True])
def test_full_input_coordinate_invariance_controls_scoring_and_release(tmp_path, source, monkeypatch, uses_invalid_coordinates):
    unavailable_coordinates(source)
    prepared = prepare(tmp_path, source)
    selected = candidate(tmp_path)
    calls = fake_execution(tmp_path, source, monkeypatch)
    fake_apply = sr.apply_candidate
    def predict(observation, chosen, output, **kwargs):
        app = fake_apply(observation, chosen, output, **kwargs)
        with sr.ObservationReader(observation) as reader:
            value = float(np.square(reader.axes['coordinates'][~reader.axes['spatial_valid_mask']]).sum()) if uses_invalid_coordinates else 0.
            np.savez_compressed(output / 'prediction.npz', relative_cna=np.full(reader.shape, value),
                                callable_mask=np.ones(reader.shape, dtype=bool))
        app['prediction'] = str(write_json(output / 'prediction.json',
            {'arrays_file': 'prediction.npz', 'arrays_sha256': sha256(output / 'prediction.npz')}))
        write_json(output / 'application.json', app)
        return app
    monkeypatch.setattr(sr, 'apply_candidate', predict)
    result = sr.evaluate_supplemental_real(tmp_path, prepared, selected, tmp_path / 'evaluated')
    region = result['summary']['regions'][0]
    assert sum(call[0] == 'execute' for call in calls) == 3
    if uses_invalid_coordinates:
        assert result['status'] == 'partial'
        assert region['spatial_coordinate_audit']['status'] == 'failed'
        assert region['scoring_status'] == 'invalid_coordinate_dependence_or_execution_failure'
        assert not any(call[0] == 'score' for call in calls)
    else:
        assert result['status'] == 'completed'
        assert region['spatial_coordinate_audit']['passed_probes'] == 2
        checks = []
        monkeypatch.setattr(sr, 'check_bounded_application', lambda app, binding: checks.append(binding))
        verified = sr.recompute_supplemental_real(tmp_path, prepared, selected, result, tmp_path / 'verified')
        assert verified['status'] == 'verified' and len(checks) == 3
        expected = [prepared['cases'][0]['observation'], *[p['observation'] for p in prepared['cases'][0]['spatial_probes']]]
        assert [b['observation_manifest']['path'] for b in checks] == expected
        result['rows'][0]['spatial_audit']['checks'].pop()
        with pytest.raises(ValueError, match='probe membership changed'):
            sr.recompute_supplemental_real(tmp_path, prepared, selected, result, tmp_path / 'tampered')
