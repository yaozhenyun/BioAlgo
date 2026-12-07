"""Tiny actual-input fixtures and fake executions; never patient inference."""
from copy import deepcopy
from pathlib import Path
import shutil

import numpy as np
import pytest

from bioalgo import copykat_multimodal_runtime as runtime
from bioalgo.util import read_json, sha256, write_json
from test_copykat_capabilities import real_fixture


@pytest.fixture
def tiny_suite(tmp_path, monkeypatch):
    suite_file = write_json(tmp_path / 'suite.json', {'kind': 'tiny-suite-fixture'})
    sections, datasets = [], []
    for sid, patient in [('P2_ST_rep1', 'P2'), ('P2_ST_rep2', 'P2'), ('P2_ST_rep3', 'P2'), ('P6_vis_rep1', 'P6')]:
        obs, _ = real_fixture(tmp_path / sid)
        meta = read_json(obs)
        meta['id'] = sid + '_full'
        write_json(obs, meta)
        domain = write_json(tmp_path / sid / 'domain.json', {'kind': 'unscored-fixture'})
        sections.append({'id': sid, 'patient_id': patient, 'dataset_id': meta['id'],
            'observation': str(obs), 'observation_sha256': sha256(obs),
            'domain': str(domain), 'domain_sha256': sha256(domain)})
        # P6 intentionally retains its real historical protocol alias, which
        # differs from its observation id. Source identity must use metadata.
        datasets.append({'id': 'P6-Visium-full' if patient == 'P6' else meta['id'],
            'section_id': sid, 'patient_id': patient, 'observation': str(obs), 'evaluations': []})
    protocol = write_json(tmp_path / 'inputs.json', {'schema_version': '1.0', 'datasets': datasets})
    suite = {'manifest': str(suite_file), 'protocol': str(protocol), 'sections': sections,
             'patients': [{'id': 'P2'}, {'id': 'P6'}]}
    monkeypatch.setattr(runtime, 'load_real_suite', lambda *args, **kwargs: deepcopy(suite))
    prepared = runtime.prepare_multimodal_inputs(tmp_path, suite_file, tmp_path / 'prepared',
        limits={'memory_limit': '1g', 'cpu_limit': 1}, maximum_entries=1000)
    return suite, prepared


def fake_execution_and_scoring(monkeypatch, suite):
    calls, scores = [], []
    def apply(observation, candidate, output, *, image, timeout, execution_limits):
        meta = read_json(observation)
        mode = 'with_he' if meta['morphology_kind'] == 'actual_he' else 'without_he'
        output = Path(output)
        prediction = write_json(output / 'prediction.json', {'mode': mode, 'observation_id': meta['id']})
        calls.append({'observation': str(observation), 'mode': mode, 'candidate': candidate,
            'image': image, 'timeout': timeout, 'execution_limits': execution_limits})
        return {'status': 'completed', 'prediction': str(prediction), 'job': {'spec': {'timeout': timeout}}}
    def score(root, path, predictions, output):
        assert set(predictions) <= {s['id'] for s in suite['sections']}
        modes = {read_json(value)['mode'] for value in predictions.values()}
        mode = Path(output).name
        assert modes == {mode} or not modes
        for section in suite['sections']:
            if section['id'] in predictions:
                assert read_json(predictions[section['id']])['observation_id'] == section['dataset_id']
        scores.append((mode, dict(predictions)))
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        candidate = {'PCC': .62 if mode == 'with_he' else .60, 'Macro_AUC': .72 if mode == 'with_he' else .70}
        result = {'status': 'completed', 'patients': {pid: {'status': 'completed', 'candidate': candidate,
            'CopyKAT': {'PCC': .3, 'Macro_AUC': .5}, 'fixed_domain_verified': True,
            'domain_coverage': 1., 'full_coverage': 1.} for pid in ('P2', 'P6')},
            'sections': {s['id']: {'status': 'completed', 'aligned_cn_tsv': str(output / (s['id'] + '.tsv'))}
                         for s in suite['sections']}}
        for section in suite['sections']:
            if section['id'] not in predictions:
                result['status'] = 'partial'
                result['sections'][section['id']] = {'status': 'failed', 'reason': 'No completed section prediction supplied'}
                result['patients'][section['patient_id']] = {'status': 'failed', 'reason': 'Incomplete patient section evidence'}
        write_json(output / 'result.json', result)
        return result
    monkeypatch.setattr(runtime, 'apply_candidate', apply)
    monkeypatch.setattr(runtime, 'score_partial_real_suite', score)
    return calls, scores


def test_prepare_all_sections_and_both_arms_preserves_historical_p6_alias(tmp_path, tiny_suite):
    suite, prepared = tiny_suite
    assert set(prepared['sections']) == {section['id'] for section in suite['sections']}
    for sid, section in prepared['sections'].items():
        assert read_json(section['with_he'])['morphology_kind'] == 'actual_he'
        assert read_json(section['without_he'])['morphology_kind'] == 'absent'
        assert section['pair']['paired_inputs_verified']
        assert section['dataset_id'] == sid + '_full'
    assert runtime.validate_prepared_suite(tmp_path, suite['manifest'], prepared) == suite


def test_prepare_rejects_protocol_missing_any_frozen_section(tmp_path, tiny_suite):
    suite, _ = tiny_suite
    protocol = read_json(suite['protocol'])
    protocol['datasets'].pop()
    write_json(suite['protocol'], protocol)
    with pytest.raises(ValueError, match='exactly the frozen real suite'):
        runtime.prepare_multimodal_inputs(tmp_path, suite['manifest'], tmp_path / 'bad-prepare', limits={})


def test_evaluate_executes_eight_bound_applications_and_scores_both_patient_pairs(tmp_path, tiny_suite, monkeypatch):
    suite, prepared = tiny_suite
    calls, scores = fake_execution_and_scoring(monkeypatch, suite)
    class Deadline:
        def remaining(self):
            return 3
        def execution_timeout(self, ceiling):
            assert ceiling == 10
            return 3
    result = runtime.evaluate_multimodal_real(tmp_path, suite['manifest'], prepared, {'id': 'fixture'},
        tmp_path / 'evaluation', image='fixture-image', limits={'cpu_limit': 1}, timeout=10, deadline=Deadline())
    assert len(calls) == 8
    assert [item['mode'] for item in calls] == ['with_he', 'without_he'] * 4
    assert all(item['timeout'] == 3 and item['image'] == 'fixture-image' for item in calls)
    assert [mode for mode, _ in scores] == ['with_he', 'without_he']
    assert set(result['applications']) == set(prepared['sections'])
    assert all(set(pair) == {'with_he', 'without_he'} for pair in result['applications'].values())
    assert result['image_ablation']['status'] == 'completed'
    assert result['image_ablation']['patients']['P2']['sections'] == ['P2_ST_rep1', 'P2_ST_rep2', 'P2_ST_rep3']
    assert result['image_ablation']['patients']['P6']['sections'] == ['P6_vis_rep1']
    assert result['patients']['P2']['candidate']['PCC'] == .62
    assert result['image_ablation']['patients']['P2']['without_he']['PCC'] == .60


def test_failed_single_arm_cannot_become_measured_image_gain(tmp_path, tiny_suite, monkeypatch):
    suite, prepared = tiny_suite
    _, scores = fake_execution_and_scoring(monkeypatch, suite)
    original = runtime.apply_candidate
    def fail_one(observation, *args, **kwargs):
        if str(observation) == prepared['sections']['P2_ST_rep2']['without_he']:
            return {'status': 'failed', 'reason': 'fixture failure'}
        return original(observation, *args, **kwargs)
    monkeypatch.setattr(runtime, 'apply_candidate', fail_one)
    result = runtime.evaluate_multimodal_real(tmp_path, suite['manifest'], prepared, {'id': 'fixture'},
        tmp_path / 'evaluation', image='fixture-image', limits={}, timeout=10)
    assert result['status'] == 'partial'
    assert result['paired_scores']['with_he']['status'] == 'completed'
    assert result['paired_scores']['without_he']['status'] == 'partial'
    assert result['paired_scores']['without_he']['sections']['P2_ST_rep1']['status'] == 'completed'
    assert result['paired_scores']['without_he']['patients']['P6']['status'] == 'completed'
    assert result['paired_scores']['without_he']['patients']['P2']['status'] == 'failed'
    assert 'candidate' not in result['paired_scores']['without_he']['patients']['P2']
    assert result['image_ablation']['status'] == 'failed'
    assert not result['image_ablation']['patients']['P2']['paired_inputs_verified']
    assert result['image_ablation']['patients']['P6']['paired_inputs_verified']
    assert [mode for mode, _ in scores] == ['with_he', 'without_he']


def test_recompute_checks_every_saved_application_and_ignores_saved_metrics(tmp_path, tiny_suite, monkeypatch):
    from bioalgo import copykat_release
    suite, prepared = tiny_suite
    calls, scores = fake_execution_and_scoring(monkeypatch, suite)
    saved = runtime.evaluate_multimodal_real(tmp_path, suite['manifest'], prepared, {'id': 'fixture'},
        tmp_path / 'evaluation', image='fixture-image', limits={}, timeout=10)
    saved['patients']['P2']['candidate']['PCC'] = 99.
    saved['image_ablation']['status'] = 'forged'
    checks = []
    def check(app, inputs):
        assert app['status'] == 'completed'
        assert inputs['observation_manifest']['sha256'] == sha256(inputs['observation_manifest']['path'])
        checks.append(inputs)
    monkeypatch.setattr(copykat_release, 'check_bounded_application', check)
    result = runtime.recompute_multimodal_real(tmp_path, suite['manifest'], prepared, saved,
        {'id': 'fixture'}, tmp_path / 'recompute', image='fixture-image', limits={}, timeout=10)
    assert len(calls) == 8  # replay cannot trigger inference
    assert len(checks) == 8 and len(scores) == 4
    assert result['patients']['P2']['candidate']['PCC'] == .62
    assert result['image_ablation']['status'] == 'completed'
    assert {item['observation_manifest']['path'] for item in checks} == {
        section[mode] for section in prepared['sections'].values() for mode in ('with_he', 'without_he')}


@pytest.mark.parametrize('missing', ['section', 'arm'])
def test_recompute_rejects_missing_saved_section_or_ablation(tmp_path, tiny_suite, monkeypatch, missing):
    from bioalgo import copykat_release
    suite, prepared = tiny_suite
    fake_execution_and_scoring(monkeypatch, suite)
    saved = runtime.evaluate_multimodal_real(tmp_path, suite['manifest'], prepared, {'id': 'fixture'},
        tmp_path / 'evaluation', image='fixture-image', limits={}, timeout=10)
    monkeypatch.setattr(copykat_release, 'check_bounded_application', lambda *a, **k: None)
    if missing == 'section':
        del saved['applications']['P2_ST_rep3']
    else:
        del saved['applications']['P2_ST_rep1']['without_he']
    with pytest.raises(ValueError, match='every prepared section|omit an H&E ablation'):
        runtime.recompute_multimodal_real(tmp_path, suite['manifest'], prepared, saved,
            {}, tmp_path / 'recompute', image='fixture-image', limits={}, timeout=10)


@pytest.mark.parametrize('defect', ['missing_section', 'source_path', 'source_hash'])
def test_prepared_missing_or_substituted_source_is_rejected(tmp_path, tiny_suite, defect):
    suite, prepared = tiny_suite
    if defect == 'missing_section':
        del prepared['sections']['P2_ST_rep2']
    else:
        dense = prepared['sections']['P2_ST_rep1']['dense_observation']
        meta = read_json(dense)
        binding = meta['source_files']['autonomous_dense_source_manifest']
        if defect == 'source_path':
            binding['name'] = prepared['sections']['P2_ST_rep2']['observation']
        else:
            binding['sha256'] = '0' * 64
        write_json(dense, meta)
    with pytest.raises(ValueError, match='omits or adds sections|Dense source differs'):
        runtime.validate_prepared_suite(tmp_path, suite['manifest'], prepared)


@pytest.mark.parametrize('key', ['counts', 'count_mask', 'reference_mask'])
def test_forged_consistent_pair_cannot_replace_original_rna_or_reference(tmp_path, tiny_suite, key):
    suite, prepared = tiny_suite
    section = prepared['sections']['P2_ST_rep1']
    dense = Path(section['dense_observation'])
    dm = read_json(dense)
    arrays_path = dense.parent / dm['arrays_file']
    with np.load(arrays_path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    if key == 'counts':
        arrays[key][0, 0] += 1
    elif key == 'count_mask':
        arrays[key][0, 0] = not arrays[key][0, 0]
    else:
        arrays[key][0] = not arrays[key][0]
    np.savez_compressed(arrays_path, **arrays)
    dm['arrays_sha256'] = sha256(arrays_path)
    write_json(dense, dm)
    # An internally consistent forged pair must still fail against the frozen
    # original. Refresh even parent hashes so this exercises source comparison.
    for mode in ('with_he', 'without_he'):
        view = Path(section[mode])
        vm = read_json(view)
        shutil.copyfile(arrays_path, view.parent / vm['arrays_file'])
        vm['arrays_sha256'] = sha256(arrays_path)
        vm['source_files']['capability_source']['sha256'] = sha256(dense)
        if vm.get('image_alignment'):
            vm['image_alignment']['source_observation_sha256'] = sha256(dense)
        write_json(view, vm)
    section['pair'] = runtime.verify_image_pair(section['with_he'], section['without_he'])
    with pytest.raises(ValueError, match='RNA or assayed mask changed|axes changed: reference_mask'):
        runtime.validate_prepared_suite(tmp_path, suite['manifest'], prepared)


def test_report_pairing_retains_verified_section_and_patient_domains(tmp_path, tiny_suite, monkeypatch):
    from bioalgo import copykat_real
    suite, prepared = tiny_suite
    fake_execution_and_scoring(monkeypatch, suite)
    saved = runtime.evaluate_multimodal_real(tmp_path, suite['manifest'], prepared, {'id': 'fixture'},
        tmp_path / 'evaluation', image='fixture-image', limits={}, timeout=10)
    monkeypatch.setattr(copykat_real, 'checked_domain', lambda path: (None, {'baseline_manifest': 'fixture-baseline.json'}))
    for mode, scored in saved['paired_scores'].items():
        for sid, score in scored['sections'].items():
            score.update(fixed_domain_verified=True, domain_sha256=prepared['sections'][sid]['domain_sha256'])
        for pid, score in scored['patients'].items():
            score['frozen_manifest_sha256']='frozen-patient-'+pid
    cases=runtime.real_report_cases(saved, prepared)
    for case in cases:
        assert case['paired_inputs_verified'] is True
        if case.get('patient_aggregate'):
            assert case['pairing_domain_id']=='frozen-patient-'+case['patient_id']
        else:
            assert case['pairing_domain_id']==prepared['sections'][case['region_id']]['domain_sha256']
    saved['paired_scores']['without_he']['sections']['P2_ST_rep1']['fixed_domain_verified']=False
    saved['image_ablation']['patients']['P6']['paired_inputs_verified']=False
    changed={case['id']:case for case in runtime.real_report_cases(saved, prepared)}
    assert changed['P2_ST_rep1-without_he']['pairing_domain_id'] is None
    assert changed['P6-with_he-patient']['paired_inputs_verified'] is False
    assert changed['P6-without_he-patient']['paired_inputs_verified'] is False
