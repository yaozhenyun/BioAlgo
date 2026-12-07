import json

import numpy as np
import pandas as pd
import pytest

from bioalgo import copykat_real_suite as suite
from bioalgo.util import write_json


def frame(ids=('b1', 'b2', 'b3'), scores=(-.4, 0., .8)):
    source = pd.DataFrame({'BinID': ['b1', 'b2', 'b3'], 'Chromosome': ['1'] * 3,
        'Start': [0, 100, 200], 'End': [100, 200, 300], 'GT_Event': [-1, 0, 1],
        'GT_Score': [-1., 0., 1.], 'CopyKAT_CN_Score': scores})
    return source.set_index('BinID').loc[list(ids)].reset_index()


def test_aggregation_weights_sections_equally_and_freezes_common_bin_order():
    first, second = frame(), frame(('b3', 'b1'), (-.2, 0., .4))
    actual = suite.aggregate_sections([first, second])
    assert actual.BinID.tolist() == ['b1', 'b3']
    np.testing.assert_allclose(actual.CopyKAT_CN_Score, [-.3, .6])


def test_aggregation_never_silently_combines_different_patient_truth():
    first, second = frame(), frame()
    second.loc[0, 'GT_Score'] = 1.
    with pytest.raises(ValueError, match='disagree on matched DNA'):
        suite.aggregate_sections([first, second])


def test_aggregation_rejects_no_shared_bins_or_nonfinite_values():
    with pytest.raises(ValueError, match='no common frozen bins'):
        suite.aggregate_sections([frame(('b1',)), frame(('b2',))])
    altered = frame()
    altered.loc[0, 'CopyKAT_CN_Score'] = np.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        suite.aggregate_sections([altered])


def test_spec_cannot_hide_required_patient_or_duplicate_a_section():
    spec = {'kind': suite.KIND, 'aggregation': suite.AGGREGATION,
        'required_patients': ['P2', 'P6'], 'patients': [{'id': 'P6', 'sections': ['six']}],
        'sections': [{'id': 'six', 'patient_id': 'P6'}]}
    with pytest.raises(ValueError, match='omits a required patient'):
        suite._validate_spec(spec)
    spec['required_patients'] = ['P6']
    spec['sections'].append(spec['sections'][0])
    with pytest.raises(ValueError, match='duplicate'):
        suite._validate_spec(spec)


def test_missing_suite_is_explicitly_blocked_without_invented_scores(tmp_path):
    state = suite.real_suite_readiness(tmp_path, 'missing.json')
    assert not state['ready'] and state['status'] == 'blocked'
    assert state['blockers'] and state['patients'] == {}


def test_suite_paths_cannot_escape_project(tmp_path):
    with pytest.raises(ValueError, match='escapes project'):
        suite.real_suite_readiness(tmp_path, '../missing.json')


@pytest.fixture
def scoring_fixture(tmp_path, monkeypatch):
    baseline = frame()
    baseline.to_csv(tmp_path / 'baseline_bins.tsv', sep='\t', index=False)
    pm = write_json(tmp_path / 'patient.json', {'CopyKAT': suite._metrics(baseline, 'CopyKAT')})
    manifest = write_json(tmp_path / 'suite.json', {})
    spec = {'manifest': str(manifest), 'scope': 'fixture',
        'sections': [{'id': 's1', 'patient_id': 'P2', 'observation': 'obs1', 'domain': 'domain1'},
                     {'id': 's2', 'patient_id': 'P2', 'observation': 'obs2', 'domain': 'domain2'}],
        'patients': [{'id': 'P2', 'sections': ['s1', 's2'], 'frozen_manifest': str(pm),
            'scientific_status': 'provisional', 'formal_ground_truth_accepted': False, 'scope': 'bulk only'}]}
    monkeypatch.setattr(suite, 'load_real_suite', lambda *args, **kwargs: spec)
    def fake_score(root, domain, prediction, output):
        output.mkdir(parents=True)
        aligned = baseline.copy()
        aligned['Candidate_CN_Score'] = [-.5, .0, 1.]
        aligned.to_csv(output / 'aligned_cn.tsv', sep='\t', index=False)
        return {'status': 'completed', 'fixed_domain_verified': True,
            'domain_coverage': 1., 'full_coverage': .9 if domain == 'domain1' else .8,
            'candidate': suite._metrics(aligned, 'Candidate'), 'CopyKAT': suite._metrics(aligned, 'CopyKAT')}
    monkeypatch.setattr(suite, 'score_real', fake_score)
    return manifest


def test_score_requires_every_section_and_preserves_provisional_scope(tmp_path, scoring_fixture):
    with pytest.raises(ValueError, match='every section exactly once'):
        suite.score_real_suite(tmp_path, scoring_fixture, {'s1': 'pred1'}, tmp_path / 'missing')
    result = suite.score_real_suite(tmp_path, scoring_fixture, {'s1': 'pred1', 's2': 'pred2'}, tmp_path / 'complete')
    patient = result['patients']['P2']
    assert patient['status'] == 'completed'
    assert patient['full_coverage'] == .8
    assert patient['n_independent_patients'] == 1
    assert patient['formal_ground_truth_accepted'] is False
    assert patient['scientific_status'] == 'provisional'
    assert set(result['sections']) == {'s1', 's2'}
    assert result['sections']['s1']['aligned_cn_tsv'].endswith('sections/s1/aligned_cn.tsv')


def test_score_rejects_candidate_changed_patient_bins(tmp_path, scoring_fixture, monkeypatch):
    original = suite.score_real
    def change_bin(*args):
        result = original(*args)
        file = args[-1] / 'aligned_cn.tsv'
        altered = suite._frame(file)
        altered.loc[0, 'GT_Event'] = 1
        altered.to_csv(file, sep='\t', index=False)
        return result
    monkeypatch.setattr(suite, 'score_real', change_bin)
    with pytest.raises(ValueError, match='changes frozen patient bins'):
        suite.score_real_suite(tmp_path, scoring_fixture, {'s1': 'pred1', 's2': 'pred2'}, tmp_path / 'changed')


def test_aggregate_freezing_rejects_changed_native_metric():
    expected = suite._metrics(frame(), 'CopyKAT')
    actual = dict(expected, Gain_AUC=.75)
    with pytest.raises(ValueError, match='CopyKAT metric changed'):
        suite._check_metrics(expected, actual)


@pytest.mark.parametrize('failure', ['missing', 'rejected'])
def test_partial_scoring_retains_valid_sections_and_unaffected_patient(tmp_path, scoring_fixture, monkeypatch, failure):
    spec = suite.load_real_suite(tmp_path, scoring_fixture)
    spec['sections'].append({'id': 's6', 'patient_id': 'P6', 'observation': 'obs6', 'domain': 'domain6'})
    spec['patients'].append({**spec['patients'][0], 'id': 'P6', 'sections': ['s6']})
    predictions = {'s1': 'pred1', 's6': 'pred6'}
    if failure == 'rejected':
        original = suite.score_real
        def reject_one(root, domain, prediction, output):
            if domain == 'domain2':
                raise ValueError('Candidate drops fixed CopyKAT domain')
            return original(root, domain, prediction, output)
        monkeypatch.setattr(suite, 'score_real', reject_one)
        predictions['s2'] = 'rejected_prediction'
    result = suite.score_partial_real_suite(tmp_path, scoring_fixture, predictions, tmp_path / 'partial')
    assert result['status'] == 'partial' and not result['fixed_domain_verified']
    assert result['sections']['s1']['status'] == result['sections']['s6']['status'] == 'completed'
    assert result['sections']['s1']['candidate']['Macro_AUC'] == 1.
    assert result['sections']['s2']['status'] == ('failed' if failure == 'missing' else 'rejected_output')
    assert 'candidate' not in result['sections']['s2']
    assert result['patients']['P2']['status'] == 'failed'
    assert result['patients']['P2']['failed_sections'] == ['s2']
    assert 'candidate' not in result['patients']['P2'] and 'CopyKAT' not in result['patients']['P2']
    assert result['patients']['P6']['status'] == 'completed'
    assert result['patients']['P6']['candidate']['Macro_AUC'] == 1.
    assert (tmp_path / 'partial/sections/s1/aligned_cn.tsv').is_file()
    assert (tmp_path / 'partial/patients/P6/aligned_cn.tsv').is_file()


def test_partial_api_full_success_matches_strict_scores(tmp_path, scoring_fixture):
    predictions = {'s1': 'pred1', 's2': 'pred2'}
    strict = suite.score_real_suite(tmp_path, scoring_fixture, predictions, tmp_path / 'strict')
    partial = suite.score_partial_real_suite(tmp_path, scoring_fixture, predictions, tmp_path / 'partial')
    assert partial['status'] == 'completed' and partial['fixed_domain_verified']
    for key in ('candidate', 'CopyKAT', 'bins', 'full_coverage', 'domain_coverage', 'fixed_domain_verified'):
        assert partial['patients']['P2'][key] == strict['patients']['P2'][key]
    with pytest.raises(ValueError, match='foreign sections'):
        suite.score_partial_real_suite(tmp_path, scoring_fixture, {'unknown': 'pred'}, tmp_path / 'foreign')
