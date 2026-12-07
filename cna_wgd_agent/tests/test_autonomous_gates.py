"""Adversarial qualification fixtures; these are not algorithm performance evidence."""
from copy import deepcopy

import pytest

from bioalgo.autonomous_gates import (
    DEFAULT_POLICY, DEFAULT_SCENARIOS, assess_real, assess_simulation, validate_policy,
)


def simulation_rows():
    rows = []
    for method, rmse, f1 in [('rna-reference', .4, .4), ('pooled-v4-1', .25, .6), ('candidate', .24, .61)]:
        for seed in (13, 17):
            for scenario in DEFAULT_SCENARIOS:
                altered = scenario not in ('no_cna', 'transcriptional')
                rows.append({'candidate': method, 'seed': seed, 'scenario': scenario, 'failure': None,
                    'E1': {'rmse': rmse, 'n_eligible': 1000, 'n_callable': 990, 'coverage': .99,
                           'gain_f1': f1 if altered else None, 'loss_f1': f1 if altered else None,
                           'predicted_events': 2 if altered else 0}})
    return rows


def sim_assess(rows, **kwargs):
    return assess_simulation(rows, 'candidate', [13, 17], DEFAULT_SCENARIOS, **kwargs)


def real_fixture():
    profile = {'dataset_id': 'P6', 'patient_id': 'P6', 'section_id': 'rep1', 'genome_build': 'GRCh38',
        'observation_manifest_sha256': 'o' * 64, 'minimum_call_fraction': .5,
        'spots_eligible': 100, 'genes_total': 1000, 'genes_retained': 900}
    report = {'status': 'completed', 'task': 'cna_profile', 'truth': {'kind': 'matched_bulk_dna'},
        'truth_bins': 1000, 'common_bins': 700, 'common_truth_coverage': .7,
        'method_bins': {'candidate': 710, 'baseline': 710},
        'profiles': {'candidate': deepcopy(profile), 'baseline': deepcopy(profile)}, 'metrics': []}
    for method, values in [('candidate', [.3, .61, .65]), ('baseline', [.2, .60, .62])]:
        for metric, value in zip(('PCC', 'Gain_AUC', 'Loss_AUC'), values):
            report['metrics'].append({'Method': method, 'Metric': metric, 'Value': value, 'Level': 'CN_Profile'})
    domain = {'baseline_bin_count': 700, 'shared_bin_count': 700, 'baseline_bins_sha256': 'a' * 64,
        'shared_bins_sha256': 'a' * 64, 'candidate_covers_baseline_domain': True,
        'candidate_profile_call_coverage': .98, 'baseline_profile_call_coverage': .98}
    return report, domain


def set_metric(report, method, metric, value):
    next(r for r in report['metrics'] if r['Method'] == method and r['Metric'] == metric)['Value'] = value


def test_policy_copied_and_only_tightened():
    policy = validate_policy({'simulation_rmse_ratio_max': .8, 'real_pcc_improvement_min': .02})
    assert policy['simulation_rmse_ratio_max'] == .8
    assert DEFAULT_POLICY['simulation_rmse_ratio_max'] == .9
    for overrides in ({'allow_anything': True}, {'simulation_mean_coverage_min': .9},
                      {'simulation_strong_rmse_ratio_max': 1.1}, {'real_macro_auc_floor': .4},
                      {'real_pcc_improvement_min': float('nan')}, {'real_pcc_improvement_min': True}):
        with pytest.raises(ValueError):
            validate_policy(overrides)


def test_simulation_passes_full_denominator_and_null_control_f1():
    result = sim_assess(simulation_rows())
    assert result['qualified'] and result['status'] == 'passed'
    assert result['planned_rows'] == 42 and result['planned_worlds_per_method'] == 14
    assert result['metrics']['candidate']['altered_worlds'] == 10
    assert result['metrics']['candidate']['gain_f1'] == .61
    assert result['independent_seed_count'] == 2
    assert len(result['scenarios']) == 21


@pytest.mark.parametrize('defect', ['missing', 'duplicate', 'extra', 'execution_failure', 'missing_failure',
    'missing_metric', 'nan', 'infinite', 'low_coverage', 'coverage_lie', 'denominator_mismatch',
    'weak_gain', 'weak_loss', 'weak_rmse', 'empty_E1', 'malformed_E1'])
def test_simulation_fails_closed_without_success_subset(defect):
    rows = simulation_rows()
    row = next(r for r in rows if r['candidate'] == 'candidate' and r['scenario'] == 'cna')
    if defect == 'missing':
        rows.remove(row)
    elif defect == 'duplicate':
        rows.append(deepcopy(row))
    elif defect == 'extra':
        extra = deepcopy(row)
        extra['candidate'] = 'unexpected'
        rows.append(extra)
    elif defect == 'execution_failure':
        row['failure'] = 'out of memory'
    elif defect == 'missing_failure':
        row.pop('failure')
    elif defect == 'missing_metric':
        row['E1'].pop('gain_f1')
    elif defect in ('nan', 'infinite'):
        row['E1']['rmse'] = float('nan') if defect == 'nan' else float('inf')
    elif defect == 'low_coverage':
        row['E1'].update(coverage=.79, n_callable=790)
    elif defect == 'coverage_lie':
        row['E1']['n_callable'] = 5
    elif defect == 'denominator_mismatch':
        row['E1'].update(n_eligible=100, n_callable=99)
    elif defect in ('weak_gain', 'weak_loss', 'weak_rmse'):
        for item in rows:
            if item['candidate'] == 'candidate':
                item['E1'][{'weak_gain': 'gain_f1', 'weak_loss': 'loss_f1', 'weak_rmse': 'rmse'}[defect]] = .5 if defect != 'weak_rmse' else .3
    elif defect == 'empty_E1':
        row.pop('E1')
    else:
        row['E1'] = 'untrusted prose'
    result = sim_assess(rows)
    assert not result['qualified'] and result['status'] == 'failed'


def test_simulation_rejects_weakened_or_ambiguous_panel():
    with pytest.raises(ValueError):
        assess_simulation([], 'candidate', [13, 13], DEFAULT_SCENARIOS)
    with pytest.raises(ValueError):
        assess_simulation([], 'candidate', [13], ['cna'])
    with pytest.raises(ValueError):
        sim_assess([], strong_baseline_id='candidate')
    assert not sim_assess([])['qualified']


def test_real_requires_superiority_on_same_fixed_domain():
    report, domain = real_fixture()
    result = assess_real(report, 'candidate', 'baseline', domain_evidence=domain)
    assert result['qualified']
    assert result['metrics']['candidate']['Macro_AUC'] == pytest.approx(.63)
    assert not assess_real(report, 'candidate', 'baseline')['qualified']


@pytest.mark.parametrize('defect', ['equal_pcc', 'negative_pcc', 'equal_macro_auc', 'auc_regression',
    'below_chance', 'null_metric', 'duplicate_metric', 'wrong_level', 'extra_method', 'missing_method',
    'coverage_loss', 'same_count_different_bins', 'bin_count_lie', 'gene_loss', 'call_loss',
    'changed_input', 'inconsistent_fraction', 'partial', 'not_dna', 'nonfinite'])
def test_real_rejects_metric_or_coverage_shortcuts(defect):
    report, domain = real_fixture()
    if defect == 'equal_pcc':
        set_metric(report, 'candidate', 'PCC', .2)
    elif defect == 'negative_pcc':
        set_metric(report, 'candidate', 'PCC', -.1)
        set_metric(report, 'baseline', 'PCC', -.2)
    elif defect == 'equal_macro_auc':
        set_metric(report, 'candidate', 'Gain_AUC', .60)
        set_metric(report, 'candidate', 'Loss_AUC', .62)
    elif defect == 'auc_regression':
        set_metric(report, 'candidate', 'Gain_AUC', .59)
        set_metric(report, 'candidate', 'Loss_AUC', .9)
    elif defect == 'below_chance':
        for method, value in [('candidate', .49), ('baseline', .4)]:
            set_metric(report, method, 'Gain_AUC', value)
            set_metric(report, method, 'Loss_AUC', value)
    elif defect == 'null_metric':
        set_metric(report, 'candidate', 'PCC', None)
    elif defect == 'duplicate_metric':
        report['metrics'].append(deepcopy(report['metrics'][0]))
    elif defect == 'wrong_level':
        report['metrics'][0]['Level'] = 'unexpected'
    elif defect == 'extra_method':
        report['metrics'].append({'Method': 'easy_baseline', 'Metric': 'PCC', 'Value': 0, 'Level': 'CN_Profile'})
    elif defect == 'missing_method':
        report['metrics'] = [r for r in report['metrics'] if r['Method'] == 'candidate']
    elif defect == 'coverage_loss':
        report['method_bins']['candidate'] = 709
    elif defect == 'same_count_different_bins':
        domain['shared_bins_sha256'] = 'b' * 64
    elif defect == 'bin_count_lie':
        domain['shared_bin_count'] = 699
    elif defect == 'gene_loss':
        report['profiles']['candidate']['genes_retained'] = 899
    elif defect == 'call_loss':
        domain['candidate_profile_call_coverage'] = .979
    elif defect == 'changed_input':
        report['profiles']['candidate']['observation_manifest_sha256'] = 'changed'
    elif defect == 'inconsistent_fraction':
        report['common_truth_coverage'] = .99
    elif defect == 'partial':
        report['status'] = 'partial'
    elif defect == 'not_dna':
        report['truth']['kind'] = 'rna_consensus'
    else:
        set_metric(report, 'candidate', 'PCC', float('inf'))
    result = assess_real(report, 'candidate', 'baseline', domain_evidence=domain)
    assert not result['qualified'], result


def test_real_oracle_f1_does_not_replace_primary_metrics():
    report, domain = real_fixture()
    report['metrics'].append({'Method': 'candidate', 'Metric': 'Max_Macro_F1', 'Value': 1, 'Level': 'CN_Profile'})
    set_metric(report, 'candidate', 'PCC', -.1)
    assert not assess_real(report, 'candidate', 'baseline', domain_evidence=domain)['qualified']


def test_real_supports_preregistered_stricter_margin():
    report, domain = real_fixture()
    assert not assess_real(report, 'candidate', 'baseline', {'real_pcc_improvement_min': .2}, domain_evidence=domain)['qualified']
