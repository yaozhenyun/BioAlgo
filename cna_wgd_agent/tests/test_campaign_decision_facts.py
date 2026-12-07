from copy import deepcopy
import hashlib
import json

import pytest

from bioalgo.campaign_decision_facts import decision_facts, diagnostic_source_index
from bioalgo.campaign_evidence import paired_comparison
from bioalgo.campaign_evidence import mechanism_diagnostics
from bioalgo.copykat_protocol import frozen_policy


def evidence(candidate_id, value, *, parent_id=None, auc=.7026685457342119):
    metrics = {method: {metric: {'mean': v, 'defined': int(v is not None), 'planned': 1}
                       for metric, v in {'PCC': value if method == 'candidate' else .4721,
                                         'Macro_AUC': auc if method == 'candidate' else .7}.items()}
               for method in ('candidate', 'CopyKAT')}
    return {'measurement_identity': {'candidate_id': candidate_id, 'parent_id': parent_id,
                                     'code_sha256': ('a' if candidate_id == 'seed' else 'b') * 64},
            'gates': {'qualified': False, 'checks': {'coverage': True}, 'policy': frozen_policy(),
                      'per_seed': {'206003': {'checks': {'empirical_nb_Macro_AUC': False},
                          'simulation_improvements': {'empirical_nb_Macro_AUC': .0026685457342119517}}}},
            'development_by_seed': {'206003': [{'family': 'empirical_nb', 'scenario': 'low_depth',
                                               'metrics': metrics, 'coverage': [1.0]}]},
            'real_public_selection': {'status': 'completed', 'candidate': {'PCC': .23},
                                     'CopyKAT': {'PCC': .13},
                                     'execution_summary': {'max_rss_kib': 6292012}},
            'analyst_interpretation': {'text': 'FALSE: 206003 passes; RSS 6291201; arrays bit identical'}}


def pair(parent, current):
    return paired_comparison({'id': 'seed', 'code': {'sha256': 'a' * 64}}, parent,
                             current['measurement_identity']['candidate_id'], current,
                             current_code_sha256=current['measurement_identity']['code_sha256'])


def test_facts_keep_metric_roles_exact_and_ignore_analyst_claims():
    parent, child = evidence('seed', .171), evidence('r1', .164, parent_id='seed')
    result = decision_facts(child, pair(parent, child))
    metric = result['cases'][0]['metrics']['PCC']
    assert metric['candidate']['value'] == .164
    assert metric['parent'] == .171
    assert metric['CopyKAT']['value'] == .4721
    assert metric['delta_to_parent'] == .164 - .171
    assert metric['delta_to_CopyKAT'] == .164 - .4721
    gate = result['per_seed']['206003']['simulation']['empirical_nb_Macro_AUC']
    assert gate['passed'] is False
    assert gate['required_delta'] == .005
    assert gate['margin_to_required_delta'] < 0
    assert result['real']['resource_report']['max_rss_kib'] == 6292012
    assert 'FALSE' not in json.dumps(result)
    assert result['largest_PCC_regressions_from_parent'][0]['case_id'] == '206003/empirical_nb/low_depth'


def test_equal_metrics_never_become_zero_activations_or_array_identity():
    parent, child = evidence('seed', .2), evidence('r1', .2, parent_id='seed')
    result = decision_facts(child, pair(parent, child))
    assert result['paired_PCC_Macro_AUC_counts']['equal'] == 2
    assert 'Equal aggregate scores do not establish identical prediction arrays or zero branch activations.' in result['interpretation_limits']
    assert 'identical_arrays' not in result and 'selected' not in json.dumps(result)


@pytest.mark.parametrize('field', ['current_id', 'current_code_sha256', 'parent_id'])
def test_another_candidates_pair_is_rejected(field):
    parent, child = evidence('seed', .2), evidence('r1', .3, parent_id='seed')
    comparison = pair(parent, child)
    comparison['identity'][field] = 'different'
    with pytest.raises(ValueError, match='identity'):
        decision_facts(child, comparison)


@pytest.mark.parametrize('part', ['current', 'delta'])
def test_corrupted_paired_values_are_not_promoted(part):
    parent, child = evidence('seed', .2), evidence('r1', .3, parent_id='seed')
    comparison = pair(parent, child)
    item = comparison['cases'][0]['metrics']['PCC']['candidate']
    if part == 'current':
        item['current']['value'] = .99
    else:
        item['delta'] = .99
    with pytest.raises(ValueError, match='disagrees'):
        decision_facts(child, comparison)


def test_missing_and_undefined_stay_null_not_zero_or_pass():
    child = evidence('r1', None)
    result = decision_facts(child)
    metric = result['cases'][0]['metrics']['PCC']
    assert metric['candidate'] == {'value': None, 'defined': 0, 'planned': 1}
    assert metric['delta_to_CopyKAT'] is None and metric['parent'] is None
    missing = result['per_seed']['206003']['simulation']['empirical_resample_PCC']
    assert missing['passed'] is None and missing['delta_to_CopyKAT'] is None
    assert result['paired_PCC_Macro_AUC_counts']['unpaired_or_undefined'] == 2
    assert result['cases'][0]['failed_worlds'] is None


@pytest.mark.parametrize('part', ['current', 'parent', 'delta'])
def test_corrupted_real_pair_is_rejected(part):
    parent, child = evidence('seed', .2), evidence('r1', .3, parent_id='seed')
    comparison = pair(parent, child)
    item = comparison['real']['metrics']['PCC']
    if part == 'delta':
        item['delta'] = .9
    else:
        item[part]['value'] = .99
    with pytest.raises(ValueError, match='Paired real'):
        decision_facts(child, comparison)


def test_missing_real_comparison_is_not_a_paired_improvement():
    parent, child = evidence('seed', .2), evidence('r1', .3, parent_id='seed')
    comparison = pair(parent, child)
    comparison['real']['metrics']['PCC']['status'] = 'not_measured_or_undefined'
    assert decision_facts(child, comparison)['real']['metrics']['PCC']['delta_to_parent'] is None


def test_duplicate_cases_rejected_and_private_unrecognized_fields_excluded():
    child = evidence('r1', .2)
    row = child['development_by_seed']['206003'][0]
    row['raw_patient_matrix'] = ['SECRET']
    row['metrics']['candidate']['patient'] = ['SECRET']
    row['mechanism_diagnostics'] = [{'raw': 'SECRET'}]
    assert 'SECRET' not in json.dumps(decision_facts(child))
    child['development_by_seed']['206003'].append(deepcopy(row))
    with pytest.raises(ValueError, match='Duplicate'):
        decision_facts(child)


def test_diagnostic_index_exposes_misnamed_fstring_scalar_without_execution():
    source = '''
raise RuntimeError("must not execute")
def transform(ramp, selected):
    diagnostic = {"ramp_mean_selected": float(ramp[selected].mean())}
    print('[bioalgo-diagnostic] {"stage":"branch_coverage",'
          f'"reference_depth":{diagnostic["ramp_mean_selected"]:.5f}' + '}')
'''
    result = diagnostic_source_index(source)
    assert result['source_sha256'] == hashlib.sha256(source.encode()).hexdigest()
    assert result['semantics_verified'] is False
    assert len(result['emissions']) == 1
    assert 'reference_depth' in result['emissions'][0]['source']
    assert result['definitions'][0]['key'] == 'ramp_mean_selected'
    assert result['definitions'][0]['source'] == 'float(ramp[selected].mean())'
    assert result['definitions'][0]['line_start'] == 4


def test_index_does_not_resolve_ambiguous_keys_or_invent_diagnostics():
    source = '''
def a():
    values = {"weight": 1.0}
    print('[bioalgo-diagnostic]', values['weight'])
def b():
    values = {"weight": 2.0}
'''
    result = diagnostic_source_index(source)
    assert len(result['definitions']) == 2
    assert result['semantics_verified'] is False
    assert diagnostic_source_index('def broken(:')['status'] == 'invalid_syntax'
    assert diagnostic_source_index('x = 1')['emissions'] == []


def test_index_covers_supported_legacy_weights_and_marks_scope_partial():
    source = '''
def smooth():
    diag = {"weight": 0.8}
    print(f"[candidate] smoothing: mean_weight_on_own_value={diag['weight']}")
'''
    result = diagnostic_source_index(source)
    assert len(result['emissions']) == 1
    assert result['definitions'][0]['key'] == 'weight'
    assert result['status'] == 'partial_static_index'
    assert 'Potential' in result['limitations']


def test_intervention_zero_is_explicit_self_report_not_missing(tmp_path):
    log = tmp_path / 'safe.log'
    record = {'stage': 'intervention', 'selected': 0, 'eligible': 400, 'changed': 0,
              'statistic_min': 1.0, 'statistic_median': 1.0, 'statistic_max': 1.0,
              'threshold': 1.5, 'mean_absolute_change': 0.0}
    log.write_text('[bioalgo-diagnostic] ' + json.dumps(record))
    result = mechanism_diagnostics({'job': {'log_path': str(log)}})
    assert result['status'] == 'observed'
    assert result['provenance'] == 'candidate_self_reported'
    assert result['stages'] == [record]


@pytest.mark.parametrize('update', [{'changed': 401}, {'changed': -1},
                                    {'statistic_median': ['SECRET']},
                                    {'statistic_median': float('nan')}])
def test_intervention_diagnostics_do_not_relax_scalar_boundary(tmp_path, update):
    log = tmp_path / 'safe.log'
    record = {'stage': 'intervention', 'selected': 0, 'eligible': 400, **update}
    log.write_text('[bioalgo-diagnostic] ' + json.dumps(record))
    result = mechanism_diagnostics({'job': {'log_path': str(log)}})
    assert result['status'] == 'missing'
    assert result['rejected_records'] == 1
    assert 'SECRET' not in json.dumps(result)
