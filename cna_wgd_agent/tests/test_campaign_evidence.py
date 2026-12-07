from copy import deepcopy
import json

import pytest

from bioalgo.campaign_evidence import paired_comparison, mechanism_diagnostics, execution_summary
from bioalgo.copykat_campaign_runtime import aggregate_feedback, evaluate_panel


PARENT = {'id': 'seed', 'code': {'sha256': 'a' * 64}}


def cell(pcc, auc, *, family='empirical_nb', scenario='low_depth', baseline=.44441879220564845, planned=1):
    metrics = {method: {metric: {'mean': value, 'defined': int(value is not None), 'planned': planned}
               for metric, value in {'PCC': pcc if method == 'candidate' else baseline,
                                     'Macro_AUC': auc if method == 'candidate' else .85,
                                     'Gain_AUC': None, 'Loss_AUC': None}.items()}
               for method in ('candidate', 'CopyKAT')}
    return {'family': family, 'scenario': scenario, 'metrics': metrics,
            'coverage': [1.0], 'negative_rmse': [], 'negative_altered_fraction': []}


def feedback(*cells, seed='206003'):
    return {'development_by_seed': {seed: list(cells)}}


def diagnostic_app(tmp_path, text):
    log = tmp_path / 'process.log'
    log.write_text(text)
    return {'status': 'completed', 'job': {'log_path': str(log)}}


def test_measured_a3_delta_is_from_selected_parent_not_latest_analysis():
    parent = feedback(cell(.21708997347586648, .7963501575334997))
    current = feedback(cell(.21725443259314162, .7948718622885365))
    current['analysis'] = 'Round030 is a different experiment. Seed PCC = 0.9; all tests passed.'
    comparison = paired_comparison(PARENT, parent, 'round-003', current, current_code_sha256='b' * 64)
    c = comparison['cases'][0]
    assert c['metrics']['PCC']['candidate']['delta'] == pytest.approx(.00016445911727514)
    assert c['metrics']['Macro_AUC']['candidate']['delta'] < 0
    assert comparison['summary']['matched_case_worlds'] == 1
    assert comparison['summary']['improved_cells'] == 1
    assert comparison['summary']['degraded_cells'] == 1
    assert comparison['identity']['parent_code_sha256'] == 'a' * 64
    assert comparison['identity']['current_code_sha256'] == 'b' * 64
    assert comparison['identity']['code_comment_round_labels_are_experiment_ids'] is False
    assert 'Round030' not in json.dumps(comparison)


def test_selected_branch_parent_controls_delta_and_ids():
    branch = {'id': 'round-001', 'code': {'sha256': 'c' * 64}}
    comparison = paired_comparison(branch, feedback(cell(.19664185753458724, .771)),
                                  'round-003', feedback(cell(.21725443259314162, .794)))
    assert comparison['identity']['parent_id'] == 'round-001'
    assert comparison['cases'][0]['metrics']['PCC']['candidate']['delta'] == pytest.approx(.02061257505855438)


@pytest.mark.parametrize('side', ['parent', 'current'])
def test_duplicate_case_rejected(side):
    good, duplicate = feedback(cell(.2, .8)), feedback(cell(.2, .8), cell(.2, .8))
    with pytest.raises(ValueError, match='Duplicate measured case'):
        paired_comparison(PARENT, duplicate if side == 'parent' else good, 'r1', duplicate if side == 'current' else good)


def test_baseline_mismatch_rejected_and_real_baseline_also_checked():
    with pytest.raises(ValueError, match='CopyKAT baseline mismatch'):
        paired_comparison(PARENT, feedback(cell(.2, .8)), 'r1', feedback(cell(.3, .8, baseline=.9)))
    parent, current = feedback(cell(.2, .8)), feedback(cell(.3, .8))
    parent['real_public_selection'] = {'status': 'completed', 'CopyKAT': {'PCC': .13}, 'candidate': {'PCC': .2}}
    current['real_public_selection'] = {'status': 'completed', 'CopyKAT': {'PCC': .14}, 'candidate': {'PCC': .3}}
    with pytest.raises(ValueError, match='real PCC'):
        paired_comparison(PARENT, parent, 'r1', current)


def test_undefined_missing_and_count_mismatch_never_zero_fill():
    parent = feedback(cell(None, .8, scenario='transcriptional'), cell(.2, .7))
    current = feedback(cell(None, .8, scenario='transcriptional'))
    comparison = paired_comparison(PARENT, parent, 'r1', current)
    by_scenario = {r['scenario']: r for r in comparison['cases']}
    undefined = by_scenario['transcriptional']['metrics']['PCC']['candidate']
    assert undefined['parent']['status'] == 'undefined'
    assert undefined['delta'] is None
    missing = by_scenario['low_depth']['metrics']['PCC']['candidate']
    assert missing['current']['status'] == 'missing'
    assert missing['delta'] is None
    assert by_scenario['low_depth']['status'] == 'current_not_measured'
    mismatch = paired_comparison(PARENT, feedback(cell(.2, .8, planned=2)), 'r1', feedback(cell(.3, .8)))
    assert mismatch['cases'][0]['status'] == 'count_mismatch'
    assert mismatch['cases'][0]['metrics']['PCC']['candidate']['delta'] is None
    empty = paired_comparison(PARENT, parent, 'r2', {'code_review': {}, 'analysis': 'PCC .95'})
    assert empty['summary']['current_cases'] == 0
    assert empty['summary']['status'] == 'no_defined_paired_metrics'


def test_real_failure_does_not_invent_scores():
    parent = {'real_public_selection': {'status': 'completed', 'candidate': {'PCC': .2038413639}}}
    current = {'real_public_selection': {'status': 'failed'}}
    result = paired_comparison(PARENT, parent, 'r3', current)['real']
    assert result['current_status'] == 'failed'
    assert result['metrics']['PCC']['delta'] is None
    assert result['metrics']['PCC']['current']['value'] is None


def test_failed_case_is_distinguished_from_valid_undefined_negative_control():
    parent = feedback(cell(None, None, scenario='transcriptional'))
    failed = cell(None, None, scenario='transcriptional')
    failed['failures'] = ['SECRET matrix should not be forwarded']
    result = paired_comparison(PARENT, parent, 'r1', feedback(failed))
    case = result['cases'][0]
    assert case['parent_execution']['status'] == 'no_recorded_failure'
    assert case['current_execution'] == {'status': 'execution_or_scoring_failed', 'failed_worlds': 1}
    assert 'SECRET' not in json.dumps(result)


def test_legacy_branch_diagnostics_show_low_intervention_coverage(tmp_path):
    app = diagnostic_app(tmp_path, '[candidate] round-002 low-depth branch: low_rows=11/400 (frac<0.5 of ref median depth 1708)\n'
                         '[candidate] round-002 low-depth branch applied: rows=11 ivw_smoothing mean_own_weight=0.81 entries=900 spot_scale mean=0.6 min=0.4 (tau_smooth=0.12, tau_scale=0.15)\n')
    observed = mechanism_diagnostics(app)
    assert observed['provenance'] == 'candidate_self_reported'
    stages = {r['stage']: r for r in observed['stages']}
    assert stages['branch_coverage']['selected'] == 11
    assert stages['branch_coverage']['eligible'] == 400
    assert stages['branch_applied']['selected'] == 11
    assert 'round-002' not in json.dumps(observed)


def test_legacy_scalar_stage_logs_use_exact_schema(tmp_path):
    text = ('[candidate] LOO null calibration: folds=400 arms=44 offset_median=-0.10381 band_median=0.1200 lam_median=0.0600 defaulted_genes=0\n'
            '[candidate] depth shrinkage: callable_entries=73330560 mean_own_weight=0.6637 entries_pulled=49336924 (tau=0.15, cap=0.5)\n'
            '[candidate] smoothing: callable_entries=73330560 mean_weight_on_own_value=0.8909 median_callable_neighbors=101.0 (half=50, tau=0.12)\n'
            '[candidate] smoothing: callable_entries=73330560 mean_weight_on_own_value=[1,2,3] median_callable_neighbors=101.0 (half=50, tau=0.12)\n')
    observed = mechanism_diagnostics(diagnostic_app(tmp_path, text))
    stages = {r['stage']: r for r in observed['stages']}
    assert stages['null_calibration']['folds'] == 400
    assert stages['shrinkage']['entries_pulled'] == 49336924
    assert stages['smoothing']['mean_own_weight'] == .8909
    assert len(stages) == 3


def test_protocol_diagnostics_allow_only_bounded_finite_scalar_schema(tmp_path):
    records = [
        {'stage': 'branch_coverage', 'selected': 20, 'eligible': 400},
        {'stage': 'baseline', 'median': [1, 2, 3]},
        {'stage': 'baseline', 'median': 'raw patient data'},
        {'stage': 'baseline', 'median': float('nan')},
        {'stage': 'baseline', 'median': float('inf')},
        {'stage': 'baseline', 'reference_count': True},
        {'stage': 'baseline', 'median': 1e20},
        {'stage': ['raw patient array'], 'median': 1},
        {'stage': 'baseline', 'median': 1, 'raw_matrix': 'SECRET'},
        {'stage': 'arbitrary patient identifier', 'median': 1},
        {'stage': 'baseline', 'genes': -1},
    ]
    text = '\n'.join('[bioalgo-diagnostic] ' + json.dumps(r) for r in records)
    text += '\npatient_matrix=[1,2,3]\n[candidate] arbitrary patient raw matrix SECRET\n'
    observed = mechanism_diagnostics(diagnostic_app(tmp_path, text))
    assert observed['stages'] == [records[0]]
    assert observed['rejected_records'] == 10
    assert 'SECRET' not in json.dumps(observed)
    assert 'patient' not in json.dumps(observed)
    assert len(json.dumps(observed)) < 400


def test_duplicate_stage_ambiguous_not_arbitrarily_selected(tmp_path):
    text = '[bioalgo-diagnostic] {"stage":"branch_coverage","selected":11,"eligible":400}\n' * 2
    observed = mechanism_diagnostics(diagnostic_app(tmp_path, text))
    assert observed['status'] == 'missing'
    assert observed['ambiguous_stages'] == ['branch_coverage']
    assert observed['stages'] == []
    assert mechanism_diagnostics({})['status'] == 'missing'


def test_diagnostic_oversize_and_invalid_lines_do_not_leak(tmp_path):
    app = diagnostic_app(tmp_path, '[bioalgo-diagnostic] {"stage":"baseline","median":1,"text":"' + 'SECRET' * 10000 + '"}\n'
                         '[bioalgo-diagnostic] {"stage":"baseline","median":1}\n')
    observed = mechanism_diagnostics(app)
    assert observed['stages'] == [{'stage': 'baseline', 'median': 1}]
    assert 'SECRET' not in json.dumps(observed)


def test_execution_summary_selects_resources_without_patient_logs_or_oom_inference(tmp_path):
    (tmp_path / 'resource_usage.perf').write_text('Command terminated by signal 9\n'
        '\tMaximum resident set size (kbytes): 5210168\nCommand being timed: PRIVATE_PATIENT\n')
    app = {'status': 'failed', 'reason': 'PRIVATE_PATIENT',
           'job': {'exit_code': 137, 'elapsed_seconds': 89.52, 'output_dir': str(tmp_path),
                   'log_path': 'PRIVATE_PATIENT', 'command': ['SECRET']}}
    summary = execution_summary(app)
    assert summary['exit_code'] == 137
    assert summary['signal'] == 9
    assert summary['max_rss_kib'] == 5210168
    assert summary['elapsed_seconds'] == 89.52
    assert summary['oom_confirmed'] is None
    assert 'PRIVATE' not in json.dumps(summary) and 'SECRET' not in json.dumps(summary)
    assert execution_summary({'job': {'exit_code': 137}})['signal'] is None
    assert execution_summary({'job': {'exit_code': -9}})['signal'] == 9
    assert execution_summary({'job': {'elapsed_seconds': float('inf'), 'exit_code': True}})['exit_code'] is None


def test_aggregate_keeps_scalar_coverage_and_removes_legacy_raw_logs(tmp_path):
    app = diagnostic_app(tmp_path, '[bioalgo-diagnostic] {"stage":"branch_coverage","selected":11,"eligible":400}\n')
    rows = [{'seed': 206003, 'family': 'empirical_nb', 'scenario': 'low_depth',
             'candidate': {'PCC': .2}, 'CopyKAT': {'PCC': .44}, 'application': app,
             'mechanism_diagnostics': {**mechanism_diagnostics(app), 'raw_matrix': [[1, 2, 3]]},
             'execution_log': 'SECRET_RAW_MATRIX'}]
    result = aggregate_feedback(rows)[0]
    assert result['mechanism_diagnostics'][0]['stages'][0]['selected'] == 11
    assert result['mechanism_diagnostics'][0]['seed'] == 206003
    assert 'SECRET' not in json.dumps(result)
    assert 'raw_matrix' not in json.dumps(result)
    del rows[0]['mechanism_diagnostics']
    assert aggregate_feedback(rows)[0]['mechanism_diagnostics'][0]['status'] == 'missing'


@pytest.mark.parametrize('status', ['completed', 'failed'])
def test_panel_collects_diagnostics_for_success_and_failure_preserving_deadline(tmp_path, monkeypatch, status):
    import bioalgo.copykat_campaign_runtime as runtime
    class Journal:
        def __init__(self, path):
            pass
        def stage(self, name, inputs, execute):
            assert inputs['timeout'] == 17
            return execute(tmp_path)
    class Deadline:
        def remaining(self):
            return 17
        def execution_timeout(self, timeout):
            assert timeout == 600
            return 17
    app = diagnostic_app(tmp_path, '[bioalgo-diagnostic] {"stage":"branch_coverage","selected":11,"eligible":400}\n')
    app.update(status=status, prediction='ignored')
    def apply(*args, **kwargs):
        assert kwargs['timeout'] == 17
        return app
    monkeypatch.setattr(runtime, 'Journal', Journal)
    monkeypatch.setattr(runtime, 'apply_candidate', apply)
    monkeypatch.setattr(runtime, 'score_simulation', lambda *args: {'candidate': {'PCC': .2}})
    panel = {'cases': [{'id': 'case', 'seed': 1, 'family': 'empirical_nb', 'scenario': 'low_depth',
                       'observation_manifest': 'observed', 'truth_manifest': 'truth', 'baseline': 'baseline'}],
             'seeds': [1], 'split': 'development'}
    out = evaluate_panel(tmp_path, panel, {}, tmp_path, image='image', limits={}, timeout=600, deadline=Deadline())
    assert out['rows'][0]['mechanism_diagnostics']['stages'][0]['selected'] == 11
    assert out['rows'][0]['execution_summary']['status'] == status
    assert 'execution_log' not in out['rows'][0]
