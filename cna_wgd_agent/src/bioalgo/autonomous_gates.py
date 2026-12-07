"""Deterministic qualification gates, independent of model judgements.

These functions consume host-verified evidence. The orchestrator is responsible
for frozen hashes, sandbox receipts and recomputing metrics from raw predictions.
A completed process, an oracle threshold sweep, or a partial successful subset
cannot qualify a candidate. P6 is one bulk-DNA comparison, not patient validation.
"""
from __future__ import annotations

from collections import Counter
import math
from statistics import mean


DEFAULT_SCENARIOS = (
    'no_cna', 'cna', 'wgd', 'low_depth', 'mixed', 'transcriptional',
    'reference_contamination',
)
ALTERED_SCENARIOS = frozenset({
    'cna', 'wgd', 'low_depth', 'mixed', 'reference_contamination',
})
DEFAULT_POLICY = {
    'simulation_mean_coverage_min': .95,
    'simulation_world_coverage_min': .80,
    'simulation_rmse_ratio_max': .90,
    'simulation_strong_rmse_ratio_max': 1.,
    'simulation_f1_margin_min': 0.,
    'simulation_strong_f1_margin_min': 0.,
    'real_pcc_improvement_min': 0.,
    'real_macro_auc_improvement_min': 0.,
    'real_macro_auc_floor': .50,
    'real_auc_component_margin_min': 0.,
}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _count(value, *, positive=False):
    return isinstance(value, int) and not isinstance(value, bool) and value >= (1 if positive else 0)


def validate_policy(overrides=None):
    """Return a new complete policy; overrides may tighten, never weaken gates.

    Persist this returned object before candidate generation. Strict real-data
    improvements use ``>`` even when the configured minimum delta is zero.
    """
    overrides = {} if overrides is None else overrides
    if not isinstance(overrides, dict) or set(overrides) - set(DEFAULT_POLICY):
        raise ValueError('Unknown qualification policy fields')
    policy = DEFAULT_POLICY | overrides
    for key, value in policy.items():
        if not _finite(value) or not 0 <= value <= 1:
            raise ValueError('Policy values must be finite numbers between zero and one: ' + key)
        if key.endswith('_max'):
            if value <= 0 or value > DEFAULT_POLICY[key]:
                raise ValueError('Policy cannot weaken maximum gate: ' + key)
        elif value < DEFAULT_POLICY[key]:
            raise ValueError('Policy cannot weaken minimum gate: ' + key)
    return policy


def _assessment(checks, *, errors, **evidence):
    passed = bool(checks) and all(value is True for value in checks.values()) and not errors
    return {'status': 'passed' if passed else 'failed', 'qualified': passed,
            'checks': checks, 'errors': errors, **evidence}


def assess_simulation(rows, candidate_id, seeds, scenarios, policy=None,
                      baseline_id='rna-reference', strong_baseline_id='pooled-v4-1'):
    """Assess every planned method/seed/scenario row, including failures.

    RMSE and coverage average over worlds, not pooled matrix entries. Gain/loss
    F1 averages only over the five CNA-containing scenarios. The no-CNA and
    transcription-only false signals are reported separately. This preserves
    the earlier acceptance definitions while adding the stronger frozen method.
    """
    policy = validate_policy(policy)
    methods = [baseline_id, strong_baseline_id, candidate_id]
    if len(set(methods)) != 3 or any(not isinstance(m, str) or not m for m in methods):
        raise ValueError('Three distinct named methods are required')
    seeds, scenarios = list(seeds), list(scenarios)
    if (not seeds or any(not _count(s) for s in seeds) or len(set(seeds)) != len(seeds)
            or len(set(scenarios)) != len(scenarios) or set(scenarios) != set(DEFAULT_SCENARIOS)):
        raise ValueError('Unique nonnegative seeds and exactly the seven frozen scenarios are required')
    expected = {(m, s, q) for m in methods for s in seeds for q in scenarios}
    errors, keys = [], []
    if not isinstance(rows, list):
        rows = []
        errors.append('Simulation rows must be a list')
    for row in rows:
        if not isinstance(row, dict):
            errors.append('Malformed simulation row')
            continue
        key = (row.get('candidate'), row.get('seed'), row.get('scenario'))
        if (not isinstance(key[0], str) or not _count(key[1]) or not isinstance(key[2], str)):
            errors.append('Malformed method/seed/scenario identity')
        else:
            keys.append(key)
    counts = Counter(keys)
    missing, unexpected = sorted(expected - set(keys)), sorted(set(keys) - expected)
    duplicates = sorted(k for k, count in counts.items() if count != 1)
    checks = {'complete_planned_panel': not missing and not unexpected and not duplicates and len(keys) == len(rows),
              'no_execution_failures': bool(rows) and all(isinstance(r, dict) and 'failure' in r and r['failure'] is None for r in rows)}
    index = {key: row for key, row in zip(keys, rows)} if len(keys) == len(rows) else {}
    metric_errors = []
    for key in expected:
        row = index.get(key)
        if not row:
            continue
        e1 = row.get('E1')
        if not isinstance(e1, dict):
            metric_errors.append(str(key) + ': missing E1')
            continue
        metrics = ['rmse', 'coverage'] + (['gain_f1', 'loss_f1'] if key[2] in ALTERED_SCENARIOS else [])
        for metric in metrics:
            v = e1.get(metric)
            if not _finite(v) or v < 0 or (metric != 'rmse' and v > 1):
                metric_errors.append(str(key) + ': undefined or invalid ' + metric)
        eligible, called = e1.get('n_eligible'), e1.get('n_callable')
        if (not _count(eligible, positive=True) or not _count(called) or called > eligible
                or not _finite(e1.get('coverage'))
                or not math.isclose(e1['coverage'], called / eligible, rel_tol=0, abs_tol=1e-12)):
            metric_errors.append(str(key) + ': invalid full eligible/callable denominator')
    for seed in seeds:
        for scenario in scenarios:
            denominator = []
            for method in methods:
                e1 = index.get((method, seed, scenario), {}).get('E1')
                denominator.append(e1.get('n_eligible') if isinstance(e1, dict) else None)
            if len(set(str(d) for d in denominator)) != 1:
                metric_errors.append(f'{seed}/{scenario}: method eligibility denominators differ')
    errors.extend(metric_errors)
    checks['metrics_and_denominators_valid'] = not metric_errors
    summary = {}
    valid_panel = all(checks.values()) and not errors
    if valid_panel:
        for method in methods:
            selected = [index[(method, seed, scenario)]['E1'] for seed in seeds for scenario in scenarios]
            altered = [index[(method, seed, scenario)]['E1'] for seed in seeds for scenario in scenarios if scenario in ALTERED_SCENARIOS]
            summary[method] = {'worlds': len(selected), 'altered_worlds': len(altered),
                'rmse': mean(r['rmse'] for r in selected), 'mean_coverage': mean(r['coverage'] for r in selected),
                'minimum_world_coverage': min(r['coverage'] for r in selected),
                'gain_f1': mean(r['gain_f1'] for r in altered), 'loss_f1': mean(r['loss_f1'] for r in altered)}
    c, b, strong = [summary.get(method, {}) for method in (candidate_id, baseline_id, strong_baseline_id)]
    checks.update({
        'mean_coverage': valid_panel and c['mean_coverage'] >= policy['simulation_mean_coverage_min'],
        'minimum_world_coverage': valid_panel and c['minimum_world_coverage'] >= policy['simulation_world_coverage_min'],
        'rmse_reference_improvement': valid_panel and c['rmse'] <= b['rmse'] * policy['simulation_rmse_ratio_max'],
        'rmse_strong_baseline': valid_panel and c['rmse'] <= strong['rmse'] * policy['simulation_strong_rmse_ratio_max'],
        'gain_f1_reference': valid_panel and c['gain_f1'] >= b['gain_f1'] + policy['simulation_f1_margin_min'],
        'loss_f1_reference': valid_panel and c['loss_f1'] >= b['loss_f1'] + policy['simulation_f1_margin_min'],
        'gain_f1_strong_baseline': valid_panel and c['gain_f1'] >= strong['gain_f1'] + policy['simulation_strong_f1_margin_min'],
        'loss_f1_strong_baseline': valid_panel and c['loss_f1'] >= strong['loss_f1'] + policy['simulation_strong_f1_margin_min'],
    })
    by_scenario = []
    if valid_panel:
        for method in methods:
            for scenario in scenarios:
                selected = [index[(method, seed, scenario)]['E1'] for seed in seeds]
                record = {'candidate': method, 'scenario': scenario, 'worlds': len(selected)}
                for metric in ('rmse', 'coverage', 'gain_f1', 'loss_f1', 'predicted_events'):
                    values = [r.get(metric) for r in selected]
                    record[metric] = mean(values) if all(_finite(v) for v in values) else None
                by_scenario.append(record)
    return _assessment(checks, errors=errors, policy=policy, metrics=summary,
        planned_worlds_per_method=len(seeds) * len(scenarios), planned_rows=len(expected), observed_rows=len(rows),
        independent_seed_count=len(seeds), missing=missing, unexpected=unexpected, duplicates=duplicates,
        scenarios=by_scenario, denominator_policy='All planned worlds; all methods share eligible domains. CNA F1 excludes no-CNA/transcription-only worlds.',
        scope='Frozen within-generator relative-RNA qualification; no biological WGD or cross-patient claim')


def assess_real(report, candidate_id, baseline_id, policy=None, *, domain_evidence=None):
    """Compare two methods in one host-recomputed P6 CNA-profile report.

    ``domain_evidence`` is host-generated from the raw baseline-only mapping and
    shared mapping. It must bind the exact same bin IDs, not merely bin counts.
    Profile call coverage is the total called/eligible ratio on baseline genes.
    Never let the candidate or model fill this evidence object.
    """
    policy = validate_policy(policy)
    if candidate_id == baseline_id:
        raise ValueError('Candidate and baseline must differ')
    report = report if isinstance(report, dict) else {}
    domain = domain_evidence if isinstance(domain_evidence, dict) else {}
    errors, extracted = [], {}
    metrics = report.get('metrics', [])
    metrics = metrics if isinstance(metrics, list) else []
    methods = {row.get('Method') for row in metrics if isinstance(row, dict) and isinstance(row.get('Method'), str)}
    for method in (candidate_id, baseline_id):
        extracted[method] = {}
        for metric in ('PCC', 'Gain_AUC', 'Loss_AUC'):
            matches = [row.get('Value') for row in metrics if isinstance(row, dict) and row.get('Method') == method and row.get('Metric') == metric and row.get('Level') == 'CN_Profile']
            if len(matches) != 1 or not _finite(matches[0]) or not (-1 <= matches[0] <= 1 if metric == 'PCC' else 0 <= matches[0] <= 1):
                errors.append(f'{method}/{metric}: missing, duplicate or invalid metric')
            else:
                extracted[method][metric] = matches[0]
        if len(extracted[method]) == 3:
            extracted[method]['Macro_AUC'] = (extracted[method]['Gain_AUC'] + extracted[method]['Loss_AUC']) / 2
    valid_metrics = not errors
    truth_bins, shared = report.get('truth_bins'), report.get('common_bins')
    counts_valid = (_count(truth_bins, positive=True) and _count(shared, positive=True) and shared >= 2 and shared <= truth_bins
                    and _finite(report.get('common_truth_coverage'))
                    and math.isclose(report['common_truth_coverage'], shared / truth_bins, rel_tol=0, abs_tol=1e-12))
    base_hash, shared_hash = domain.get('baseline_bins_sha256'), domain.get('shared_bins_sha256')
    digest_valid = isinstance(base_hash, str) and len(base_hash) == 64 and all(c in '0123456789abcdef' for c in base_hash)
    exact_domain = (digest_valid and base_hash == shared_hash and domain.get('candidate_covers_baseline_domain') is True
                    and _count(domain.get('baseline_bin_count'), positive=True)
                    and domain.get('baseline_bin_count') == domain.get('shared_bin_count') == shared)
    bc, cc = domain.get('baseline_profile_call_coverage'), domain.get('candidate_profile_call_coverage')
    call_coverage = all(_finite(v) and 0 < v <= 1 for v in (bc, cc)) and cc >= bc
    bin_counts = report.get('method_bins', {})
    bin_counts = bin_counts if isinstance(bin_counts, dict) else {}
    profiles = report.get('profiles', {})
    profiles = profiles if isinstance(profiles, dict) else {}
    cp, bp = (profiles.get(candidate_id, {}), profiles.get(baseline_id, {}))
    profile_same = (isinstance(cp, dict) and isinstance(bp, dict) and all(
        key in cp and key in bp and cp[key] == bp[key] for key in (
            'dataset_id', 'patient_id', 'section_id', 'genome_build', 'observation_manifest_sha256',
            'minimum_call_fraction', 'spots_eligible', 'genes_total')))
    profile_same = (profile_same and _count(cp.get('spots_eligible'), positive=True)
                    and _finite(cp.get('minimum_call_fraction')) and 0 < cp['minimum_call_fraction'] <= 1)
    profile_coverage = (profile_same and _count(cp.get('genes_retained'), positive=True)
        and _count(bp.get('genes_retained'), positive=True) and _count(cp.get('genes_total'), positive=True)
        and cp['genes_total'] >= cp['genes_retained'] >= bp['genes_retained'])
    c, b = extracted[candidate_id], extracted[baseline_id]
    checks = {
        'completed_cna_profile': report.get('status') == 'completed' and report.get('task') == 'cna_profile',
        'exact_two_method_panel': methods == {candidate_id, baseline_id} and set(profiles) == {candidate_id, baseline_id} and set(bin_counts) == {candidate_id, baseline_id},
        'matched_bulk_dna': isinstance(report.get('truth'), dict) and report['truth'].get('kind') == 'matched_bulk_dna',
        'metrics_valid': valid_metrics, 'denominators_valid': counts_valid,
        'fixed_baseline_bin_domain': bool(exact_domain),
        'profile_input_domain_equal': bool(profile_same),
        'gene_coverage_not_lower': bool(profile_coverage),
        'bin_coverage_not_lower': all(_count(bin_counts.get(m), positive=True) for m in (candidate_id, baseline_id)) and counts_valid and bin_counts.get(candidate_id, -1) >= bin_counts.get(baseline_id, 0) >= shared,
        'call_coverage_not_lower': bool(call_coverage),
        'pcc_positive': valid_metrics and c['PCC'] > 0,
        'pcc_improvement': valid_metrics and c['PCC'] - b['PCC'] > policy['real_pcc_improvement_min'],
        'gain_auc_not_lower': valid_metrics and c['Gain_AUC'] >= b['Gain_AUC'] + policy['real_auc_component_margin_min'],
        'loss_auc_not_lower': valid_metrics and c['Loss_AUC'] >= b['Loss_AUC'] + policy['real_auc_component_margin_min'],
        'macro_auc_above_floor': valid_metrics and c['Macro_AUC'] > policy['real_macro_auc_floor'],
        'macro_auc_improvement': valid_metrics and c['Macro_AUC'] - b['Macro_AUC'] > policy['real_macro_auc_improvement_min'],
    }
    return _assessment(checks, errors=errors, policy=policy, metrics=extracted,
        common_bins=shared, truth_bins=truth_bins, domain_evidence=domain,
        threshold_policy='PCC and AUC gates require no fitted DNA threshold. Oracle Max_Macro_F1 is reporting-only.',
        scope='Single patient matched bulk-DNA comparison. If fed to development, P6 is development-real forever; no held-out-patient or historical WGD claim.')
