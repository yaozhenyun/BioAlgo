"""Four-patient qualification and versioned real-data policies.

This version keeps historical P2/P6 gates intact. Sections are repeated samples,
and real-patient reuse is development evidence, never unseen-patient validation.
"""
from copy import deepcopy
import math

from .copykat_multimodal import POLICY as V2_POLICY
from .copykat_protocol import assess_campaign, _valid_metrics

VERSION = 'copykat-four-patient-multimodal-3'
SEARCH_MERIT_VERSION = 'shared-patients-and-capabilities-once-v3'
PATIENTS = ('P2', 'P5', 'P6', 'P9')
RELATIVE_COPYKAT = 'copykat-relative-10-v1'
REAL_METRICS = ('PCC', 'Macro_AUC')
RELATIVE_GAIN = .10
_SUPPLEMENTAL_INTEGRITY = frozenset({
    'complete_regions', 'region_execution', 'fixed_domain', 'full_input_coverage',
    'defined_metrics', 'source_patient_membership', 'macro_auc_consistency', 'five_patients',
})
POLICY = {
    **deepcopy(V2_POLICY), 'version': VERSION, 'real_patients': list(PATIENTS),
    'real_section_counts': {'P2': 3, 'P5': 3, 'P6': 1, 'P9': 3},
    'real_patient_weighting': 'equal_patient_after_equal_section_profile_mean',
    'real_pcc_improvement': .02, 'real_macro_auc_improvement': .01,
    'real_mean_pcc_min': .40, 'real_mean_macro_auc_min': .65,
    'real_patient_pcc_min': 0., 'real_patient_macro_auc_min': .55,
    'real_patient_auc_component_min': .50,
    'real_patient_noninferiority_margin': .01,
    'real_auc_component_margin': .02,
    'real_joint_improved_patients_min': 3,
    'real_joint_patient_improvement_min': .005,
    'he_improved_patients_min': 2, 'he_patient_improvement_min': .002,
    'selection_truth_scope': 'P2/P5/P9 provisional bulk FACETS and P6 public matched bulk DNA; '
        'four equally weighted development patients, not independent patient validation or spot/absolute-copy/WGD truth',
    'prospective_criteria_source': 'docs/ACCEPTANCE_FOUR_PATIENTS_20261008.md',
}


def cohort_policy(acceptance=None):
    policy = deepcopy(POLICY)
    if acceptance is None:
        return policy
    if acceptance != RELATIVE_COPYKAT:
        raise ValueError('Unknown real data acceptance policy')
    for key in (
        'real_pcc_improvement', 'real_macro_auc_improvement', 'real_mean_pcc_min',
        'real_mean_macro_auc_min', 'real_patient_pcc_min', 'real_patient_macro_auc_min',
        'real_patient_auc_component_min', 'real_patient_noninferiority_margin',
        'real_auc_component_margin', 'real_joint_improved_patients_min',
        'real_joint_patient_improvement_min', 'he_improved_patients_min',
        'he_patient_improvement_min', 'he_mean_improvement_min', 'he_patient_noninferiority_margin',
    ):
        del policy[key]
    policy['real_data_acceptance'] = RELATIVE_COPYKAT
    policy['real_copykat_relative_gain'] = RELATIVE_GAIN
    policy['real_copykat_required_metrics'] = list(REAL_METRICS)
    policy['he_scoring'] = 'Paired ablation required and reported; numeric image gain is diagnostic.'
    policy['prospective_criteria_source'] = 'docs/REAL_DATA_COPYKAT_RELATIVE_20261125.md'
    return policy


def cohort_policy_from_config(config):
    acceptance = config.get('real_data_acceptance')
    if acceptance is not None and config.get('campaign_version') != VERSION:
        raise ValueError('Relative real-data acceptance requires the four-patient cohort')
    return cohort_policy(acceptance)


def _copykat_comparison(candidate, baseline):
    minimum = RELATIVE_GAIN * abs(baseline) if _finite(baseline) else None
    gain = candidate - baseline if _finite(candidate) and _finite(baseline) else None
    passed = gain is not None and gain > 0 and (
        gain >= minimum or math.isclose(gain, minimum, rel_tol=1e-12, abs_tol=0.0))
    return {'candidate': candidate, 'CopyKAT': baseline, 'delta': gain,
        'minimum_delta': minimum, 'passed': passed}


def supplemental_relative_policy():
    from .supplemental_copykat import POLICY as baseline_policy
    policy = deepcopy(baseline_policy)
    for key in tuple(policy):
        if key.startswith('mean_delta_') or key.endswith('_drop_max'):
            del policy[key]
    policy.update(version=RELATIVE_COPYKAT, real_copykat_relative_gain=RELATIVE_GAIN,
        real_copykat_required_metrics=list(REAL_METRICS),
        primary_four_patient_gates=RELATIVE_COPYKAT)
    return policy


def supplemental_relative_check_names():
    return _SUPPLEMENTAL_INTEGRITY | {f'mean_{metric}_relative_gain' for metric in REAL_METRICS}


def supplemental_relative_acceptance(result):
    from .supplemental_copykat import POLICY as baseline_policy
    if result.get('policy') != baseline_policy or not _SUPPLEMENTAL_INTEGRITY <= result['checks'].keys():
        raise ValueError('Supplemental CopyKAT scoring evidence is incomplete')
    patients = result['patient_metrics']
    comparisons = {
        metric: _copykat_comparison(
            _mean([patient['candidate'][metric] for patient in patients]),
            _mean([patient['CopyKAT'][metric] for patient in patients]))
        for metric in REAL_METRICS
    }
    integrity = {k: v for k, v in result['checks'].items() if k in _SUPPLEMENTAL_INTEGRITY}
    checks = {**integrity, **{f'mean_{key}_relative_gain': row['passed']
                            for key, row in comparisons.items()}}
    return {**result, 'checks': checks, 'passed': all(checks.values()),
        'policy': supplemental_relative_policy(), 'real_copykat_comparisons': comparisons}



def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _passes(value, minimum):
    return _finite(value) and value >= minimum - 1e-12


def _mean(values):
    return sum(values) / len(values) if values and all(_finite(v) for v in values) else None


def cohort_image_checks(ablation):
    ablation = ablation or {}
    patients = ablation.get('patients', {})
    complete = set(patients) == set(PATIENTS) and ablation.get('status') == 'completed'
    checks = {'real_he_complete_pairs': complete}
    deltas = {metric: [] for metric in ('PCC', 'Macro_AUC')}
    improved = 0
    for patient in PATIENTS:
        item = patients.get(patient, {})
        paired = (item.get('status') == 'completed' and item.get('paired_inputs_verified') is True
                  and item.get('morphology_kind') == 'actual_he')
        checks['real_he_' + patient + '_paired'] = paired
        differences = []
        for metric in deltas:
            a, b = item.get('with_he', {}).get(metric), item.get('without_he', {}).get(metric)
            delta = a - b if paired and _finite(a) and _finite(b) else None
            deltas[metric].append(delta)
            differences.append(delta)
            checks[f'real_he_{patient}_{metric}_noninferior'] = _passes(delta, -POLICY['he_patient_noninferiority_margin'])
        improved += any(_passes(delta, POLICY['he_patient_improvement_min']) for delta in differences)
    means = {metric: _mean(values) for metric, values in deltas.items()}
    checks['real_he_measured_gain'] = complete and any(_passes(value, POLICY['he_mean_improvement_min']) for value in means.values())
    checks['real_he_repeated_patient_gain'] = complete and improved >= POLICY['he_improved_patients_min']
    return checks, means, improved


def assess_cohort_campaign(rows, real, *, seeds, semantics_passed, policy=None):
    policy = cohort_policy() if policy is None else policy
    relative = policy == cohort_policy(RELATIVE_COPYKAT)
    if not relative and policy != POLICY:
        raise ValueError('Four-patient campaign policy changed from frozen contract')
    real = real or {}
    patients = real.get('patients', {})
    simulation = assess_campaign(rows, {}, seeds=seeds, semantics_passed=semantics_passed)
    checks = {key: value for key, value in simulation['checks'].items() if not key.startswith('real_')}
    checks['real_complete_patients'] = set(patients) == set(PATIENTS) and real.get('status') == 'completed'
    values = {metric: [] for metric in REAL_METRICS}
    baselines = {metric: [] for metric in values}
    deltas = {metric: [] for metric in values}
    joint_improved = 0
    for patient in PATIENTS:
        item = patients.get(patient, {})
        legacy = assess_campaign(rows, item, seeds=seeds, semantics_passed=semantics_passed)
        for suffix in ('execution', 'metric_consistency', 'fixed_domain', 'coverage'):
            checks[f'real_{patient}_{suffix}'] = legacy['checks']['real_' + suffix]
        improvements = {}
        for metric in ('PCC', 'Macro_AUC', 'Gain_AUC', 'Loss_AUC'):
            candidate, baseline = item.get('candidate', {}).get(metric), item.get('CopyKAT', {}).get(metric)
            delta = candidate - baseline if _finite(candidate) and _finite(baseline) else None
            margin = POLICY['real_patient_noninferiority_margin'] if metric in values else POLICY['real_auc_component_margin']
            floor = (POLICY['real_patient_pcc_min'] if metric == 'PCC' else
                     POLICY['real_patient_macro_auc_min'] if metric == 'Macro_AUC' else POLICY['real_patient_auc_component_min'])
            checks[f'real_{patient}_{metric}_noninferior'] = _passes(delta, -margin)
            checks[f'real_{patient}_{metric}_floor'] = _passes(candidate, floor)
            if metric in values:
                values[metric].append(candidate)
                baselines[metric].append(baseline)
                deltas[metric].append(delta)
                improvements[metric] = delta
        joint_improved += all(_passes(improvements[m], POLICY['real_joint_patient_improvement_min']) for m in values)
        for mode in ('with_he', 'without_he'):
            arm = real.get('paired_scores', {}).get(mode, {}).get('patients', {}).get(patient, {})
            # Both arms must retain the fixed domain and enough full-input calls.
            # The primary patient metrics must be the exact with-image arm.
            checks[f'real_{patient}_{mode}_coverage'] = (
                arm.get('status') == 'completed' and arm.get('fixed_domain_verified') is True
                and arm.get('domain_coverage') == 1.
                and _passes(arm.get('full_coverage'), POLICY['candidate_full_coverage_min'])
                and len(arm.get('sections', [])) == POLICY['real_section_counts'][patient]
                and len(set(arm.get('sections', []))) == POLICY['real_section_counts'][patient]
                and _valid_metrics(arm.get('candidate')) and _valid_metrics(arm.get('CopyKAT')))
        with_he = real.get('paired_scores', {}).get('with_he', {}).get('patients', {}).get(patient, {})
        checks[f'real_{patient}_primary_arm_identity'] = all(
            item.get(key) == with_he.get(key) and key in item for key in ('candidate', 'CopyKAT', 'sections'))
        ablation = real.get('image_ablation', {}).get('patients', {}).get(patient, {})
        checks[f'real_{patient}_ablation_score_identity'] = all(
            ablation.get(mode) == real.get('paired_scores', {}).get(mode, {}).get('patients', {}).get(patient, {}).get('candidate')
            and mode in ablation for mode in ('with_he', 'without_he'))
    means = {metric: _mean(v) for metric, v in values.items()}
    improvements = {metric: _mean(v) for metric, v in deltas.items()}
    for metric, floor, gain in [('PCC', POLICY['real_mean_pcc_min'], POLICY['real_pcc_improvement']),
                               ('Macro_AUC', POLICY['real_mean_macro_auc_min'], POLICY['real_macro_auc_improvement'])]:
        checks['real_equal_patient_' + metric + '_floor'] = _passes(means[metric], floor)
        checks['real_equal_patient_' + metric + '_gain'] = _passes(improvements[metric], gain)
    checks['real_joint_improved_patients'] = joint_improved >= POLICY['real_joint_improved_patients_min']
    reference = real.get('reference_capability', {})
    for key in ('complete_cases', 'execution', 'coverage', 'positive_accuracy', 'negative_controls'):
        checks['real_reference_free_' + key] = reference.get('checks', {}).get(key) is True
    image_checks, image_means, image_improved = cohort_image_checks(real.get('image_ablation'))
    checks.update(image_checks)
    diagnostics = {}
    if relative:
        retired = {key: checks.pop(key) for key in tuple(checks)
            if key.startswith('real_') and (
                key.endswith(('_floor', '_noninferior')) or key in {
                    'real_joint_improved_patients', 'real_equal_patient_PCC_gain',
                    'real_equal_patient_Macro_AUC_gain', 'real_he_measured_gain',
                    'real_he_repeated_patient_gain',
                })}
        comparisons = {metric: _copykat_comparison(means[metric], _mean(baselines[metric]))
                       for metric in REAL_METRICS}
        checks.update({f'real_equal_patient_{metric}_relative_gain': row['passed']
                       for metric, row in comparisons.items()})
        diagnostics = {'real_copykat_comparisons': comparisons, 'prior_real_performance_checks': retired}
    return {**simulation, 'qualified': all(checks.values()), 'checks': checks, 'policy': policy,
        'real_equal_patient_metrics': means, 'real_equal_patient_improvements': improvements,
        'real_joint_improved_patient_count': joint_improved,
        'he_equal_patient_improvements': image_means, 'he_improved_patient_count': image_improved, **diagnostics}


def assess_cohort_development(rows, real, *, seeds, semantics_passed, policy=None):
    result = assess_cohort_campaign(rows, real, seeds=seeds, semantics_passed=semantics_passed, policy=policy)
    result['per_seed'] = {str(seed): assess_cohort_campaign(
        [r for r in rows if r['seed'] == seed], real, seeds=[seed], semantics_passed=semantics_passed, policy=policy)
        for seed in seeds}
    result['checks']['all_development_seeds'] = all(gate['qualified'] for gate in result['per_seed'].values())
    result['qualified'] = all(result['checks'].values())
    return result
