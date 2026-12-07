"""Versioned P2/P6, optional-reference and histology qualification policy.

Historical CopyKAT campaigns keep their original policy. A patient or modality
cannot disappear from this new contract merely because its evidence is missing.
"""
from copy import deepcopy
import math

from .copykat_protocol import assess_campaign, frozen_policy


VERSION = 'copykat-p2-p6-multimodal-2'
SEARCH_MERIT_VERSION = 'shared-patients-and-capabilities-once-v3'
PATIENTS = ('P2', 'P6')
POLICY = {
    **frozen_policy(), 'version': VERSION, 'real_patients': list(PATIENTS),
    'reference_modes': ['supplied', 'inferred'],
    'reference_free_coverage_min': .95,
    'reference_free_pcc_min': .50,
    'reference_free_macro_auc_min': .60,
    'he_mean_improvement_min': .005,
    'he_patient_noninferiority_margin': .01,
    'selection_truth_scope': 'P2 provisional bulk FACETS and P6 public patient-level DNA concordance; '
        'equal patient weighting, no spot DNA truth or unseen-patient validation',
    'image_gain_scope': 'Paired identical RNA/reference input and genomic scoring domain; only aligned actual H&E differs',
    'visual_comparator': 'pre-round incumbent by frozen search merit; qualification shown separately',
}


def multimodal_policy():
    return deepcopy(POLICY)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def image_gain_checks(ablation):
    """Require complete paired patients, no materially harmed patient, and gain.

    Equal-patient averaging prevents three P2 sections outvoting one P6 section.
    These are deterministic development criteria, not a statistical significance
    claim or a promise that tissue morphology must help every expression model.
    """
    ablation = ablation or {}
    patients = ablation.get('patients', {})
    complete = set(patients) == set(PATIENTS) and ablation.get('status') == 'completed'
    deltas = {key: [] for key in ('PCC', 'Macro_AUC')}
    checks = {'real_he_complete_pairs': complete}
    for patient in PATIENTS:
        item = patients.get(patient, {})
        paired = (item.get('status') == 'completed' and item.get('paired_inputs_verified') is True
                  and item.get('morphology_kind') == 'actual_he')
        checks['real_he_' + patient + '_paired'] = paired
        for metric in deltas:
            a = item.get('with_he', {}).get(metric)
            b = item.get('without_he', {}).get(metric)
            delta = a - b if paired and _finite(a) and _finite(b) else None
            deltas[metric].append(delta)
            checks['real_he_' + patient + '_' + metric + '_noninferior'] = (
                delta is not None and delta >= -POLICY['he_patient_noninferiority_margin'])
    means = {metric: sum(values) / len(PATIENTS)
             if all(v is not None for v in values) else None for metric, values in deltas.items()}
    checks['real_he_measured_gain'] = complete and any(
        value is not None and value >= POLICY['he_mean_improvement_min'] for value in means.values())
    return checks, means


def assess_multimodal_campaign(rows, real, *, seeds, semantics_passed, policy=None):
    """Both patients must pass individually; absent capability evidence fails."""
    policy = multimodal_policy() if policy is None else policy
    if policy != POLICY:
        raise ValueError('Multimodal campaign policy changed from frozen contract')
    real = real or {}
    patients = real.get('patients', {})
    legacy = assess_campaign(rows, {}, seeds=seeds, semantics_passed=semantics_passed)
    checks = {k: v for k, v in legacy['checks'].items() if not k.startswith('real_')}
    checks['real_complete_patients'] = set(patients) == set(PATIENTS) and real.get('status') == 'completed'
    for patient in PATIENTS:
        assessed = assess_campaign(rows, patients.get(patient, {}), seeds=seeds, semantics_passed=semantics_passed)
        checks.update({'real_' + patient + '_' + k[5:]: v
                       for k, v in assessed['checks'].items() if k.startswith('real_')})
    reference = real.get('reference_capability', {})
    required = ('complete_cases', 'execution', 'coverage', 'positive_accuracy', 'negative_controls')
    for key in required:
        checks['real_reference_free_' + key] = reference.get('checks', {}).get(key) is True
    he_checks, means = image_gain_checks(real.get('image_ablation'))
    checks.update(he_checks)
    return {**legacy, 'qualified': all(checks.values()), 'checks': checks,
            'policy': policy, 'he_equal_patient_improvements': means}


def assess_multimodal_development(rows, real, *, seeds, semantics_passed):
    result = assess_multimodal_campaign(rows, real, seeds=seeds, semantics_passed=semantics_passed)
    result['per_seed'] = {str(seed): assess_multimodal_campaign(
        [row for row in rows if row['seed'] == seed], real,
        seeds=[seed], semantics_passed=semantics_passed) for seed in seeds}
    result['checks']['all_development_seeds'] = all(g['qualified'] for g in result['per_seed'].values())
    result['qualified'] = all(result['checks'].values())
    return result


def real_feedback_view(real):
    """Patient metrics and capability summaries, excluding paths and DNA arrays."""
    allowed = ('status', 'candidate', 'CopyKAT', 'domain_coverage', 'full_coverage',
               'fixed_domain_verified', 'spots_eligible', 'spots_retained', 'genes_retained',
               'bins', 'scope', 'reason', 'scientific_status', 'formal_ground_truth_accepted',
               'aggregation', 'n_independent_patients', 'sections')
    result = {key: real[key] for key in allowed if key in real}
    result['patients'] = {patient: {key: item[key] for key in allowed if key in item}
                          for patient, item in real.get('patients', {}).items()}
    ref = real.get('reference_capability', {})
    result['reference_capability'] = {key: ref[key] for key in ('status', 'checks', 'summary') if key in ref}
    if ref.get('rows'):
        from .copykat_campaign_runtime import aggregate_feedback
        # Reuse the established scalar allowlist, replacing arbitrary error
        # text rather than exposing paths from a scoring exception to a model.
        rows = [{**row, 'failure':'Execution or scoring failed; see local measured records'
                 if row.get('failure') else None} for row in ref['rows']]
        from .reference_free_evidence import reference_world_feedback
        result['reference_capability']['scope'] = 'reference_free'
        result['reference_capability']['worlds'] = [reference_world_feedback(row) for row in rows]
        result['reference_capability']['metrics'] = aggregate_feedback(rows)
        result['reference_capability']['by_seed'] = {str(seed): aggregate_feedback(
            [row for row in rows if row['seed'] == seed]) for seed in sorted({row['seed'] for row in rows})}
    diagnostics = real.get('section_mechanism_diagnostics')
    if isinstance(diagnostics, dict):
        import re
        from .campaign_evidence import sanitize_mechanism_diagnostics
        result['section_mechanism_diagnostics'] = {
            sid: {mode: sanitize_mechanism_diagnostics(arms.get(mode, {}))
                  for mode in ('with_he', 'without_he')}
            for sid, arms in list(diagnostics.items())[:100]
            if isinstance(sid, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', sid)
            and isinstance(arms, dict)}
    if 'paired_prediction_changes' in real:
        result['paired_prediction_changes'] = real['paired_prediction_changes']
    he = real.get('image_ablation', {})
    result['image_ablation'] = {'status': he.get('status'), 'patients': {
        patient: {key: item[key] for key in ('status', 'paired_inputs_verified', 'morphology_kind',
                  'with_he', 'without_he', 'scope') if key in item}
        for patient, item in he.get('patients', {}).items()}}
    return result
