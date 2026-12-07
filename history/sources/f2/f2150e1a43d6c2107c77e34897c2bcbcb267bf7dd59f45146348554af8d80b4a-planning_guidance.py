"""Compact development guidance at the Studio experiment-manager handoff."""
from contextlib import contextmanager
from functools import wraps
import json
import math


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _cohort_delta(metric, archive_parent, feedback, comparison, current_value, patients):
    """Require four controller-paired patient metrics on identical fixed domains."""
    old = archive_parent['summary'].get('real') or {}
    new = feedback.get('real_public_selection') or {}
    if not all(group.get('status') == 'completed' and group.get('fixed_domain_verified') is True
               and set(group.get('patients', {})) == set(patients) for group in (old, new)):
        return None
    pairs = (comparison.get('real') or {}).get('patients', {})
    values, deltas = [], []
    for patient in patients:
        left, right = old['patients'][patient], new['patients'][patient]
        if not all(row.get('status') == 'completed' and row.get('fixed_domain_verified') is True
                   and row.get('domain_coverage') == 1 for row in (left, right)):
            return None
        if any(not left.get(key) or left[key] != right.get(key)
               for key in ('sections', 'aggregation', 'bins', 'CopyKAT')):
            return None
        cell = ((pairs.get(patient) or {}).get('metrics') or {}).get(metric) or {}
        before = (left.get('candidate') or {}).get(metric)
        after = (right.get('candidate') or {}).get(metric)
        delta = cell.get('delta')
        if not (cell.get('status') == 'paired' and all(_finite(v) for v in (before, after, delta))
                and (cell.get('parent') or {}).get('value') == before
                and (cell.get('current') or {}).get('value') == after
                and math.isclose(delta, after-before, abs_tol=1e-12)):
            return None
        values.append(after)
        deltas.append(delta)
    if not math.isclose(sum(values)/len(patients), current_value, abs_tol=1e-12):
        return None
    return sum(deltas)/len(patients)


def development_brief(archive, comparison, feedback):
    """Describe just the latest observed development candidate, never the next parent."""
    from bioalgo.copykat_cohort import POLICY, PATIENTS
    identity = feedback.get('measurement_identity') or {}
    candidate = archive.get(identity.get('candidate_id'))
    gate = feedback.get('gates') or {}
    policy = gate.get('policy')
    if (not candidate or identity.get('source') != 'controller'
            or identity.get('code_sha256') != candidate['code_sha256']
            or identity.get('parent_id') != candidate['parent_id']
            or policy != POLICY or (gate.get('checks') or {}).get('real_complete_patients') is not True):
        return None

    # Archive summaries bind the development seeds and shared cohort values.
    # Qualification/analyst material can coexist in feedback but supplies no values here.
    development = candidate['summary'].get('per_seed') or {}
    observed_metrics = gate.get('real_equal_patient_metrics') or {}
    if (not development or set(development) != set(gate.get('per_seed') or {})
            or any(row.get('real_equal_patient_metrics') != observed_metrics for row in development.values())):
        return None

    parent = archive.get(candidate['parent_id'])
    pair = comparison.get('identity') or {}
    bound_pair = bool(parent and pair.get('source') == 'controller'
                      and pair.get('current_id') == candidate['id']
                      and pair.get('current_code_sha256') == candidate['code_sha256']
                      and pair.get('parent_id') == parent['id']
                      and pair.get('parent_code_sha256') == parent['code_sha256'])
    metrics = {}
    for name, threshold in (('PCC','real_mean_pcc_min'),('Macro_AUC','real_mean_macro_auc_min')):
        observed = observed_metrics.get(name)
        floor = policy[threshold]
        if _finite(observed):
            delta = _cohort_delta(name, parent, feedback, comparison, observed, PATIENTS) if bound_pair else None
            metrics[name] = {'observed':observed, 'floor':floor, 'observed_minus_floor':observed-floor,
                             'current_minus_paired_parent':delta}
    if not metrics:
        return None
    return {'latest_development_candidate':candidate['id'], 'code_sha256':candidate['code_sha256'],
            'historical_parent':candidate['parent_id'],
            'historical_parent_sha256':parent['code_sha256'] if parent else None,
            'equal_patient_metrics':metrics,
            'sources':['feedback.json#/gates/real_equal_patient_metrics','feedback.json#/gates/policy',
                       'comparison.json#/real/patients']}


@contextmanager
def install(campaign):
    """Wrap two planning callbacks in one lane process and always restore them."""
    from bioalgo.workers import ROLE_PROMPTS
    original_archive = campaign.archive_context
    original_prompt = campaign.manager_request_prompt
    archive = {}

    @wraps(original_archive)
    def archive_context(records, incumbent):
        view = original_archive(records, incumbent)
        archive.clear()
        archive.update((row['id'],row) for row in view)
        return view

    @wraps(original_prompt)
    def manager_request_prompt(incumbent, comparison, feedback, *, require_exploration=False, contract=None):
        prompt = original_prompt(incumbent, comparison, feedback, require_exploration=require_exploration,
                                 contract=contract)
        rules = campaign.MANAGER_PROMPT
        prefix = '' if contract is None else 'Authoritative task contract:\n' + contract + '\n'
        if ROLE_PROMPTS.get('experiment_manager') == rules and prompt.startswith(prefix + rules + '\nIncumbent: '):
            prompt = prefix + prompt[len(prefix + rules):].lstrip('\n')
        prompt += ('\nPropose one falsifiable main mechanism for the chosen parent. Name an expected '
                   'development change and a previously working check to protect. Separate any required '
                   'interface migration from the scientific change in your reasoning. Use existing submission fields.')
        brief = development_brief(archive, comparison, feedback)
        if brief is not None:
            prompt += ('\nLatest four-patient development measurement only. Null parent deltas mean unavailable. '
                       'Negative margins miss the floor; negative paired changes flag regressions. '
                       'Use this for orientation and read the chosen parent facts for exact citations. '
                       'These two continuous margins leave every existing check in force.\n'
                       + json.dumps(brief, separators=(',', ':'), allow_nan=False))
        else:
            prompt += '\nLatest four-patient development comparison unavailable. Use the archive-bound evidence for your chosen parent.'
        return prompt

    campaign.archive_context = archive_context
    campaign.manager_request_prompt = manager_request_prompt
    try:
        yield
    finally:
        campaign.archive_context = original_archive
        campaign.manager_request_prompt = original_prompt
