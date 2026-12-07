"""Compact development guidance at the Studio experiment-manager handoff."""
from contextlib import contextmanager
from functools import wraps
import json
import math

RUNTIME_FEASIBILITY_BRIEF = '\nRuntime feasibility and retained development incident (engineering guidance; all existing scientific checks and resource limits remain in force).\n{"schema_version":1,"source_invocation":"b4fac66b-e97d-49b2-873f-ac87e665a644","route":"parent","candidate_sha256":"81a353a6a3df8d938e96f62308f3f1524a0635a6880be633d74c454d635585a9","scope":"Historical development execution incident, not qualification data, not a scientific result or a new candidate runtime guarantee.","observed_public_input":{"spots":3712,"genes":19755,"bins":801,"counts_dtype":"int64","maximum_over_all_inputs":false},"original_jobs":[{"section":"P6_vis_rep1","mode":"with_he","status":"timed_out","elapsed_seconds":600.281246296945,"exit_code":137},{"section":"P6_vis_rep1","mode":"without_he","status":"timed_out","elapsed_seconds":600.5586713020457,"exit_code":137}],"original_limits":{"timeout_seconds":600,"cpu_limit":2,"memory_limit":"6g"},"peer_route":"denovo tasks were cancelled by whole-batch stop; no independent denovo timeout established.","diagnostic":{"instrumented_exit_code":139,"instrumented_completed":false,"interpretation":"Instrumented run ended abnormally; not a complete profile or proof of a unique bottleneck. No runtime success demonstrated."},"sources":[{"path":"/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261115T153541Z-8733b001-parent/stages/round-001-real/attempt-000/real/applications/P6_vis_rep1-with_he/attempt-000/application/jobs/candidate/job.json","sha256":"f090004b7ef43d2bb9c7a98c90fe33822e1016fedda718389ffb7f5d9e9fb715"},{"path":"/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261115T153541Z-8733b001-parent/stages/round-001-real/attempt-000/real/applications/P6_vis_rep1-without_he/attempt-000/application/jobs/candidate/job.json","sha256":"a2a58334d3aeb0ba354b3bc43b70caa1f5c43e2954dcf224c992651dfa849459"}],"origin_isolation":"Operational incident and public input dimensions only. No historical candidate source, model design, or scientific performance is supplied to the fresh-design route."}\nFor the proposed implementation, state the worst reachable spots/genes/bins, clone count, segment count, history count, scale-grid cardinality and state count. Trace the actual nested-loop work and peak array memory under the existing 2 CPU/6g/600-second primary budget and the unchanged supplemental contract. An asymptotic label alone is insufficient: account for products of loops and repeated small numerical calls, and inspect the available public input inventory rather than treating this one section as the maximum. In design, implementation and review, explicitly assess whether combinatorial enumeration or repeated fitting can finish on the documented real input scale. Prefer scientifically equivalent precomputation, reuse and batched numerical operations when applicable. Any approximation remains model-owned and must be explicitly justified and checked for scientific effects. Distinguish analytic estimates, small-fixture timings and measured representative-input timings; none substitutes for formal evaluation. Do not bypass cases, shorten the data, relax thresholds, increase resource limits, return placeholder/all-unknown WGD outputs, or silently omit scientific mechanisms to claim runtime success. A missing benchmark is uncertainty, not evidence of acceptable runtime. Preserve the supplied reference semantics, candidate interface, outputs and complete evaluation.\n'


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
    """Wrap planning and authoritative contract callbacks in one lane process and restore them."""
    from bioalgo.workers import ROLE_PROMPTS
    original_archive = campaign.archive_context
    original_prompt = campaign.manager_request_prompt
    original_contract = campaign.campaign_candidate_contract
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

    @wraps(original_contract)
    def campaign_candidate_contract(*args, **kwargs):
        return original_contract(*args, **kwargs) + RUNTIME_FEASIBILITY_BRIEF

    campaign.campaign_candidate_contract = campaign_candidate_contract
    campaign.archive_context = archive_context
    campaign.manager_request_prompt = manager_request_prompt
    try:
        yield
    finally:
        campaign.campaign_candidate_contract = original_contract
        campaign.archive_context = original_archive
        campaign.manager_request_prompt = original_prompt
