"""Continuous development evidence for alternate parents in a single sealed lane."""
import hashlib
import json
import math


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def development_profile(feedback, wgd_panel=None):
    """Read only explicitly named development fields. Qualification feedback is never traversed."""
    identity = feedback.get('measurement_identity') or {}
    gates = feedback.get('gates') or {}
    profile = {'candidate_id': identity.get('candidate_id'), 'code_sha256': identity.get('code_sha256'),
               'domains': {}, 'metrics': {}, 'clone_counts': {}}
    if not (profile['candidate_id'] and _sha(profile['code_sha256']) and gates):
        return profile

    def metric(name, value, target, direction='at_least'):
        if not _number(target):
            return
        value = value if _number(value) else None
        margin = None if value is None else (value-target if direction == 'at_least' else target-value)
        profile['metrics'][name] = {'value': value, 'target': target, 'direction': direction,
                                     'signed_margin': margin}

    if 'supplied_partition' in feedback:
        profile['supplied_partition'] = feedback['supplied_partition']

    real = feedback.get('real_public_selection') or {}
    sections = real.get('sections') or {}
    if (real.get('fixed_domain_verified') is True and sections and
            all(isinstance(row, dict) and _sha(row.get('domain_sha256')) for row in sections.values())):
        profile['domains']['main'] = _digest({k: v['domain_sha256'] for k, v in sections.items()})

    supplemental = feedback.get('supplemental_real_development') or {}
    if supplemental.get('status') == 'completed' and _sha(supplemental.get('prepared_sha256')):
        profile['domains']['supplemental'] = supplemental['prepared_sha256']
    for cohort, comparison in [('main', gates), ('supplemental', feedback.get('supplemental_copykat') or {})]:
        for name in ('PCC', 'Macro_AUC'):
            row = (comparison.get('real_copykat_comparisons') or {}).get(name) or {}
            baseline, delta = row.get('CopyKAT'), row.get('minimum_delta')
            if _number(baseline) and _number(delta):
                metric(cohort+'.'+name, row.get('candidate'), baseline+delta)

    wgd = feedback.get('wgd') or {}
    asset = (wgd_panel or {}).get('frozen_asset') or {}
    cases = wgd.get('cases') or []
    case_ids = {r['id'] for r in cases if isinstance(r, dict) and 'id' in r}
    planned = {r['id'] for r in (wgd_panel or {}).get('cases', [])}
    if (asset.get('key') == 'development' and _sha(asset.get('panel_manifest_sha256'))
            and planned and case_ids == planned and len(cases) == len(planned)):
        profile['domains']['wgd'] = _digest([asset['panel_manifest_sha256'], wgd.get('policy')])
    rows = [r for r in cases if isinstance(r, dict) and r.get('stratum') == 'distributional']
    if not rows or any(r.get('status') != 'evaluated' for r in rows):
        return profile
    policy = wgd.get('policy') or {}
    reference = wgd.get('by_reference') or {}
    for mode, scores in [('all', wgd.get('metrics')), ('supplied', reference.get('supplied')),
                         ('inferred', reference.get('inferred')), ('partial', wgd.get('partial_wgd'))]:
        if not isinstance(scores, dict):
            continue
        prefix = 'wgd.'+mode+'.'
        for name, bound in [('clone_coverage','clone_coverage_min'), ('clone_match_precision','clone_match_precision_min'),
                            ('auroc','auroc_min'), ('balanced_accuracy','balanced_accuracy_min'), ('brier','brier_max')]:
            metric(prefix+name, scores.get(name), policy.get(bound), 'at_most' if name == 'brier' else 'at_least')
        for label in ('False', 'True'):
            metric(prefix+'class_coverage_'+label, (scores.get('class_coverage') or {}).get(label),
                   policy.get('class_coverage_min'))
        subset = [r for r in rows if mode == 'all' or r.get('reference_mode') == mode
                  or (mode == 'partial' and (r.get('wgd_regime') or '').startswith('branch_'))]
        matched = [r.get('matched_clones') for r in subset]
        profile['clone_counts'][mode] = {
            'planned': scores.get('clones_planned'), 'finite': scores.get('clones_scored'),
            'matched': sum(matched) if matched and all(type(v) is int and v >= 0 for v in matched) else None}
        predictions = [r.get('predicted_clones') for r in subset]
        if subset and all(type(n) is int and n >= 0 for n in predictions + matched):
            profile.setdefault('membership_diagnostics', {})[mode] = {
                'cases': len(subset), 'zero_group_cases': sum(n == 0 for n in predictions),
                'single_group_cases': sum(n == 1 for n in predictions),
                'multiple_group_cases': sum(n > 1 for n in predictions),
                'unmatched_predictions': sum(predictions) - sum(matched),
                'cases_with_match': sum(n > 0 for n in matched),
                'predicted': sum(predictions), 'matched': sum(matched)}
    return profile


def compare_profiles(candidate, incumbent):
    """Compare gate shortfalls only where domains, directions and policy targets match."""
    result = {'closer_to_gate': [], 'farther_from_gate': [], 'lost_measurement': [],
              'new_measurement': [], 'unpaired': []}
    old_metrics = incumbent.get('metrics', {})
    metrics = candidate.get('metrics', {})
    for name in sorted(old_metrics.keys() | metrics.keys()):
        domain = name.split('.', 1)[0]
        domain_id = candidate.get('domains', {}).get(domain)
        new, old = metrics.get(name), old_metrics.get(name)
        if (not domain_id or domain_id != incumbent.get('domains', {}).get(domain) or not old or not new
                or old['target'] != new['target'] or old['direction'] != new['direction']):
            result['unpaired'].append(name)
            continue
        a, b = old['signed_margin'], new['signed_margin']
        if a is not None and b is not None:
            change = min(0., b)-min(0., a)
            if not math.isclose(change, 0., abs_tol=1e-12):
                key = 'closer_to_gate' if change > 0 else 'farther_from_gate'
                result[key].append(name)
        elif a is not None:
            result['lost_measurement'].append(name)
        elif b is not None:
            result['new_measurement'].append(name)
    return result


def branch_portfolio(records, incumbent_id):
    """Only engineering-passed, measured alternatives with a comparable gain are highlighted."""
    entries = {}
    for record in records:
        profile = record.get('summary', {}).get('development_profile')
        if profile is None:
            continue
        if profile.get('candidate_id') != record['id'] or profile.get('code_sha256') != record['code']['sha256']:
            raise ValueError('Development profile disagrees with archived candidate identity')
        if record.get('correctness') == 'passed' and profile.get('metrics'):
            entries[record['id']] = profile
    incumbent = entries.get(incumbent_id)
    alternatives = {}
    if incumbent:
        for identifier, profile in entries.items():
            if identifier == incumbent_id:
                continue
            changes = compare_profiles(profile, incumbent)
            if changes['closer_to_gate']:
                alternatives[identifier] = changes
    local = supplied_research_parent(entries, incumbent_id)
    if local and local['candidate_id'] != incumbent_id:
        identifier = local['candidate_id']
        alternatives.setdefault(identifier, compare_profiles(entries[identifier], incumbent))
    return {'supplied_research_parent': local, 'incumbent_id': incumbent_id, 'measured_ids': list(entries), 'alternate_parents': alternatives,
            'evidence_pointer': '/development_profile',
            'scope': 'Current lane development measurements. Select an alternate with an explicit tradeoff. '
                     'Positive signed margins meet the named bounds. Missing values remain unknown. '
                     'WGD probability metrics are conditional on finite matched clones; examine coverage and counts.'}



def _repairable_membership(packet, baseline):
    """Optional research tie-break for a confirmed partition lost during final assignment."""
    transition = packet.get('paired_diagnostics', {}).get('confirmed_to_final', {})
    stages = packet.get('stages', {})
    final, confirmed = stages.get('final', {}), stages.get('confirmed', {})
    domain = final.get('case_set_sha256')
    if not domain or not all(row.get('case_set_sha256') == domain for row in
                             (confirmed, transition, baseline.get('stages', {}).get('final', {}))):
        return 0.0
    old_null = baseline.get('no_cna_stages', {}).get('final', {})
    null_domain = old_null.get('case_set_sha256')
    planned = baseline.get('no_cna', {}).get('planned')
    if not null_domain or not planned or old_null.get('cases') != planned:
        return 0.0
    for stage in ('confirmed', 'final'):
        row = packet.get('no_cna_stages', {}).get(stage, {})
        if (row.get('case_set_sha256') != null_domain or row.get('cases') != planned
                or row['cases_with_calls'] > old_null['cases_with_calls']
                or row['emitted_groups'] > old_null['emitted_groups']):
            return 0.0
    if transition['lost'] <= transition['gained']:
        return 0.0
    confirmed_f1 = 2 * confirmed['matched'] / (confirmed['truth'] + confirmed['predicted'])
    final_f1 = 2 * final['matched'] / (final['truth'] + final['predicted'])
    return confirmed_f1 if confirmed_f1 > final_f1 else 0.0


def supplied_research_parent(entries, incumbent_id):
    """Choose an archived research parent on comparable, fully scored development cases."""
    base = entries.get(incumbent_id) or {}
    domain = base.get('domains', {}).get('wgd')
    if not domain:
        return None
    choices = []
    for identifier, profile in entries.items():
        if profile.get('domains', {}).get('wgd') != domain:
            continue
        packet = profile.get('supplied_partition') or {}
        final = packet.get('stages', {}).get('final', {})
        if (packet.get('status') != 'complete' or not final.get('truth')
                or final.get('cases') != packet.get('planned_cases')):
            continue
        matched, predicted, truth = final['matched'], final['predicted'], final['truth']
        f1 = 2 * matched / (truth + predicted)
        repair = _repairable_membership(packet, base.get('supplied_partition') or {})
        choices.append(((f1, matched, repair, identifier == incumbent_id), identifier, profile, packet))
    if not choices:
        return None
    score, identifier, profile, packet = max(choices, key=lambda row:row[0])
    return dict(candidate_id=identifier, code_sha256=profile['code_sha256'], matched_clone_f1=score[0],
                final=packet['stages']['final'], no_cna=packet['no_cna'],
                confirmed_repair_tiebreak_f1=score[2],
                negative_controls_passed=packet.get('negative_controls_passed'),
                scope='Research parent for supplied-reference partition only. Inspect normal assignment and '
                'no-CNA groups alongside recovery and precision; the formal incumbent uses the existing rule.')
