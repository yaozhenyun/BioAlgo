"""Selected-parent changes for analysis; no new scores or acceptance rules."""
import hashlib
import json
import math
from statistics import mean

from .campaign_decision_facts import _checks, _number
from .copykat_cohort import VERSION as COHORT_VERSION, PATIENTS


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def _transitions(parent, current, same_policy):
    before, after = _checks(parent), _checks(current)
    rows = {}
    for name in sorted(set(before) | set(after)):
        old, new = before.get(name), after.get(name)
        status = ("unavailable" if not same_policy or old is None or new is None
                  else "newly_failed" if old and not new
                  else "newly_passed" if not old and new else "unchanged")
        rows[name] = {"selected_parent": old, "current": new, "transition": status}
    return rows


def _patient_comparisons(old_real, new_real, pairs):
    """Keep candidate-parent, fixed-baseline, and modality contrasts distinct."""
    results = {}
    for patient in PATIENTS:
        before = old_real.get("patients", {}).get(patient, {})
        after = new_real.get("patients", {}).get(patient, {})
        pair = pairs.get(patient, {})
        old_valid = (old_real.get("status") == "completed" and before.get("status") == "completed"
                     and before.get("fixed_domain_verified") is True)
        new_valid = (new_real.get("status") == "completed" and after.get("status") == "completed"
                     and after.get("fixed_domain_verified") is True)
        ablation = new_real.get("image_ablation", {})
        he = ablation.get("patients", {}).get(patient, {})
        he_valid = (new_valid and ablation.get("status") == "completed"
                    and he.get("status") == "completed" and he.get("paired_inputs_verified") is True)
        metrics = {}
        for metric in ("PCC", "Macro_AUC", "Gain_AUC", "Loss_AUC"):
            old = _number(before.get("candidate", {}).get(metric))
            current = _number(after.get("candidate", {}).get(metric))
            baseline = _number(after.get("CopyKAT", {}).get(metric))
            paired = pair.get("metrics", {}).get(metric, {})
            parent_delta = None
            if old_valid and new_valid and paired.get("status") == "paired" and old is not None and current is not None:
                if paired.get("parent", {}).get("value") != old or paired.get("current", {}).get("value") != current:
                    raise ValueError("Analysis patient pair disagrees with selected-parent feedback")
                observed_delta = _number(paired.get("delta"))
                if observed_delta is not None:
                    if not math.isclose(current - old, observed_delta, rel_tol=1e-12, abs_tol=1e-12):
                        raise ValueError("Analysis patient delta disagrees with selected-parent values")
                    parent_delta = current - old
            baseline_delta = current - baseline if new_valid and current is not None and baseline is not None else None
            without_he = _number(he.get("without_he", {}).get(metric))
            he_delta = None
            if he_valid and current is not None and without_he is not None:
                if _number(he.get("with_he", {}).get(metric)) != current:
                    raise ValueError("Analysis H&E primary value disagrees with current feedback")
                he_delta = current - without_he
            metrics[metric] = {
                "selected_parent": old, "current": current, "CopyKAT": baseline,
                "current_minus_selected_parent": parent_delta,
                "current_minus_CopyKAT": baseline_delta,
                "current_without_he": without_he,
                "current_with_he_minus_without_he": he_delta,
                "parent_pair_status": "paired" if parent_delta is not None else "unavailable",
                "CopyKAT_pair_status": "paired" if baseline_delta is not None else "unavailable",
                "he_pair_status": "paired" if he_delta is not None else "unavailable",
            }
        results[patient] = {
            "scientific_status": after.get("scientific_status"),
            "formal_ground_truth_accepted": after.get("formal_ground_truth_accepted"),
            "metrics": metrics,
        }
    return results


_PROFILE_STRATA = (
    'cna_within_section', 'cna_within_distance_bands',
    'cna_across_sections', 'spatial_within_section',
)


def _paired_profile_ranking(parent_cases, current_cases):
    """Summarize equal-world paired ranks on the full callable profile axes."""
    rows = {}
    for case_id, earlier in parent_cases.items():
        later = current_cases[case_id]
        pair = (earlier, later)
        old, new = (case.get('wgd_profile_separation') or {} for case in pair)
        axes = ('pure_tumor_spots', 'total_profile_columns')
        if any(p.get('status') != 'evaluated' or type(p.get('total_profile_columns')) is not int
               or not 0 < p['total_profile_columns'] == p.get('common_profile_columns')
               for p in (old, new)) or any(old.get(key) != new.get(key) for key in axes):
            continue
        identities = [case['identity'].get('prediction_arrays_sha256') for case in pair]
        if not all(identities):
            continue
        overlap = []
        for case in pair:
            matrix = case['clone_partition'].get('iou_matrix')
            if not matrix:
                break
            overlap.append(mean(max(row, default=0) for row in matrix))
        if len(overlap) != 2:
            continue
        for metric in _PROFILE_STRATA:
            a, b = old.get(metric, {}), new.get(metric, {})
            denominators = ('same_pairs', 'different_pairs', 'defined_strata')
            if any(type(a.get(key)) is not int or a[key] <= 0 or a[key] != b.get(key) for key in denominators):
                continue
            scores = [x.get('auc') for x in (a, b)]
            if not all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in scores):
                continue
            actual = rows.setdefault(earlier['reference_mode'], {}).setdefault(metric, {
                'all_paired_worlds': [], 'prediction_arrays_changed': []})
            item = (*scores, *overlap)
            actual['all_paired_worlds'].append(item)
            if identities[0] != identities[1]:
                actual['prediction_arrays_changed'].append(item)

    return {
        reference: {
            metric: {
                subset: {
                    'worlds': len(data),
                    'auc': {'selected_parent': mean(x[0] for x in data), 'current': mean(x[1] for x in data)},
                    'mean_best_iou': {'selected_parent': mean(x[2] for x in data), 'current': mean(x[3] for x in data)},
                }
                for subset, data in groups.items() if data
            }
            for metric, groups in metrics.items()
        }
        for reference, metrics in rows.items()
    }


def _paired_wgd_partition(parent_feedback, feedback):
    """Compact, evidence-only pairing of already scored WGD development worlds."""
    unavailable = {'status': 'unavailable'}
    sides = {'selected_parent': parent_feedback, 'current': feedback}
    if any(not isinstance(doc.get('wgd'), dict) for doc in sides.values()):
        return dict(unavailable, reason='One candidate has no measured WGD scope')
    old_wgd, new_wgd = (doc['wgd'] for doc in sides.values())
    if not old_wgd.get('policy') or old_wgd.get('policy') != new_wgd.get('policy'):
        return dict(unavailable, reason='WGD evaluation policies are unavailable or differ')

    manifests = {}
    for side, document in sides.items():
        stepwise = document.get('stepwise_diagnostics') or {}
        identity = document.get('measurement_identity') or {}
        wgd = document['wgd']
        if not (
            stepwise.get('source') == 'evaluator_computed'
            and stepwise.get('phase') == 'development'
            and stepwise.get('status') == 'complete'
            and stepwise.get('used_for_acceptance') is False
            and stepwise.get('identity') == {
                'candidate_id': identity.get('candidate_id'), 'candidate_sha256': identity.get('code_sha256')}
            and wgd.get('target_unit') == 'clone'
            and identity.get('code_sha256')
        ):
            return dict(unavailable, reason=f'{side} lacks a complete candidate-bound development cascade')
        cases = [row for row in stepwise.get('cases', ()) if row.get('domain') == 'wgd']
        by_id = {row.get('case_id'): row for row in cases}
        if not cases or not all(by_id) or not len(by_id) == len(cases) == wgd.get('metrics', {}).get('worlds_planned'):
            return dict(unavailable, reason=f'{side} WGD world denominator is incomplete or duplicated')
        for row in by_id.values():
            bound = row.get('identity') or {}
            if bound.get('candidate_sha256') != identity['code_sha256'] or not all(
                    bound.get(k) for k in ('observation_sha256','truth_sha256')):
                return dict(unavailable, reason=f'{side} WGD world lacks verified measurement identity')
        manifests[side] = by_id

    parent, current = manifests['selected_parent'], manifests['current']
    if parent.keys() != current.keys():
        return dict(unavailable, reason='Selected-parent and current WGD world sets differ')
    by_reference = {}
    for key in parent:
        a, b = parent[key], current[key]
        reference = a.get('reference_mode')
        if reference not in ('supplied','inferred') or reference != b.get('reference_mode') or any(
                a['identity'].get(k) != b['identity'].get(k) for k in ('observation_sha256','truth_sha256')):
            return dict(unavailable, reason='A WGD world changed its reference regime or input or truth identity')
        totals = by_reference.setdefault(reference, {
            side: {field: 0 for field in ('worlds','truth_clones','predicted_clones','matched_clones',
                'finite_matched_probabilities','smallest_truth_clones','smallest_matched_clones',
                'eligible_pure_tumor_spots','assigned_pure_tumor_spots','empty_reference_worlds')}
            for side in sides})
        for side, case in (('selected_parent', a), ('current', b)):
            row = totals[side]
            partition = case.get('clone_partition') or {}
            scores = case.get('wgd') or {}
            reference_info = case.get('normal_reference') or {}
            if case.get('status') != 'evaluated' or any(
                    layer.get('status') != 'evaluated' for layer in (partition,scores,reference_info)):
                return dict(unavailable, reason=f'{side} WGD partition has an unmeasured world')
            populations = {x['truth_clone_id']: x['eligible_pure_spots'] for x in partition['truth_clones']}
            targets = scores['clones']
            if set(populations) != {x['truth_clone_id'] for x in targets}:
                return dict(unavailable, reason=f'{side} tumor clone support and WGD targets differ')
            smallest = min(populations.values(), default=None)
            small_ids = {clone for clone, n in populations.items() if n == smallest}
            row['worlds'] += 1
            row['truth_clones'] += scores['truth_clones']
            row['predicted_clones'] += len(partition['predicted_clones'])
            row['matched_clones'] += scores['matched_clones']
            row['finite_matched_probabilities'] += scores['finite_probabilities']
            row['smallest_truth_clones'] += len(small_ids)
            row['smallest_matched_clones'] += sum(t['predicted_clone_id'] is not None
                for t in targets if t['truth_clone_id'] in small_ids)
            row['eligible_pure_tumor_spots'] += partition['eligible_spots']
            row['assigned_pure_tumor_spots'] += partition['assigned_callable_spots']
            row['empty_reference_worlds'] += int(reference_info['selected_spots'] == 0)

    if set(by_reference) != {'supplied','inferred'}:
        return dict(unavailable, reason='A development reference regime is absent')
    for reference, totals in by_reference.items():
        for side, row in totals.items():
            summary = sides[side]['wgd']['by_reference'][reference]
            if (row['worlds'], row['truth_clones'], row['finite_matched_probabilities']) != (
                    summary.get('worlds_planned'), summary.get('clones_planned'), summary.get('clones_scored')):
                return dict(unavailable, reason='Recomputed WGD scope disagrees with controller denominators')
            row['match_precision'] = row['matched_clones'] / row['predicted_clones'] if row['predicted_clones'] else None
            if row['match_precision'] is not None and not math.isclose(
                    row['match_precision'], summary['clone_match_precision'], rel_tol=1e-12, abs_tol=1e-12):
                return dict(unavailable, reason='WGD matched/predicted precision disagrees with controller summary')
        a, b = totals['selected_parent'], totals['current']
        totals['current_minus_selected_parent'] = {k: b[k]-a[k] if b[k] is not None and a[k] is not None else None for k in a}
    result = {'status': 'paired', 'scope': 'Same development observations and truth, separately by reference regime.',
              'semantics': 'Smallest-clone counts include ties on eligible pure spots. Matching precedes history scoring. No acceptance or hypothesis verdict.',
              'by_reference': by_reference}
    try:
        ranking = _paired_profile_ranking(parent, current)
    except (KeyError, TypeError, ValueError, AttributeError):
        ranking = {}
    if ranking:
        result['profile_ranking'] = {
            'scope': 'Same measured development worlds with full common callable columns in both candidates. '
                     'AUC ranks true same-clone versus different-clone spot pairs by profile distance. '
                     'Each paired world has equal weight. The changed subset is descriptive, not an ablation.',
            'by_reference': ranking,
        }
    return result


def analysis_change_facts(parent_feedback, feedback, comparison):
    """Bind changes to the selected parent, separately from fixed CopyKAT gaps.

    Comparison rows were produced by the campaign's existing paired comparator.
    Missing evidence stays unavailable. This view cannot interpret a free-text
    proposal condition or decide acceptance, rollback, or the next parent.
    """
    current = feedback.get("measurement_identity", {})
    parent = parent_feedback.get("measurement_identity", {})
    pair = comparison.get("identity", {})
    identity = {
        "current_id": current.get("candidate_id"),
        "current_code_sha256": current.get("code_sha256"),
        "selected_parent_id": current.get("parent_id"),
        "selected_parent_code_sha256": parent.get("code_sha256"),
    }
    result = {
        "schema_version": 1, "source": "controller_selected_parent_comparison",
        "identity": identity,
        "current_feedback_sha256": _digest(feedback),
        "selected_parent_feedback_sha256": _digest(parent_feedback),
        "comparison_sha256": _digest(comparison),
        "status": "unavailable",
        "interpretation": (
            "current_minus_selected_parent compares two candidates. "
            "current_minus_CopyKAT compares the current candidate with the fixed baseline. "
            "They are different contrasts. A positive baseline gap does not prove improvement "
            "over the selected parent. Check transitions are exact controller booleans, not "
            "an analyst verdict. Missing evidence is unknown; no new gate or rollback rule."),
        "checks": {}, "newly_failed_checks": [], "newly_passed_checks": [],
        "per_seed": {}, "real_cohort": {"status": "unavailable", "metrics": {}, "patient_comparisons": {}},
    }
    if not all(identity.values()) or not parent.get("candidate_id"):
        result["reason"] = "Selected-parent measurement identity is unavailable"
        return result
    expected = {"current_id": identity["current_id"],
                "current_code_sha256": identity["current_code_sha256"],
                "parent_id": identity["selected_parent_id"],
                "parent_code_sha256": identity["selected_parent_code_sha256"]}
    if parent["candidate_id"] != identity["selected_parent_id"] or any(
            pair.get(key) != value for key, value in expected.items()):
        raise ValueError("Analysis selected-parent comparison identity mismatch")
    try:
        result['wgd_partition'] = _paired_wgd_partition(parent_feedback, feedback)
    except (KeyError, TypeError, ValueError, AttributeError):
        result['wgd_partition'] = {'status': 'unavailable', 'reason': 'An optional WGD diagnostic field is malformed or missing'}
    old_gate, new_gate = parent_feedback.get("gates", {}), feedback.get("gates", {})
    same_policy = (bool(old_gate.get("policy")) and old_gate.get("policy") == new_gate.get("policy"))
    result["status"] = "available" if same_policy else "unavailable"
    result["same_policy"] = same_policy
    result["checks"] = _transitions(old_gate, new_gate, same_policy)
    for status, key in (("newly_failed", "newly_failed_checks"),
                        ("newly_passed", "newly_passed_checks")):
        result[key] = [name for name, row in result["checks"].items()
                       if row["transition"] == status]
    for seed in sorted(set(old_gate.get("per_seed", {})) | set(new_gate.get("per_seed", {}))):
        rows = _transitions(old_gate.get("per_seed", {}).get(seed, {}),
                            new_gate.get("per_seed", {}).get(seed, {}), same_policy)
        result["per_seed"][str(seed)] = {
            "newly_failed_checks": [name for name, row in rows.items() if row["transition"] == "newly_failed"],
            "newly_passed_checks": [name for name, row in rows.items() if row["transition"] == "newly_passed"],
            "unavailable_checks": [name for name, row in rows.items() if row["transition"] == "unavailable"],
        }
    if not same_policy or new_gate.get("policy", {}).get("version") != COHORT_VERSION:
        return result
    old_real, new_real = parent_feedback.get("real_public_selection", {}), feedback.get("real_public_selection", {})
    pairs = comparison.get("real", {}).get("patients", {})
    population_matches = (set(old_real.get("patients", {})) == set(PATIENTS)
                          == set(new_real.get("patients", {})) == set(pairs))
    metrics = {}
    for metric in ("PCC", "Macro_AUC"):
        old = _number(old_gate.get("real_equal_patient_metrics", {}).get(metric))
        new = _number(new_gate.get("real_equal_patient_metrics", {}).get(metric))
        matched = population_matches and old_real.get("status") == new_real.get("status") == "completed"
        values = {"parent": [], "current": []}
        if matched:
            for patient in PATIENTS:
                paired = pairs[patient].get("metrics", {}).get(metric, {})
                if paired.get("status") != "paired":
                    matched = False
                    break
                for side, real in (("parent", old_real), ("current", new_real)):
                    value = _number(real["patients"][patient].get("candidate", {}).get(metric))
                    if value is None:
                        matched = False
                        break
                    if paired.get(side, {}).get("value") != value:
                        raise ValueError("Analysis patient pair disagrees with selected-parent feedback")
                    values[side].append(value)
                if not matched:
                    break
        if matched and old is not None and new is not None:
            for side, expected_mean in (("parent", old), ("current", new)):
                if not math.isclose(sum(values[side]) / len(PATIENTS), expected_mean,
                                    rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError("Analysis cohort mean disagrees with complete patient pairs")
            delta = new - old
        else:
            delta = None
        metrics[metric] = {
            "selected_parent": old, "current": new,
            "current_minus_selected_parent": delta,
            "current_minus_CopyKAT": _number(new_gate.get("real_equal_patient_improvements", {}).get(metric)),
            "status": "paired" if delta is not None else "unavailable",
        }
    result["real_cohort"] = {
        "status": "paired" if all(row["status"] == "paired" for row in metrics.values()) else "unavailable",
        "patients": list(PATIENTS),
        "weighting": "Unchanged equal-patient means; requires every existing paired patient summary",
        "metrics": metrics,
        "patient_comparisons": _patient_comparisons(old_real, new_real, pairs),
        "patient_comparison_interpretation": (
            "Assess a proposal's per-patient change against current_minus_selected_parent for that patient. "
            "CopyKAT noninferiority flags do not measure parent regression. H&E deltas are a third contrast "
            "within the current candidate, not changes from the selected parent. Each pair has its own status. "
            "A missing value is unknown. No new threshold, condition verdict, or acceptance rule is added."),
    }
    return result
