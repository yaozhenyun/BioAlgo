"""Conservative storage classification; never changes scientific acceptance.

Only explicit H&E gain checks distinguish storage-basic qualification from
scientific qualification. Missing/invalid evidence and active references retain
all files. This module performs no filesystem mutations or deletion.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math

HE_GAIN_CHECKS = frozenset({"real_he_measured_gain", "real_he_repeated_patient_gain"})
_AGGREGATE = "all_development_seeds"
_SUPPLEMENTAL = "supplemental_copykat_"


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _policy_template(policy):
    from .copykat_protocol import POLICY as base, assess_campaign
    from .copykat_multimodal import POLICY as multimodal, assess_multimodal_campaign
    from .copykat_cohort import POLICY as cohort, RELATIVE_COPYKAT, cohort_policy, assess_cohort_campaign
    if policy == cohort_policy(RELATIVE_COPYKAT):
        return assess_cohort_campaign([], {}, seeds=[0], semantics_passed=False, policy=policy)
    for frozen, assessor in ((base, assess_campaign), (multimodal, assess_multimodal_campaign),
                             (cohort, assess_cohort_campaign)):
        if policy == frozen:
            return assessor([], {}, seeds=[0], semantics_passed=False)
    return None


def _supplemental_names(relative=False):
    if relative:
        from .copykat_cohort import supplemental_relative_check_names
        return supplemental_relative_check_names()
    from .supplemental_copykat import PATIENTS, METRICS
    base = {"complete_regions", "region_execution", "fixed_domain", "full_input_coverage",
            "defined_metrics", "source_patient_membership", "macro_auc_consistency", "five_patients",
            "mean_PCC_noninferiority", "mean_Macro_AUC_noninferiority"}
    return base | {patient + "_" + metric + "_noninferiority"
                   for patient in set(PATIENTS.values()) for metric in METRICS}


def _requires_complete(key):
    # These false checks conflate absent/invalid inputs with execution or identity
    # failures, so they cannot authorize destructive storage decisions.
    if key in {"complete_panel", "no_execution_failures", "semantics", "defined_positive_metrics",
               "coverage", "real_complete_patients", "real_he_complete_pairs",
               "real_reference_free_complete_cases", "real_reference_free_execution",
               "real_reference_free_coverage"}:
        return True
    if key.startswith("real_") and key.endswith(("_execution", "_metric_consistency", "_fixed_domain",
            "_coverage", "_primary_arm_identity", "_ablation_score_identity", "_paired")):
        return True
    return key.startswith(_SUPPLEMENTAL) and key[len(_SUPPLEMENTAL):] in {
        "complete_regions", "region_execution", "fixed_domain", "defined_metrics",
        "source_patient_membership", "macro_auc_consistency", "five_patients"}


def _inspect_gate(gate, label, *, supplemental, issues, failures, require_children):
    if not isinstance(gate, Mapping):
        issues.append(label + ": missing_gate")
        return None
    template = _policy_template(gate.get("policy"))
    if template is None:
        issues.append(label + ": unknown_or_changed_policy")
        return None
    checks = gate.get("checks")
    if not isinstance(checks, Mapping):
        issues.append(label + ": missing_checks")
        return None
    expected = set(template["checks"])
    children = gate.get("per_seed")
    if require_children:
        expected.add(_AGGREGATE)
    if supplemental:
        relative = gate['policy'].get('real_data_acceptance') is not None
        expected |= {_SUPPLEMENTAL + key for key in _supplemental_names(relative)}
    if set(checks) != expected:
        issues.append(label + ": incomplete_or_unknown_check_set")
    for key, value in checks.items():
        if type(key) is not str or type(value) is not bool:
            issues.append(label + ": non_boolean_check")
            continue
        if not value:
            failures.append({"gate": label, "check": key})
            if _requires_complete(key):
                issues.append(label + ": incomplete_or_invalid_" + key)
    if type(gate.get("qualified")) is not bool or gate["qualified"] != all(value is True for value in checks.values()):
        issues.append(label + ": qualified_check_inconsistency")
    planned, received = gate.get("planned_worlds"), gate.get("received_worlds")
    if type(planned) is not int or planned <= 0 or type(received) is not int or received != planned:
        issues.append(label + ": incomplete_world_inventory")
    means = gate.get("simulation_improvements", {})
    expected_means = {family + "_" + metric for family in gate["policy"]["simulation_families"]
                      for metric in ("PCC", "Macro_AUC")}
    if not isinstance(means, Mapping) or set(means) != expected_means or not all(_finite(v) for v in means.values()):
        issues.append(label + ": undefined_simulation_improvements")
    if "real_he_complete_pairs" in checks:
        he = gate.get("he_equal_patient_improvements")
        if not isinstance(he, Mapping) or set(he) != {"PCC", "Macro_AUC"} or not all(_finite(v) for v in he.values()):
            issues.append(label + ": undefined_he_improvements")
    if require_children:
        if not isinstance(children, Mapping) or not children:
            issues.append(label + ": missing_seed_gates")
        else:
            for seed, child in children.items():
                _inspect_gate(child, label + ".per_seed." + str(seed), supplemental=False,
                              issues=issues, failures=failures, require_children=False)
                if isinstance(child, Mapping) and isinstance(child.get("checks"), Mapping):
                    for key, value in checks.items():
                        if (key == "semantics" or key.startswith("real_")) and child["checks"].get(key) is not value:
                            issues.append(label + ": inconsistent_shared_" + key)
            if checks.get(_AGGREGATE) is not all(isinstance(c, Mapping) and c.get("qualified") is True for c in children.values()):
                issues.append(label + ": inconsistent_seed_aggregate")
            if type(planned) is int and all(isinstance(c, Mapping) and type(c.get("planned_worlds")) is int for c in children.values()):
                if sum(c["planned_worlds"] for c in children.values()) != planned:
                    issues.append(label + ": seed_world_count_mismatch")
    elif children is not None:
        issues.append(label + ": unexpected_nested_seed_gates")
    return template


def _inspect_aggregate(rows, policy, label, *, planned_per_group, issues):
    from .copykat_protocol import NEGATIVE_SCENARIOS
    if not isinstance(rows, list):
        issues.append(label + ": missing_scalar_measurements")
        return
    expected = {(f, s) for f in policy["simulation_families"] for s in policy["simulation_scenarios"]}
    keys = [(row.get("family"), row.get("scenario")) for row in rows if isinstance(row, Mapping)]
    if len(keys) != len(rows) or len(keys) != len(expected) or set(keys) != expected:
        issues.append(label + ": incomplete_scalar_groups")
        return
    for row in rows:
        if not isinstance(row.get("failures"), list) or row["failures"]:
            issues.append(label + ": execution_failure_or_missing_status")
        coverage = row.get("coverage")
        if not isinstance(coverage, list) or len(coverage) != planned_per_group or not all(_finite(v) for v in coverage):
            issues.append(label + ": undefined_coverage")
        if row["scenario"] in NEGATIVE_SCENARIOS:
            for metric in ("negative_rmse", "negative_altered_fraction"):
                values = row.get(metric)
                if not isinstance(values, list) or len(values) != planned_per_group or not all(_finite(v) for v in values):
                    issues.append(label + ": undefined_" + metric)
        else:
            for method in ("candidate", "CopyKAT"):
                values = row.get("metrics", {}).get(method, {})
                for metric in ("PCC", "Gain_AUC", "Loss_AUC", "Macro_AUC"):
                    value = values.get(metric, {})
                    if (not isinstance(value, Mapping) or not _finite(value.get("mean"))
                            or type(value.get("defined")) is not int or type(value.get("planned")) is not int
                            or value["defined"] != planned_per_group or value["planned"] != planned_per_group):
                        issues.append(label + ": undefined_positive_metric")


def _inspect_real(real, gate, label, issues):
    from .copykat_protocol import _valid_metrics
    if not isinstance(real, Mapping) or real.get("status") != "completed":
        issues.append(label + ": incomplete_real_measurement")
        return
    patients = gate["policy"].get("real_patients")
    if not patients:
        if not all(_valid_metrics(real.get(method)) for method in ("candidate", "CopyKAT")):
            issues.append(label + ": undefined_real_metrics")
        return
    observed = real.get("patients", {})
    if not isinstance(observed, Mapping) or set(observed) != set(patients):
        issues.append(label + ": incomplete_patient_inventory")
        return
    for patient in patients:
        item = observed[patient]
        if (not isinstance(item, Mapping) or item.get("status") != "completed"
                or not all(_valid_metrics(item.get(method)) for method in ("candidate", "CopyKAT"))):
            issues.append(label + ": undefined_patient_metrics")
    ablation = real.get("image_ablation", {})
    arms = ablation.get("patients", {}) if isinstance(ablation, Mapping) else {}
    if not isinstance(ablation, Mapping) or ablation.get("status") != "completed" or set(arms) != set(patients):
        issues.append(label + ": incomplete_he_pairs")
        return
    for patient in patients:
        item = arms[patient]
        if (not isinstance(item, Mapping) or item.get("status") != "completed"
                or item.get("paired_inputs_verified") is not True or item.get("morphology_kind") != "actual_he"
                or any(not _finite(item.get(arm, {}).get(metric))
                       for arm in ("with_he", "without_he") for metric in ("PCC", "Macro_AUC"))):
            issues.append(label + ": invalid_he_pair")
    reference = real.get("reference_capability", {})
    if not isinstance(reference, Mapping) or not isinstance(reference.get("checks"), Mapping):
        issues.append(label + ": missing_reference_capability")
    else:
        for key, value in reference["checks"].items():
            if gate["checks"].get("real_reference_free_" + key) is not value:
                issues.append(label + ": inconsistent_reference_capability")
        if not all(reference["checks"].get(key) is True for key in ("complete_cases", "execution", "coverage")):
            issues.append(label + ": incomplete_reference_measurement")
        # A failed accuracy/control flag needs finite scalar evidence; otherwise
        # a fail-closed boolean may denote unknown rather than measured failure.
        if not all(reference["checks"].get(key) is True for key in ("positive_accuracy", "negative_controls")):
            summary = reference.get("summary", {})
            count = summary.get("planned")
            groups = len(gate["policy"]["simulation_families"]) * len(gate["policy"]["simulation_scenarios"])
            if type(count) is not int or count <= 0 or count % groups:
                issues.append(label + ": missing_reference_counts")
            else:
                _inspect_aggregate(reference.get("metrics"), gate["policy"], label + ".reference",
                                   planned_per_group=count // groups, issues=issues)


def _inspect_supplemental(feedback, gate, issues):
    from .copykat_protocol import _valid_metrics
    from .supplemental_copykat import POLICY, PATIENTS, METRICS
    summary = feedback.get("supplemental_real_development")
    extra = feedback.get("supplemental_copykat")
    if not isinstance(summary, Mapping) or summary.get("status") != "completed":
        issues.append("supplemental: incomplete_measurement")
    else:
        rows = summary.get("regions")
        if (not isinstance(rows, list) or [row.get("dataset_id") for row in rows if isinstance(row, Mapping)] != POLICY["population"]
                or len(rows) != len(POLICY["population"])
                or any(row.get("status") != "completed" or row.get("scoring_status") != "completed" for row in rows)):
            issues.append("supplemental: incomplete_region_inventory")
    from .copykat_cohort import RELATIVE_COPYKAT, supplemental_relative_policy
    relative = gate['policy'].get('real_data_acceptance') == RELATIVE_COPYKAT
    expected_policy = supplemental_relative_policy() if relative else POLICY
    if not isinstance(extra, Mapping) or extra.get("policy") != expected_policy:
        issues.append("supplemental: missing_or_changed_policy")
        return
    checks = extra.get("checks", {})
    if (not isinstance(checks, Mapping) or set(checks) != _supplemental_names(relative)
            or any(type(v) is not bool for v in checks.values())
            or type(extra.get("passed")) is not bool or extra["passed"] != all(v is True for v in checks.values())):
        issues.append("supplemental: invalid_checks")
        return
    for key, value in checks.items():
        if gate["checks"].get(_SUPPLEMENTAL + key) is not value:
            issues.append("supplemental: gate_check_mismatch")
    patients = extra.get("patient_metrics")
    if (not isinstance(patients, list) or len(patients) != POLICY["patient_count"]
            or {p.get("patient_id") for p in patients if isinstance(p, Mapping)} != set(PATIENTS.values())):
        issues.append("supplemental: incomplete_patient_inventory")
    else:
        for patient in patients:
            if (not all(_valid_metrics(patient.get(method)) for method in ("candidate", "CopyKAT"))
                    or not all(_finite(patient.get("delta", {}).get(metric)) for metric in METRICS)):
                issues.append("supplemental: undefined_patient_metrics")
    if not all(_finite(extra.get("mean_deltas", {}).get(metric)) for metric in METRICS):
        issues.append("supplemental: undefined_mean_deltas")
    # supplemental_complete combines execution completion AND acceptance.
    if feedback.get("supplemental_complete") is not extra.get("passed"):
        issues.append("supplemental: completion_acceptance_mismatch")


def _classify(feedback, *, scientific_status, terminal, protected_reasons, supplemental_required):
    issues, failures = [], []
    protected = [str(reason) for reason in protected_reasons]
    result = {"schema_version": 1, "classification": "defer_full", "retention": "defer_full",
              "scientific_qualified": scientific_status == "qualified", "basic_qualified": False,
              "cleanup_allowed": False, "failed_checks": [], "reasons": [], "protected_reasons": protected}
    if scientific_status == "qualified":
        result.update(classification="scientific_qualified", retention="keep_full",
                      reasons=["Controller scientific qualification requires full retention."])
        return result
    if scientific_status != "not_qualified":
        issues.append("Scientific outcome is unfinished or unknown.")
    if terminal is not True:
        issues.append("Round still has active or unfinished work.")
    if protected:
        issues.append("Parent/incumbent or active-stage references require full retention.")
    if not isinstance(feedback, Mapping):
        result["reasons"] = issues + ["Missing complete scalar feedback."]
        return result
    try:
        encoded = json.dumps(feedback, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        result["feedback_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    except (TypeError, ValueError):
        issues.append("Feedback contains invalid or nonfinite values.")
    if feedback.get("measurement_scope", {}).get("status") == "stopped_after_input_contract_failure":
        issues.append("Measurement stopped at the input contract.")
    for key in ("syntax_or_revision_failure", "release_evidence_rejected", "supplemental_release_evidence_rejected",
                "delivery_replay_failure"):
        if feedback.get(key):
            issues.append("Unresolved operational or evidence failure: " + key)
    gate = feedback.get("gates")
    supplemental = bool(supplemental_required or any(key in feedback for key in
        ("supplemental_real_development", "supplemental_copykat", "supplemental_complete"))
        or isinstance(gate, Mapping) and any(str(k).startswith(_SUPPLEMENTAL) for k in gate.get("checks", {})))
    template = _inspect_gate(gate, "development", supplemental=supplemental,
                             issues=issues, failures=failures, require_children=True)
    if template is not None:
        children = gate.get("per_seed", {})
        by_seed = feedback.get("development_by_seed")
        if not isinstance(by_seed, Mapping) or not isinstance(children, Mapping) or set(by_seed) != set(children):
            issues.append("development: missing_or_inconsistent_seed_summaries")
        elif children:
            _inspect_aggregate(feedback.get("development"), gate["policy"], "development",
                               planned_per_group=len(children), issues=issues)
            for seed, rows in by_seed.items():
                _inspect_aggregate(rows, gate["policy"], "development.per_seed." + str(seed),
                                   planned_per_group=1, issues=issues)
        _inspect_real(feedback.get("real_public_selection"), gate, "development.real", issues)
        if supplemental:
            _inspect_supplemental(feedback, gate, issues)
        consumed = feedback.get("consumed_validation")
        if consumed is not None:
            if not isinstance(consumed, Mapping):
                issues.append("qualification: invalid_consumed_validation")
            else:
                final = consumed.get("gates")
                final_template = _inspect_gate(final, "qualification", supplemental=supplemental,
                    issues=issues, failures=failures, require_children=False)
                if final_template is not None:
                    _inspect_aggregate(consumed.get("feedback"), final["policy"], "qualification",
                                       planned_per_group=1, issues=issues)
                    real = dict(feedback.get("real_public_selection") or {})
                    if "real_patients" in final["policy"]:
                        real["reference_capability"] = consumed.get("reference_capability")
                    _inspect_real(real, final, "qualification.real", issues)
    result["failed_checks"] = failures
    if issues:
        result["reasons"] = sorted(set(issues))
        return result
    leaf_failures = [item for item in failures if item["check"] != _AGGREGATE]
    if leaf_failures and all(item["check"] in HE_GAIN_CHECKS for item in leaf_failures):
        result.update(classification="basic_qualified", retention="keep_full", basic_qualified=True,
                      reasons=["Only explicit H&E gain criteria failed; all other required measured checks passed.",
                               "Storage-basic qualification does not change scientific qualified=false."])
    elif leaf_failures:
        result.update(classification="summary_only_eligible", retention="summary_only_eligible", cleanup_allowed=True,
                      reasons=["Complete terminal measurements include non-H&E-gain acceptance failures.",
                               "Eligible only for a verified derived-file cleanup plan; retain code and scalar evidence."])
    else:
        result["reasons"] = ["Measured development gates passed, but scientific qualification/release is not confirmed."]
    return result


def classify_round_retention(feedback, *, scientific_status, terminal, protected_reasons=(),
                             supplemental_required=False):
    """Classify storage without changing scientific gates or touching files.

    scientific_status='qualified' must be the controller's actual release
    outcome, never a development-gate guess. terminal means this round has no
    active work. Supply parent/incumbent/stage references in protected_reasons.
    A later cleanup plan must bind the exact original code/design/scalar hashes.
    Malformed or unknown evidence always defers destructive storage decisions.
    """
    try:
        return _classify(feedback, scientific_status=scientific_status, terminal=terminal,
                         protected_reasons=protected_reasons, supplemental_required=supplemental_required)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return {"schema_version": 1, "classification": "defer_full", "retention": "defer_full",
                "scientific_qualified": scientific_status == "qualified", "basic_qualified": False,
                "cleanup_allowed": False, "failed_checks": [],
                "reasons": ["Malformed or unsupported evidence requires full retention."],
                "protected_reasons": list(protected_reasons) if isinstance(protected_reasons, (tuple, list)) else ["Invalid protection inventory"]}
