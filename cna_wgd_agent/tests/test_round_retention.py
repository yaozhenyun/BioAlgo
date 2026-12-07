"""Storage decisions consume real frozen-policy assessors; no model or jobs."""
from copy import deepcopy
import pytest

from bioalgo.copykat_campaign_runtime import aggregate_feedback
from bioalgo.copykat_cohort import assess_cohort_campaign, assess_cohort_development
from bioalgo.copykat_multimodal import real_feedback_view
from bioalgo.round_retention import classify_round_retention
from bioalgo.supplemental_copykat import assess_supplemental_copykat
from test_copykat_cohort import cohort_evidence, synchronize_arms
from test_supplemental_copykat import rows as supplemental_rows


def feedback_fixture(*, he_delta=0., non_he_failure=False, supplemental=True):
    initial, real = cohort_evidence()
    synchronize_arms(real, delta=he_delta)
    rows = [dict(deepcopy(row), seed=seed) for seed in (123, 456) for row in initial]
    if non_he_failure:
        for row in rows:
            row["candidate"]["PCC"] = .45
    gate = assess_cohort_development(rows, real, seeds=[123, 456], semantics_passed=True)
    feedback = {"gates": gate, "development": aggregate_feedback(rows),
        "development_by_seed": {str(seed): aggregate_feedback([r for r in rows if r["seed"] == seed])
                                for seed in (123, 456)},
        "real_public_selection": real_feedback_view(real),
        "measurement_identity": {"candidate_id": "round-001", "code_sha256": "a" * 64, "parent_id": "seed"}}
    if supplemental:
        add_supplemental(feedback)
    return feedback, rows, real


def add_supplemental(feedback, *, fail=False):
    rows = supplemental_rows()
    if fail:
        for row in rows:
            row["candidate"]["PCC"] -= .001
    extra = assess_supplemental_copykat(rows)
    feedback["supplemental_copykat"] = {key: extra[key] for key in
        ("passed", "checks", "patient_metrics", "mean_deltas", "policy")}
    feedback["supplemental_real_development"] = {"status": "completed", "regions": [
        {"dataset_id": row["dataset_id"], "status": "completed", "scoring_status": "completed"} for row in rows]}
    feedback["supplemental_complete"] = extra["passed"]
    feedback["gates"]["checks"].update({"supplemental_copykat_" + key: value for key, value in extra["checks"].items()})
    feedback["gates"]["qualified"] = all(feedback["gates"]["checks"].values())


def classify(feedback, **kwargs):
    return classify_round_retention(feedback, scientific_status="not_qualified", terminal=True, **kwargs)


def test_only_measured_he_gains_are_basic_retained_without_rewriting_science():
    feedback, _, _ = feedback_fixture()
    original = deepcopy(feedback)
    result = classify(feedback, supplemental_required=True)
    assert result["classification"] == "basic_qualified", result
    assert result["retention"] == "keep_full" and result["basic_qualified"]
    assert not result["scientific_qualified"] and not result["cleanup_allowed"]
    assert {x["check"] for x in result["failed_checks"]} == {
        "real_he_measured_gain", "real_he_repeated_patient_gain", "all_development_seeds"}
    assert feedback == original and feedback["gates"]["qualified"] is False


def test_real_scientific_qualification_always_preserves_full_results():
    result = classify_round_retention({}, scientific_status="qualified", terminal=True)
    assert result["classification"] == "scientific_qualified"
    assert result["retention"] == "keep_full" and result["scientific_qualified"]
    assert not result["basic_qualified"] and not result["cleanup_allowed"]


@pytest.mark.parametrize("protection", ["selected_incumbent", "selected_parent", "active_stage"])
def test_complete_non_he_failure_is_protected_while_referenced(protection):
    feedback, _, _ = feedback_fixture(non_he_failure=True)
    result = classify(feedback, protected_reasons=[protection])
    assert result["classification"] == "defer_full" and not result["cleanup_allowed"]
    assert result["protected_reasons"] == [protection]


def test_complete_terminal_non_he_failure_can_keep_summary_only():
    feedback, _, _ = feedback_fixture(non_he_failure=True)
    original = deepcopy(feedback)
    result = classify(feedback)
    assert result["classification"] == result["retention"] == "summary_only_eligible", result
    assert result["cleanup_allowed"] and not result["basic_qualified"]
    assert not result["scientific_qualified"] and feedback == original


def test_material_he_harm_is_not_he_gain_only_basic_qualification():
    feedback, _, _ = feedback_fixture(he_delta=-.02)
    result = classify(feedback)
    assert result["classification"] == "summary_only_eligible", result
    assert not result["basic_qualified"]


def test_supplemental_acceptance_failure_is_measured_not_falsely_incomplete():
    feedback, _, _ = feedback_fixture()
    add_supplemental(feedback, fail=True)
    assert feedback["supplemental_complete"] is False
    result = classify(feedback, supplemental_required=True)
    assert result["classification"] == "summary_only_eligible", result
    assert not result["basic_qualified"]


@pytest.mark.parametrize("defect", [
    "missing_non_he_check", "unknown_check", "nonboolean", "missing_seed", "missing_seed_summary",
    "unknown_policy", "undefined_positive", "undefined_negative", "missing_real", "unpaired_he",
    "invalid_patient", "undefined_he_mean", "supplemental_missing", "supplemental_partial",
    "supplemental_undefined", "aggregate_false_without_child_failure", "malformed"])
def test_missing_invalid_or_unmeasured_evidence_never_becomes_cleanup_or_basic(defect):
    feedback, _, _ = feedback_fixture()
    if defect == "missing_non_he_check": feedback["gates"]["checks"].pop("empirical_nb_PCC")
    elif defect == "unknown_check": feedback["gates"]["checks"]["future_gate"] = False
    elif defect == "nonboolean": feedback["gates"]["checks"]["real_he_measured_gain"] = 0
    elif defect == "missing_seed": feedback["gates"]["per_seed"].pop("456")
    elif defect == "missing_seed_summary": feedback["development_by_seed"].pop("456")
    elif defect == "unknown_policy": feedback["gates"]["policy"]["version"] = "future-policy"
    elif defect == "undefined_positive":
        row = next(r for r in feedback["development"] if r["scenario"] == "cna")
        row["metrics"]["candidate"]["PCC"]["mean"] = None
    elif defect == "undefined_negative": feedback["development"][0]["negative_rmse"] = [None, None]
    elif defect == "missing_real": feedback.pop("real_public_selection")
    elif defect == "unpaired_he": feedback["real_public_selection"]["image_ablation"]["patients"]["P2"]["paired_inputs_verified"] = False
    elif defect == "invalid_patient": feedback["real_public_selection"]["patients"]["P2"]["candidate"]["PCC"] = float("nan")
    elif defect == "undefined_he_mean": feedback["gates"]["he_equal_patient_improvements"]["PCC"] = None
    elif defect == "supplemental_missing":
        for key in ("supplemental_copykat", "supplemental_real_development", "supplemental_complete"): feedback.pop(key)
    elif defect == "supplemental_partial": feedback["supplemental_real_development"]["status"] = "partial"
    elif defect == "supplemental_undefined": feedback["supplemental_copykat"]["patient_metrics"][0]["candidate"]["PCC"] = None
    elif defect == "aggregate_false_without_child_failure":
        feedback, _, _ = feedback_fixture(he_delta=.02)
        feedback["gates"]["checks"]["all_development_seeds"] = False
        feedback["gates"]["qualified"] = False
    else: feedback["real_public_selection"] = []
    result = classify(feedback, supplemental_required=True)
    assert result["classification"] == "defer_full", (defect, result)
    assert not result["basic_qualified"] and not result["cleanup_allowed"]


def test_only_he_checks_without_policy_and_measurements_cannot_fake_basic_status():
    result = classify({"gates": {"qualified": False, "checks": {"real_he_measured_gain": False}}})
    assert result["classification"] == "defer_full"


def test_active_round_or_unknown_scientific_outcome_never_cleans():
    feedback, _, _ = feedback_fixture(non_he_failure=True)
    for status, terminal in (("not_qualified", False), ("running", True), ("failed", True)):
        result = classify_round_retention(feedback, scientific_status=status, terminal=terminal)
        assert result["classification"] == "defer_full" and not result["cleanup_allowed"]


def test_passed_development_without_release_is_retained_pending():
    feedback, _, _ = feedback_fixture(he_delta=.02)
    assert feedback["gates"]["qualified"]
    result = classify(feedback)
    assert result["classification"] == "defer_full" and not result["scientific_qualified"]


def test_consumed_qualification_non_he_failure_cannot_be_hidden_by_development_he_only():
    feedback, _, real = feedback_fixture()
    initial, _ = cohort_evidence()
    for row in initial: row["candidate"]["PCC"] = .45
    final = assess_cohort_campaign(initial, real, seeds=[123], semantics_passed=True)
    extra = feedback["supplemental_copykat"]
    final["checks"].update({"supplemental_copykat_" + key: value for key, value in extra["checks"].items()})
    final["qualified"] = all(final["checks"].values())
    feedback["consumed_validation"] = {"gates": final, "feedback": aggregate_feedback(initial),
                                     "reference_capability": feedback["real_public_selection"]["reference_capability"]}
    result = classify(feedback)
    assert result["classification"] == "summary_only_eligible", result
    assert any(x["gate"] == "qualification" and x["check"] == "empirical_nb_PCC" for x in result["failed_checks"])


def test_incomplete_consumed_qualification_requires_full_retention():
    feedback, _, _ = feedback_fixture()
    feedback["consumed_validation"] = {"gates": None}
    result = classify(feedback)
    assert result["classification"] == "defer_full"


def test_optional_supplemental_is_not_invented_for_legacy_campaign():
    feedback, _, _ = feedback_fixture(supplemental=False)
    result = classify(feedback)
    assert result["classification"] == "basic_qualified", result
    assert classify(feedback, supplemental_required=True)["classification"] == "defer_full"
