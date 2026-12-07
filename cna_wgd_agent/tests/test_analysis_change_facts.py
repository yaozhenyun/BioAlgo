from copy import deepcopy
import json
import pytest

from bioalgo.analysis_change_facts import analysis_change_facts
from bioalgo.campaign_evidence import paired_comparison
from bioalgo.copykat_cohort import cohort_policy, PATIENTS


def fixtures():
    def feedback(identity, parent, values, checks):
        patients = {pid: {"status": "completed",
                         "candidate": {"PCC": pcc, "Macro_AUC": auc},
                         "CopyKAT": {"PCC": .01, "Macro_AUC": .5}}
                    for pid, (pcc, auc) in zip(PATIENTS, values)}
        means = {m: sum(r["candidate"][m] for r in patients.values()) / 4
                 for m in ("PCC", "Macro_AUC")}
        return {
            "measurement_identity": {"candidate_id": identity, "parent_id": parent,
                                     "code_sha256": ("a" if identity == "parent" else "b") * 64},
            "gates": {"qualified": False, "policy": cohort_policy(), "checks": checks,
                      "per_seed": {"1": {"checks": {"negative_controls": checks["negative_controls"]}}},
                      "real_equal_patient_metrics": means,
                      "real_equal_patient_improvements": {"PCC": means["PCC"] - .01,
                                                         "Macro_AUC": means["Macro_AUC"] - .5}},
            "real_public_selection": {"status": "completed", "patients": patients},
        }
    old = feedback("parent", "seed", [(-.3, .44), (.56, .82), (.14, .67), (.03, .74)],
                   {"negative_controls": True, "real_P2_PCC_floor": False,
                    "real_he_measured_gain": False})
    new = feedback("current", "parent", [(.08, .51), (-.02, .54), (.11, .66), (.15, .65)],
                   {"negative_controls": False, "real_P2_PCC_floor": True,
                    "real_he_measured_gain": False, "new_unknown": False})
    comparison = paired_comparison({"id": "parent", "code": {"sha256": "a" * 64}},
                                   old, "current", new, current_code_sha256="b" * 64)
    return old, new, comparison


def test_positive_copykat_gap_cannot_become_parent_improvement():
    old, new, comparison = fixtures()
    original = deepcopy((old, new, comparison))
    result = analysis_change_facts(old, new, comparison)
    assert result["status"] == "available"
    assert result["real_cohort"]["status"] == "paired"
    metric = result["real_cohort"]["metrics"]["PCC"]
    assert metric["current_minus_CopyKAT"] > 0
    assert metric["current_minus_selected_parent"] < 0
    assert metric["selected_parent"] == old["gates"]["real_equal_patient_metrics"]["PCC"]
    assert metric["current"] == new["gates"]["real_equal_patient_metrics"]["PCC"]
    assert metric["current_minus_selected_parent"] == metric["current"] - metric["selected_parent"]
    assert result["newly_failed_checks"] == ["negative_controls"]
    assert result["newly_passed_checks"] == ["real_P2_PCC_floor"]
    assert result["checks"]["real_P2_PCC_floor"]["current"] is True
    assert result["checks"]["real_he_measured_gain"]["current"] is False
    assert result["checks"]["new_unknown"]["transition"] == "unavailable"
    assert result["per_seed"]["1"]["newly_failed_checks"] == ["negative_controls"]
    assert (old, new, comparison) == original
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("field", ["current_id", "current_code_sha256", "parent_id", "parent_code_sha256"])
def test_different_branch_or_code_cannot_supply_parent_facts(field):
    old, new, comparison = fixtures()
    comparison["identity"][field] = "other"
    with pytest.raises(ValueError, match="identity mismatch"):
        analysis_change_facts(old, new, comparison)


def test_missing_parent_identity_remains_unknown():
    old, new, comparison = fixtures()
    del old["measurement_identity"]
    result = analysis_change_facts(old, new, comparison)
    assert result["status"] == "unavailable"
    assert result["checks"] == {} and result["real_cohort"]["metrics"] == {}


@pytest.mark.parametrize("mode", ["missing_patient", "unpaired", "undefined"])
def test_no_partial_patient_average_is_promoted(mode):
    old, new, comparison = fixtures()
    if mode == "missing_patient":
        del comparison["real"]["patients"]["P9"]
    elif mode == "unpaired":
        comparison["real"]["patients"]["P9"]["metrics"]["PCC"]["status"] = "not_measured_or_undefined"
    else:
        old["real_public_selection"]["patients"]["P9"]["candidate"]["PCC"] = None
    metric = analysis_change_facts(old, new, comparison)["real_cohort"]["metrics"]["PCC"]
    assert metric["status"] == "unavailable"
    assert metric["current_minus_selected_parent"] is None
    assert metric["current_minus_CopyKAT"] > 0


@pytest.mark.parametrize("mode", ["parent_value", "current_value", "parent_mean", "current_mean"])
def test_inconsistent_pair_or_aggregate_is_rejected(mode):
    old, new, comparison = fixtures()
    if mode in ("parent_value", "current_value"):
        side = mode.split("_")[0]
        comparison["real"]["patients"]["P5"]["metrics"]["PCC"][side]["value"] = .99
    else:
        target = old if mode == "parent_mean" else new
        target["gates"]["real_equal_patient_metrics"]["PCC"] = .99
    with pytest.raises(ValueError, match="disagrees"):
        analysis_change_facts(old, new, comparison)


def test_policy_change_does_not_become_gate_regression_or_paired_mean():
    old, new, comparison = fixtures()
    new["gates"]["policy"]["real_mean_pcc_min"] = .01
    result = analysis_change_facts(old, new, comparison)
    assert result["same_policy"] is False
    assert result["newly_failed_checks"] == result["newly_passed_checks"] == []
    assert result["real_cohort"]["status"] == "unavailable"
    assert all(row["transition"] == "unavailable" for row in result["checks"].values())


def test_parent_change_facts_reach_actual_read_only_analyst_worker(tmp_path, monkeypatch):
    from pathlib import Path
    from bioalgo.workers import DeepAgentsWorker
    from test_analysis_submission import provider_for, tool_response
    old, new, comparison = fixtures()
    facts = analysis_change_facts(old, new, comparison)
    initial = {"parent_change_facts.json": json.dumps(facts), "candidate.py": "pass\n"}
    model = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return tool_response("json_action", "read_json",
                {"path": "/parent_change_facts.json",
                 "pointer": "/real_cohort/metrics/PCC"})
        text = json.dumps(payload["input"])
        assert "current_minus_selected_parent" in text
        assert str(facts["real_cohort"]["metrics"]["PCC"]["current_minus_selected_parent"]) in text
        return tool_response("json_action", "submit_analysis",
            {"content": "The paired parent comparison is negative despite the positive fixed-baseline gap."})
    monkeypatch.setattr(model, "_transport", transport)
    with model.role_budget("performance_analyst", max_requests=5, timeout_seconds=180):
        result = DeepAgentsWorker(model, "json_action", explicit_submission=True).run(
            "performance_analyst", "Read the supplied parent comparison before submitting.",
            tmp_path / "workers", required_artifacts=["analysis.md"], initial_files=initial)
    assert len(calls) == model.request_count == 2
    for name, text in initial.items():
        assert Path(result.workspace, name).read_text() == text
    assert Path(result.workspace, "analysis.md").exists()


def test_new_parent_fact_allowlist_does_not_allow_unrelated_input(tmp_path, monkeypatch):
    from bioalgo.workers import DeepAgentsWorker
    from test_analysis_submission import provider_for
    model = provider_for(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="Analyst initial files"):
        DeepAgentsWorker(model, "json_action", explicit_submission=True).run(
            "performance_analyst", "No model should be called.", tmp_path / "workers",
            required_artifacts=["analysis.md"], initial_files={"unrelated_private.json": "{}"})

def three_contrast_fixture():
    old, new, _ = fixtures()
    for data in (old, new):
        for row in data["real_public_selection"]["patients"].values():
            row["fixed_domain_verified"] = True
            row["scientific_status"] = "provisional"
            row["formal_ground_truth_accepted"] = False
        data["real_public_selection"]["patients"]["P6"]["CopyKAT"]["Macro_AUC"] = .70
    old["real_public_selection"]["patients"]["P6"]["candidate"]["Macro_AUC"] = .60
    new["real_public_selection"]["patients"]["P6"]["candidate"]["Macro_AUC"] = .65
    for data in (old, new):
        patients = data["real_public_selection"]["patients"]
        data["gates"]["real_equal_patient_metrics"]["Macro_AUC"] = sum(
            row["candidate"]["Macro_AUC"] for row in patients.values()) / 4
    new["real_public_selection"]["image_ablation"] = {
        "status": "completed", "patients": {"P6": {
            "status": "completed", "paired_inputs_verified": True,
            "with_he": {"Macro_AUC": .65}, "without_he": {"Macro_AUC": .66}}}}
    comparison = paired_comparison({"id": "parent", "code": {"sha256": "a" * 64}},
                                   old, "current", new, current_code_sha256="b" * 64)
    return old, new, comparison


def test_patient_improvement_baseline_gap_and_he_drop_remain_distinct():
    old, new, comparison = three_contrast_fixture()
    original = deepcopy((old, new, comparison))
    row = analysis_change_facts(old, new, comparison)["real_cohort"]["patient_comparisons"]["P6"]
    metric = row["metrics"]["Macro_AUC"]
    assert metric["current_minus_selected_parent"] == pytest.approx(.05)
    assert metric["current_minus_CopyKAT"] == pytest.approx(-.05)
    assert metric["current_with_he_minus_without_he"] == pytest.approx(-.01)
    assert metric["parent_pair_status"] == metric["CopyKAT_pair_status"] == metric["he_pair_status"] == "paired"
    assert row["scientific_status"] == "provisional"
    assert row["formal_ground_truth_accepted"] is False
    assert (old, new, comparison) == original


@pytest.mark.parametrize("missing", ["patient", "metric", "pair", "domain", "delta"])
def test_unavailable_parent_pair_does_not_promote_baseline_gap(missing):
    old, new, comparison = three_contrast_fixture()
    if missing == "patient":
        del comparison["real"]["patients"]["P6"]
    elif missing == "metric":
        old["real_public_selection"]["patients"]["P6"]["candidate"]["Macro_AUC"] = None
    elif missing == "pair":
        comparison["real"]["patients"]["P6"]["metrics"]["Macro_AUC"]["status"] = "unpaired"
    elif missing == "domain":
        old["real_public_selection"]["patients"]["P6"]["fixed_domain_verified"] = False
    else:
        comparison["real"]["patients"]["P6"]["metrics"]["Macro_AUC"]["delta"] = None
    row = analysis_change_facts(old, new, comparison)["real_cohort"]["patient_comparisons"]["P6"]["metrics"]["Macro_AUC"]
    assert row["parent_pair_status"] == "unavailable"
    assert row["current_minus_selected_parent"] is None
    assert row["current_minus_CopyKAT"] == pytest.approx(-.05)


@pytest.mark.parametrize("missing", ["pair_flag", "without_he", "ablation_status"])
def test_unverified_he_pair_remains_unknown_without_affecting_parent_pair(missing):
    old, new, comparison = three_contrast_fixture()
    ablation = new["real_public_selection"]["image_ablation"]
    if missing == "pair_flag":
        ablation["patients"]["P6"]["paired_inputs_verified"] = False
    elif missing == "without_he":
        ablation["patients"]["P6"]["without_he"]["Macro_AUC"] = None
    else:
        ablation["status"] = "failed"
    row = analysis_change_facts(old, new, comparison)["real_cohort"]["patient_comparisons"]["P6"]["metrics"]["Macro_AUC"]
    assert row["he_pair_status"] == "unavailable"
    assert row["current_with_he_minus_without_he"] is None
    assert row["current_minus_selected_parent"] == pytest.approx(.05)


@pytest.mark.parametrize("mismatch", ["delta", "he_current"])
def test_conflicting_patient_contrast_sources_are_rejected(mismatch):
    old, new, comparison = three_contrast_fixture()
    if mismatch == "delta":
        comparison["real"]["patients"]["P6"]["metrics"]["Macro_AUC"]["delta"] = -.05
    else:
        new["real_public_selection"]["image_ablation"]["patients"]["P6"]["with_he"]["Macro_AUC"] = .99
    with pytest.raises(ValueError, match="disagrees"):
        analysis_change_facts(old, new, comparison)


def test_patient_contrasts_reach_analyst_read_tool_without_input_changes(tmp_path, monkeypatch):
    from pathlib import Path
    from bioalgo.workers import DeepAgentsWorker
    from test_analysis_submission import provider_for, tool_response
    facts = analysis_change_facts(*three_contrast_fixture())
    initial = {"parent_change_facts.json": json.dumps(facts), "candidate.py": "pass\n"}
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return tool_response("json_action", "read_json", {
                "path": "/parent_change_facts.json",
                "pointer": "/real_cohort/patient_comparisons/P6/metrics/Macro_AUC"})
        data = json.dumps(payload["input"])
        assert all(key in data for key in (
            "current_minus_selected_parent", "current_minus_CopyKAT", "current_with_he_minus_without_he"))
        return tool_response("json_action", "submit_analysis",
                             {"content": "Parent improvement, baseline deficit and modality decline are distinct."})
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget("performance_analyst", max_requests=5, timeout_seconds=180):
        result = DeepAgentsWorker(provider, "json_action", explicit_submission=True).run(
            "performance_analyst", "Read patient contrasts.", tmp_path / "workers",
            required_artifacts=["analysis.md"], initial_files=initial)
    assert provider.request_count == 2
    assert (Path(result.workspace) / "parent_change_facts.json").read_text() == initial["parent_change_facts.json"]


def test_analyst_metric_packet_binds_exact_installed_scoring_functions():
    import ast, hashlib, json
    from pathlib import Path
    from bioalgo import copykat_campaign
    packet=json.loads(copykat_campaign.analysis_metric_sources())
    assert {r["function"] for r in packet["excerpts"]} == {"native_metrics", "matched_scores", "score_simulation"}
    for row in packet["excerpts"]:
        raw=Path(copykat_campaign.__file__).with_name(row["source_name"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==row["source_sha256"]
        source="\n".join(raw.decode().splitlines()[row["line_start"]-1:row["line_end"]])
        assert source==row["source"]
        node=ast.parse(source).body[0]
        assert isinstance(node,ast.FunctionDef) and node.name==row["function"]
    assert len(copykat_campaign.analysis_metric_sources()) < 16000
