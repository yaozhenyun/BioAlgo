"""Exercise current archived development outcomes and preserve legacy scope."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import sys

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.campaign_limits import campaign_limits
from bioalgo.engineering_limits import scope
from bioalgo.workers import DeepAgentsWorker

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE.parents[2] / "cna_wgd_agent/tests"))
sys.path.insert(0, str(RELEASE.parent / "cna-wgd-stepanalyst-20261114-r1/tests"))
from test_analysis_submission import tool_response
from test_efficient_rounds import EFFICIENT, efficient_provider, inputs_for

G = runpy.run_path(str(RELEASE / "studio/planning_guidance.py"))
FACTS = RELEASE / "evidence/measured-feedback-source.json"


@pytest.fixture
def measured_history():
    receipt = json.loads(FACTS.read_text())
    data = {}
    for name, binding in receipt["files"].items():
        path = Path(binding["path"])
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == binding["sha256"]
        data[name] = json.loads(raw)
    row = data["archive"]
    assert data["decision"]["measurements"]["evidence"]["feedback"] == receipt["files"]["feedback"]
    view = campaign.archive_context([row], row["id"])
    return {r["id"]: r for r in view}, data


def test_reports_exact_measured_cross_stage_outcomes(measured_history):
    archive, data = measured_history
    entry = G["measured_development_diagnostics"](archive, data["comparison"], data["feedback"])
    assert entry["scope"] == "development"
    assert entry["code_sha256"] == data["archive"]["code"]["sha256"]
    assert entry["reference_free"]["cases"] == 60
    assert entry["reference_free"]["checks"] == {"coverage": True, "positive_accuracy": False, "negative_controls": False}
    assert entry["reference_free"]["no_cna_by_count_family"]["empirical_nb"]["mean_altered_fraction"] == pytest.approx(0.09069776031975742)
    assert entry["supplemental_copykat"]["PCC"]["paired_delta"] == pytest.approx(-0.035278087460156295)
    assert entry["supplemental_copykat"]["Macro_AUC"]["margin"] == pytest.approx(-0.04012591062500752)
    assert entry["wgd"]["by_reference"]["inferred"] == {
        "truth_clones": 72, "matched_clones": 2, "matched_abstained": 2, "finite_probabilities": 0,
    }
    assert entry["wgd"]["by_reference"]["supplied"]["finite_probabilities"] == 1
    assignment = entry["wgd"]["spot_assignment_by_reference"]
    for mode, assigned, empty in (("supplied", 1318, 3), ("inferred", 78, 12)):
        assert assignment[mode] == {
            "worlds": 24, "worlds_without_predicted_clones": empty,
            "eligible_pure_tumor_spots": 2288, "assigned_callable_pure_tumor_spots": assigned,
            "assignment_fraction": pytest.approx(assigned / 2288),
        }
    assert entry["wgd"]["auroc"] is None
    assert "qualification" not in json.dumps(entry, allow_nan=False)
    assert len(json.dumps(entry, separators=(",", ":"))) <= 2300


@pytest.mark.parametrize(
    "alter,missing",
    [
        ("unbound-reference", "reference_free"),
        ("unbound-supplemental", "supplemental_copykat"),
        ("wrong-wgd-source", "wgd"),
        ("wrong-wgd-identity", "wgd"),
        ("inconsistent-wgd-denominator", "wgd"),
    ],
)
def test_unverified_section_is_omitted_without_inventing_values(measured_history, alter, missing):
    archive, data = measured_history
    feedback = deepcopy(data["feedback"])
    if alter == "unbound-reference":
        feedback["real_public_selection"]["reference_capability"]["worlds"][0]["binding"]["candidate_sha256"] = "foreign"
    elif alter == "unbound-supplemental":
        feedback["supplemental_copykat"]["mean_deltas"]["PCC"] += 1
    elif alter == "wrong-wgd-source":
        feedback["stepwise_diagnostics"]["phase"] = "qualification"
    elif alter == "wrong-wgd-identity":
        feedback["stepwise_diagnostics"]["identity"]["candidate_sha256"] = "foreign"
    else:
        feedback["wgd"]["metrics"]["clones_planned"] += 1
    observed = G["measured_development_diagnostics"](archive, data["comparison"], feedback)
    assert missing not in observed
    assert observed["scope"] == "development"


@pytest.mark.parametrize("bad_case", ["missing", "wrong-candidate", "overcount", "duplicate"])
def test_wgd_does_not_show_incomplete_spot_assignment(measured_history, bad_case):
    archive, data = measured_history
    feedback = deepcopy(data["feedback"])
    cases = feedback["stepwise_diagnostics"]["cases"]
    case = next(c for c in cases if c["domain"] == "wgd")
    if bad_case == "missing":
        feedback["stepwise_diagnostics"]["cases"] = [c for c in cases if c is not case]
    elif bad_case == "wrong-candidate":
        case["identity"]["candidate_sha256"] = "foreign"
    elif bad_case == "overcount":
        case["clone_partition"]["assigned_callable_spots"] = case["clone_partition"]["eligible_spots"] + 1
    else:
        other = next(c for c in cases if c["domain"] == "wgd" and c is not case)
        case["case_id"] = other["case_id"]
    observed = G["measured_development_diagnostics"](archive, data["comparison"], feedback)
    assert observed["wgd"]["by_reference"]["inferred"]["matched_clones"] == 2
    assert "spot_assignment_by_reference" not in observed["wgd"]


def test_mismatched_candidate_or_checks_prevent_summary(measured_history):
    archive, data = measured_history
    for mutation in ("candidate", "check"):
        evidence = deepcopy(data["feedback"])
        if mutation == "candidate":
            evidence["measurement_identity"]["code_sha256"] = "wrong"
        else:
            evidence["gates"]["checks"]["real_reference_free_positive_accuracy"] = True
        assert G["measured_development_diagnostics"](archive, data["comparison"], evidence) is None


def test_actual_manager_receives_compact_diagnostics_only_in_default_scope(tmp_path, monkeypatch, measured_history):
    archive, data = measured_history
    row = data["archive"]
    role = "experiment_manager"
    provider = efficient_provider(tmp_path, monkeypatch)
    tool, artifacts, args, initial, _ = inputs_for(role)
    summary = G["measured_development_diagnostics"](archive, data["comparison"], data["feedback"])
    wire = json.dumps(summary, separators=(",", ":"), allow_nan=False)
    with G["install"](campaign):
        campaign.archive_context([row], row["id"])
        legacy = campaign.manager_request_prompt(row["id"], data["comparison"], data["feedback"])
        assert wire not in legacy
        with scope(EFFICIENT):
            prompt = campaign.manager_request_prompt(row["id"], data["comparison"], data["feedback"])
        assert prompt.count(wire) == 1

    def transport(payload):
        texts = [msg.get("content") for msg in payload["input"] if msg.get("role") == "user"]
        assert any(isinstance(text, str) and wire in text for text in texts)
        return tool_response("json_action", tool, args, "completed")

    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget(role, **campaign_limits({"engineering_limits": EFFICIENT})["role_budgets"][role]):
        result = DeepAgentsWorker(provider, "json_action", explicit_submission=True).run(
            role, prompt, tmp_path / "worker", required_artifacts=artifacts, initial_files=initial)
    assert provider.request_count == 1
    assert all((Path(result.workspace) / n).is_file() for n in artifacts)

SCENARIO_FACTS = RELEASE / "evidence/scenario-feedback-source.json"


def current_case_data(key):
    entry = json.loads(SCENARIO_FACTS.read_text())[key]
    raw = Path(entry["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
    return json.loads(raw)


def test_distinguishes_passing_no_cna_from_failed_transcriptional_controls():
    from bioalgo.reference_free_evidence import reference_world_feedback

    stage = current_case_data("parent_reference_stage")["result"]
    rows = [reference_world_feedback(row) for row in stage["rows"]]
    seeds = sorted({row["seed"] for row in rows})
    result = G["_reference_free_scenario_margins"](rows, seeds, stage["checks"])
    negatives = result["negative_controls_by_scenario"]
    assert negatives["no_cna"]["failed"] == negatives["nonidentifiable"]["failed"] == 0
    assert negatives["transcriptional"]["cases"] == negatives["transcriptional"]["failed"] == 6
    assert negatives["transcriptional"]["max_altered_fraction"] > 0.98
    assert negatives["transcriptional"]["max_log2_rmse"] > 0.91
    positives = result["positive_failures_by_scenario"]
    assert positives["cases_each"] == positives["failed"]["low_depth"] == 6
    assert positives["failed"]["cna"] == 3


@pytest.mark.parametrize("bad_case", ["duplicate", "measurement", "contradictory_gate"])
def test_scenario_margins_need_the_complete_verified_grid(measured_history, bad_case):
    _, data = measured_history
    cap = data["feedback"]["real_public_selection"]["reference_capability"]
    cases = deepcopy(cap["worlds"])
    checks = deepcopy(cap["checks"])
    if bad_case == "duplicate":
        cases[-1]["case_id"] = cases[0]["case_id"]
    elif bad_case == "measurement":
        case = next(row for row in cases if row["scenario"] == "no_cna")
        case["negative_controls"]["negative_altered_fraction"]["value"] = float("nan")
    else:
        checks["negative_controls"] = True
    seeds = sorted({row["seed"] for row in cases})
    assert G["_reference_free_scenario_margins"](cases, seeds, checks) is None


def test_manager_feedback_binds_empty_reference_by_mode_to_observed_candidate():
    record = current_case_data("denovo_archive")
    archive = {row["id"]: row for row in campaign.archive_context([record], record["id"])}
    feedback = current_case_data("denovo_feedback")
    cmp = current_case_data("denovo_comparison")
    result = G["measured_development_diagnostics"](archive, cmp, feedback)
    assert result["wgd"]["empty_reference_worlds_by_reference"] == {"supplied": 0, "inferred": 24}
    assert result["wgd"]["spot_assignment_by_reference"]["inferred"]["worlds_without_predicted_clones"] == 11
    assert result["wgd"]["by_reference"]["inferred"]["matched_clones"] == 2
    assert result["reference_free"]["positive_failures_by_scenario"]["failed"]["low_depth"] == 6
    assert len(json.dumps(result, separators=(",", ":"), allow_nan=False)) <= 2300
    invalid = deepcopy(feedback)
    invalid["stepwise_diagnostics"]["wgd_cascade_by_reference"]["inferred"]["empty_reference_cases"] -= 1
    checked = G["measured_development_diagnostics"](archive, cmp, invalid)
    assert "empty_reference_worlds_by_reference" not in checked["wgd"]
    assert checked["wgd"]["spot_assignment_by_reference"] == result["wgd"]["spot_assignment_by_reference"]


@pytest.mark.parametrize("backend", ["json_action", "native"])
def test_final_review_limits_wire_output_without_changing_initial_review(tmp_path, monkeypatch, backend):
    from bioalgo.workers import FINAL_REVIEW_OUTPUT_TOKENS, FINAL_REVIEW_REPORT, REVIEW_NAVIGATION_OUTPUT_TOKENS, REVIEW_GENERATION_TIMEOUT_SECONDS

    role = "code_reviewer"
    provider = efficient_provider(tmp_path, monkeypatch)
    tool, artifacts, args, initial, prompt = inputs_for(role)
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            assert payload.get("max_output_tokens") == REVIEW_NAVIGATION_OUTPUT_TOKENS
            source = next(iter(initial))
            return tool_response(backend, "read_batch", {"requests": [{"path": source}]}, "read")
        assert payload["max_output_tokens"] == FINAL_REVIEW_OUTPUT_TOKENS
        assert provider.reasoning_effort == "high"
        assert provider.generation_timeout == REVIEW_GENERATION_TIMEOUT_SECONDS
        assert FINAL_REVIEW_REPORT in json.dumps(payload, ensure_ascii=False)
        return tool_response(backend, tool, args, "submit")

    monkeypatch.setattr(provider, "_transport", transport)
    role_budget = dict(campaign_limits({"engineering_limits": EFFICIENT})["role_budgets"][role])
    role_budget["max_requests"] = 3
    with provider.role_budget(role, **role_budget):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            role, prompt, tmp_path / "worker", required_artifacts=artifacts, initial_files=initial)
    assert len(calls) == 2 and provider.request_count == 2
    assert provider.max_output_tokens is None and provider.generation_timeout is None
    assert json.loads((Path(result.workspace) / artifacts[0]).read_text()) == {"blockers": [], "recommendations": []}


def test_review_budget_preserves_lower_configured_bound_after_failure():
    from types import SimpleNamespace
    from bioalgo.workers import _worker_request

    def fail(inputs, **kwargs):
        assert provider.max_output_tokens == 9000
        assert provider.reasoning_effort == "high"
        raise RuntimeError("synthetic transport fault")

    provider = SimpleNamespace(reasoning_effort="max", generation_timeout=42,
                               max_output_tokens=9000, request=fail)
    with scope(EFFICIENT), pytest.raises(RuntimeError, match="synthetic transport fault"):
        _worker_request(provider, [], role="code_reviewer", review_submission=True)
    assert (provider.reasoning_effort, provider.generation_timeout, provider.max_output_tokens) == ("max", 42, 9000)
