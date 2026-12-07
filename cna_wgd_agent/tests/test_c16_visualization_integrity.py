"""Recorded C16 report errors, exact numeric binding, and honest bounded overflow."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pytest

from bioalgo.visualization_contract import CONTRACT_VERSION, NARRATIVE_SECTIONS, interpretation_prompt, _balanced_simulations
from bioalgo.visualization_submission import prepare_visualization_submission, validate_visualization_narrative
from bioalgo.workers import DeepAgentsWorker
from bioalgo.provider import ProviderError
from test_analysis_submission import provider_for, text_response, tool_response

FIXTURE = Path(__file__).parent / "fixtures/visualization_c16"


def saved(name):
    row = json.loads((FIXTURE / "manifest.json").read_text())[name]
    raw = (FIXTURE / row["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["sha256"]
    return raw.decode()


def narrative(first="No measured claim; interpretation limits remain."):
    return "\n\n".join("## " + title + "\n" + (first if i == 0 else "No additional measured claim.")
                       for i, title in enumerate(NARRATIVE_SECTIONS))


def brief(data):
    text = interpretation_prompt(json.dumps(data))
    serialized = text.split("Direct bounded evidence summary: ", 1)[1]
    assert len(serialized) <= 14500
    return json.loads(serialized)


@pytest.mark.parametrize(("name", "real_count", "pairs_count", "sim_count"), [
    ("seed", 42, 14, 120), ("round002", 42, 14, 120), ("round003", 29, 10, 0),
])
def test_recorded_c16_direct_vectors_preserve_every_real_pair_and_selected_simulation(
        name, real_count, pairs_count, sim_count):
    data = json.loads(saved(name))
    before = deepcopy(data)
    upgraded = {**data, "figure_contract_version": CONTRACT_VERSION}
    assert len(interpretation_prompt(json.dumps(upgraded))) < 16000
    summary = brief(data)
    assert "metric_value_catalog" not in summary
    assert summary["real_measured"]["included"] == summary["real_measured"]["total"] == real_count
    assert summary["paired_he"]["included"] == summary["paired_he"]["total"] == pairs_count
    assert summary["simulation_measured"]["included"] == min(sim_count, 6)
    assert summary["simulation_measured"]["total"] == sim_count
    for group, table, metadata in (("real", "real_measured", "real_metadata"),
                                    ("paired_he", "paired_he", "paired_metadata")):
        for source, row in zip(data["measured_summary"][group], summary[table]["rows"]):
            view = dict(zip(summary[table]["columns"], row))
            meta = dict(zip(summary[metadata]["columns"], summary[metadata]["rows"][view["metadata_index"]]))
            assert view["id"] == source["id"]
            if group == "real":
                assert [meta[k] for k in ("patient_id", "data_group", "paired_mode", "status", "phase")] == [
                    source.get(k) for k in ("patient_id", "data_group", "paired_mode", "measurement_status", "measurement_phase")]
                assert summary["metric_domain_catalog"][view["domain_index"]] == source.get("metric_domain_description", "")
                for method in ("candidate", "CopyKAT"):
                    assert view[method + "_metrics"] == [source["metrics"].get(method, {}).get(k) for k in summary["metric_columns"]]
            else:
                assert meta["measured"] == source.get("paired_measurement_available")
                assert meta["domain_verified"] == source.get("pairing_domain_verified")
                assert meta["unavailable_reason"] == source.get("unavailable_reason")
                assert summary["metric_domain_catalog"][meta["domain_index"]] == source.get("metric_domain_description", "")
                assert view["delta_metrics_with_minus_without"] == [source.get("delta", {}).get(k) for k in summary["metric_columns"]]
    selected = _balanced_simulations(data["measured_summary"]["simulation"])
    for source, row in zip(selected, summary["simulation_measured"]["rows"]):
        view = dict(zip(summary["simulation_measured"]["columns"], row))
        assert view["id"] == source["id"]
        for method in ("candidate", "CopyKAT"):
            assert view[method + "_metrics"] == [source["metrics"].get(method, {}).get(k) for k in summary["metric_columns"]]
    assert data == before


def test_recorded_misattribution_is_rejected_under_new_contract_without_rewriting_history():
    old = json.loads(saved("seed"))
    text = saved("misattributed_report")
    validate_visualization_narrative(text, json.dumps(old))  # Historical v2 contract only checked structure.
    data = {**old, "figure_contract_version": CONTRACT_VERSION}
    with pytest.raises(ValueError, match="Unbound numeric"):
        prepare_visualization_submission(text, json.dumps(data))
    assert old["figure_contract_version"] == "bioalgo-figures-v2"


def test_exact_bound_values_keep_case_method_domain_and_null_separate():
    data = json.loads(saved("seed"))
    data["figure_contract_version"] = CONTRACT_VERSION
    rows = data["measured_summary"]["real"]
    index = next(i for i, r in enumerate(rows) if r["id"] == "P6_vis_rep1-with_he")
    pointer = f"/measured_summary/real/{index}/metrics/candidate/PCC"
    sims = data["measured_summary"]["simulation"]
    negative = next(i for i, r in enumerate(sims) if r["id"] == "empirical_resample-no_cna-306108")
    missing = f"/measured_summary/simulation/{negative}/metrics/candidate/PCC"
    text = narrative("Current evidence: {{evidence:" + pointer + "}}. Negative control: {{evidence:" + missing + "}}.")
    rendered, receipt = prepare_visualization_submission(text, json.dumps(data))
    first, second = receipt["references"]
    assert first["value"] == 0.22628436348603412
    assert first["context"]["id"] == "P6_vis_rep1-with_he"
    assert first["context"]["metric_domain_description"] == rows[index]["metric_domain_description"]
    assert first["pointer"] == pointer and second["value"] is None
    assert second["context"]["scenario"] == "no_cna"
    assert "null (undefined / unavailable)" in rendered
    assert "0.16132020466896554" not in rendered
    assert receipt["rendered_sha256"] == hashlib.sha256(rendered.encode()).hexdigest()
    assert receipt["template_sha256"] == hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("bad", [
    "Candidate PCC = 0.9", "Case P6 is excellent", "There are 42 real records",
    "{{evidence:/measured_summary/real/-1/metrics/candidate/PCC}}",
    "{{evidence:/measured_summary/real/00/metrics/candidate/PCC}}",
    "{{evidence:/measured_summary/real/9999/metrics/candidate/PCC}}",
    "{{evidence:/measured_summary/real/0/metrics/candidate/MISSING}}",
    "{{evidence:/measured_summary/real/0/metrics}}",
    "{{evidence:/candidate_id}}", "[[case:unobserved-case]]", "[[figure:unobserved-figure]]",
    "{{evidence:/gates/x}", "CopyKAT = ０.９", "No-CNA PCC = 1e-3",
])
def test_unbound_numbers_invalid_references_and_unknown_identities_fail(bad):
    data = json.loads(saved("seed"))
    data["figure_contract_version"] = CONTRACT_VERSION
    with pytest.raises(ValueError):
        prepare_visualization_submission(narrative(bad), json.dumps(data))


def test_measured_zero_is_not_null_and_figure_case_refs_are_exact():
    data = {"figure_contract_version": CONTRACT_VERSION, "candidate_id": "round-test",
            "measured_summary": {"real": [{"id": "case-1", "metrics": {"candidate": {"PCC": 0.0}},
                                           "measurement_status": "measured", "metric_domain_description": "fixed"}]},
            "figure_inventory": [{"id": "figure-1", "type": "accuracy"}]}
    text = narrative("[[case:case-1]] in [[figure:figure-1]]: {{evidence:/measured_summary/real/0/metrics/candidate/PCC}}. RNA log2 units.")
    rendered, receipt = prepare_visualization_submission(text, json.dumps(data))
    assert "Case case-1" in rendered and "Figure figure-1" in rendered
    assert receipt["references"][-1]["value"] == 0.0
    assert "undefined" not in rendered


def test_oversized_metadata_has_explicit_source_only_fallback_and_preserves_source():
    data = json.loads(saved("seed"))
    for row in data["measured_summary"]["real"]:
        row["metric_domain_description"] = "Large domain " * 10000
    before = deepcopy(data)
    view = brief(data)
    assert view["brief_status"] == "oversized_metadata_read_source"
    assert view["real_measured"]["included"] == 0 and view["real_measured"]["total"] == 42
    assert view["paired_he"]["included"] == 0 and view["paired_he"]["total"] == 14
    assert view["simulation_measured"]["total"] == 120
    assert data == before


@pytest.mark.parametrize("backend", ["json_action", "native"])
def test_real_worker_saves_model_template_and_bound_output_separately(tmp_path, monkeypatch, backend):
    data = {"figure_contract_version": CONTRACT_VERSION, "candidate_id": "round-test",
            "coverage_summary": {"real_cases": 2}}
    packet = json.dumps(data)
    text = narrative("The recorded real-case count is {{evidence:/coverage_summary/real_cases}}.")
    provider = provider_for(tmp_path, monkeypatch)
    monkeypatch.setattr(provider, "_transport", lambda payload:
                        tool_response(backend, "submit_visualization", {"content": text}, "submit"))
    with provider.role_budget("visualization_agent", max_requests=3, timeout_seconds=600):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            "visualization_agent", "Interpret immutable evidence.", tmp_path / "workers",
            required_artifacts=["visualization.md"], initial_files={"report_context.json": packet})
    directory = Path(result.workspace)
    assert (directory / "visualization-template.md").read_text() == text
    rendered = (directory / "visualization.md").read_text()
    receipt = json.loads((directory / "visualization-bindings.json").read_text())
    assert receipt["packet_sha256"] == hashlib.sha256(packet.encode()).hexdigest()
    assert receipt["rendered_sha256"] == hashlib.sha256(rendered.encode()).hexdigest()
    assert receipt["references"][0]["value"] == 2
    assert "{{evidence:" not in rendered
    assert (directory / "report_context.json").read_text() == packet
    assert provider.request_count == 1


def test_real_worker_rejects_unbound_number_before_accepted_artifact(tmp_path, monkeypatch):
    packet = json.dumps({"figure_contract_version": CONTRACT_VERSION})
    provider = provider_for(tmp_path, monkeypatch)
    monkeypatch.setattr(provider, "_transport", lambda payload:
                        tool_response("json_action", "submit_visualization", {"content": narrative("PCC is 0.99")}, "submit"))
    with pytest.raises(ProviderError):
        with provider.role_budget("visualization_agent", max_requests=3, timeout_seconds=600):
            DeepAgentsWorker(provider, "json_action", explicit_submission=True).run(
                "visualization_agent", "Interpret.", tmp_path / "workers", required_artifacts=["visualization.md"],
                initial_files={"report_context.json": packet})
    assert not list((tmp_path / "workers").rglob("visualization.md"))
    assert not list((tmp_path / "workers").rglob("worker_result.json"))
