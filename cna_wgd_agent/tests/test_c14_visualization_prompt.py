"""Actual failed C14 output: undefined domains must stay undefined in narration."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pytest
from bioalgo.visualization_contract import interpretation_prompt
from bioalgo import copykat_campaign as campaign, round_visualization
from bioalgo.util import read_json
from test_copykat_campaign_flow import framework
from test_copykat_multimodal_campaign import multimodal

FIXTURE = Path(__file__).parent / "fixtures/visualization_c14"

def context_text():
    raw = (FIXTURE / "context.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == json.loads((FIXTURE / "manifest.json").read_text())["context_sha256"]
    return raw.decode()

def summary(text):
    prompt = interpretation_prompt(text)
    assert len(prompt) < 16000
    return json.loads(prompt.split("Direct bounded evidence summary: ", 1)[1])

def decoded_row(summary, group, row):
    view = dict(zip(summary[group]["columns"], row))
    metadata = summary["real_metadata" if group == "real_measured" else "paired_metadata"]
    return {**dict(zip(metadata["columns"], metadata["rows"][view["metadata_index"]])), **view}

def test_actual_c14_null_pairs_and_full_real_failure_rows_are_preserved():
    raw = context_text()
    data = json.loads(raw)
    before = deepcopy(data)
    view = summary(raw)
    assert data == before
    assert view["qualification_status"] == "not_qualified"
    assert view["real_measured"]["included"] == view["real_measured"]["total"] == 42
    assert view["paired_he"]["included"] == view["paired_he"]["total"] == 14
    for source, row in zip(data["measured_summary"]["real"], view["real_measured"]["rows"]):
        decoded = decoded_row(view, "real_measured", row)
        assert view["metric_domain_catalog"][decoded["domain_index"]] == source["metric_domain_description"]
        assert decoded["status"] == source.get("measurement_status")
        for method in ("candidate", "CopyKAT"):
            assert decoded[method+"_metrics"] == [
                source["metrics"].get(method, {}).get(k) for k in view["metric_columns"]]
    for source, row in zip(data["measured_summary"]["paired_he"], view["paired_he"]["rows"]):
        decoded = decoded_row(view, "paired_he", row)
        assert view["metric_domain_catalog"][decoded["domain_index"]] is None
        assert decoded["measured"] is False and decoded["domain_verified"] is False
        assert decoded["unavailable_reason"] == source["unavailable_reason"]
        assert decoded["delta_metrics_with_minus_without"] == [None]*4
    assert view["figure_status"]["required_detail_status_counts"]["unavailable"] == 24
    assert view["figure_status"]["optional_detail_status_counts"]["unavailable"] == 240

@pytest.mark.parametrize("domains", [
    [None], [None, ""], [None, "z", "", "a"], ["z", "a"], ["", "a"],
])
def test_domain_catalog_preserves_null_empty_and_defined_values_deterministically(domains):
    data = {"measured_summary": {"paired_he": [
        {"id": str(i), "metric_domain_description": value,
         "paired_measurement_available": False, "pairing_domain_verified": False,
         "delta": {}, "unavailable_reason": "No comparable measurement"}
        for i, value in enumerate(domains)]}}
    first = summary(json.dumps(data))
    data["measured_summary"]["paired_he"].reverse()
    second = summary(json.dumps(data))
    assert first["metric_domain_catalog"] == second["metric_domain_catalog"]
    for row in first["paired_he"]["rows"]:
        d = decoded_row(first, "paired_he", row)
        assert first["metric_domain_catalog"][d["domain_index"]] == domains[int(d["id"])]
        assert d["measured"] is False
    assert None in first["metric_domain_catalog"] if None in domains else None not in first["metric_domain_catalog"]

def test_controller_continues_to_analysis_after_actual_c14_failed_measurement_context(multimodal, monkeypatch):
    fixture = multimodal
    fixture.options["image_gain"] = False  # Keep this mocked campaign scientifically unqualified.
    old_render = round_visualization.render_round_report
    seen = []
    def render(output, **kwargs):
        report = old_render(output, **kwargs)
        if kwargs["candidate_id"] == "round-001":
            report["worker_initial_files"]["report_context.json"] = context_text()
        return report
    monkeypatch.setattr(round_visualization, "render_round_report", render)
    old_run = campaign.DeepAgentsWorker.run
    def run(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        if role == "visualization_agent" and initial_files.get("report_context.json") == context_text():
            seen.append(role)
            view = json.loads(prompt.split("Direct bounded evidence summary: ", 1)[1])
            assert view["qualification_status"] == "not_qualified"
            assert view["paired_he"]["included"] == 14
            assert None in view["metric_domain_catalog"]
        return old_run(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
    monkeypatch.setattr(campaign.DeepAgentsWorker, "run", run)
    result = campaign.run_campaign(fixture.root, fixture.config, "c14-null-domain")
    assert result["status"] == "not_qualified", result
    assert seen == ["visualization_agent"]
    assert "performance_analyst" in fixture.roles
    index = read_json(result["visualizations"])
    row = next(r for r in index["reports"] if r["candidate_id"] == "round-001")
    assert row["interpretation"]["status"] == "completed"
    assert not fixture.replays and not fixture.verification_calls
