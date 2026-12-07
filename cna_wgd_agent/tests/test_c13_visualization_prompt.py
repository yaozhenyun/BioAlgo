"""Actual C13 context regression; display/narration only, no scientific evaluation."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from bioalgo.visualization_contract import interpretation_prompt, _balanced_simulations

FIXTURE = Path(__file__).parent / "fixtures/visualization_c13"

def context():
    raw = (FIXTURE / "context.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == json.loads((FIXTURE / "manifest.json").read_text())["context_sha256"]
    return json.loads(raw)

def brief(data):
    prompt = interpretation_prompt(json.dumps(data))
    assert len(prompt) < 16000
    return json.loads(prompt.split("Direct bounded evidence summary: ", 1)[1])

def decoded_row(summary, group, row):
    view = dict(zip(summary[group]["columns"], row))
    metadata = summary["real_metadata" if group == "real_measured" else "paired_metadata"]
    return {**dict(zip(metadata["columns"], metadata["rows"][view["metadata_index"]])), **view}

def test_c13_all_real_values_and_domains_and_pairs_remain_in_direct_task():
    data = context()
    before = deepcopy(data)
    summary = brief(data)
    assert data == before
    real = summary["real_measured"]
    assert real["included"] == real["total"] == 42
    for source, row in zip(data["measured_summary"]["real"], real["rows"]):
        view = decoded_row(summary, "real_measured", row)
        assert all(view[k] == source.get(k) for k in ("id", "patient_id", "data_group", "paired_mode"))
        assert view["status"] == source.get("measurement_status")
        assert summary["metric_domain_catalog"][view["domain_index"]] == source["metric_domain_description"]
        for method in ("candidate", "CopyKAT"):
            assert view[method+"_metrics"] == [
                source["metrics"].get(method, {}).get(k) for k in summary["metric_columns"]]
    pairs = summary["paired_he"]
    assert pairs["included"] == pairs["total"] == 14
    for source, row in zip(data["measured_summary"]["paired_he"], pairs["rows"]):
        view = decoded_row(summary, "paired_he", row)
        assert view["id"] == source["id"]
        assert view["measured"] == source["paired_measurement_available"]
        assert view["domain_verified"] == source["pairing_domain_verified"]
        assert view["delta_metrics_with_minus_without"] == [
            source["delta"].get(k) for k in summary["metric_columns"]]
    assert "differ" in summary["separate_profile_domain_notice"]

def test_c13_optional_omission_is_distinct_from_two_required_missing_spatial_panels():
    status = brief(context())["figure_status"]
    assert status["required_detail_status_counts"]["unavailable"] == 2
    assert status["optional_detail_status_counts"]["unavailable"] == 240
    assert {(r["case_id"], r["type"]) for r in status["missing_required"]} == {
        ("supplemental-CHC-1L", "spatial"), ("supplemental-ICC-1L", "spatial")}

def test_c13_simulation_brief_spans_seeds_families_and_reference_modes_independently_of_scores():
    data = context()
    summary = brief(data)["simulation_measured"]
    assert summary["included"] == 6 and summary["total"] == 120
    rows = [dict(zip(summary["columns"], r)) for r in summary["rows"]]
    assert len({r["seed"] for r in rows}) == 3
    assert len({r["family"] for r in rows}) == 2
    assert {r["reference_mode"] for r in rows} == {"supplied", "inferred"}
    source = data["measured_summary"]["simulation"]
    before = [r["id"] for r in _balanced_simulations(source)]
    for row in source:
        row["metrics"] = {"candidate": {"PCC": -9999}, "negative_rmse": 1e99}
    assert [r["id"] for r in _balanced_simulations(list(reversed(source)))] == before

def test_unavailable_pair_is_not_turned_into_measured_he_gain():
    data = context()
    pair = data["measured_summary"]["paired_he"][0]
    pair.update(paired_measurement_available=False, pairing_domain_verified=False,
                delta={}, unavailable_reason="No paired domain")
    summary = brief(data)
    row = decoded_row(summary, "paired_he", summary["paired_he"]["rows"][0])
    assert row["measured"] is False and row["domain_verified"] is False
    assert row["unavailable_reason"] == "No paired domain"
    assert row["delta_metrics_with_minus_without"] == [None]*4
