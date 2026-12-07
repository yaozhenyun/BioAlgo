"""Bind finite WGD score counts to the observation-only review outputs."""
import json
from pathlib import Path

import pytest

from bioalgo import copykat_campaign

RELEASE = Path(__file__).resolve().parents[1]
RUNTIME = RELEASE.parents[1]
PREVIOUS_LAUNCH = RUNTIME / "launches/dual-review-probe-20261130-r1"
OLDER_LAUNCH = RUNTIME / "launches/dual-developer-output-20261130-r1"


@pytest.mark.parametrize("mode,suffix,clones,finite,retained", [
    ("supplied","application-probe",4,4,20),
    ("inferred","inferred-application-probe",3,0,0),
])
def test_review_reports_finite_scores_for_completed_clones(monkeypatch, mode, suffix, clones, finite, retained):
    launch = json.loads((PREVIOUS_LAUNCH / "launch.json").read_text())["invocation"]
    run_id = next(name for name in launch["run_ids"] if name.endswith("-denovo"))
    run = RUNTIME.parent / "external_runs/cna_wgd_agent" / run_id
    panel_file = run / "stages/wgd-development-panel/attempt-000/result.json"
    panel = json.loads(panel_file.read_text())
    stage = run / "stages" / ("round-001-review-" + suffix) / "attempt-000"
    archived = json.loads((stage / "result.json").read_text())
    application_file = stage / "application/application.json"
    application = json.loads(application_file.read_text())
    monkeypatch.setattr(copykat_campaign, "apply_candidate", lambda *args, **kwargs: application)
    monkeypatch.setattr(copykat_campaign, "paired_review_outputs", lambda *args, **kwargs: archived["paired_parent"])
    observed = copykat_campaign.review_execution_probe(
        panel, {}, application_file.parent, image=application["image"],
        limits={}, timeout=60, reference_mode=mode, parent_context=(run, {}),
    )
    assert {key:observed[key] for key in archived} == archived
    assert observed["emitted_clones"] == clones
    assert observed["retained_normal_reference_spots"] == retained
    assert observed["finite_wgd_scores"] == finite


def test_review_leaves_failed_probe_scores_unmeasured(monkeypatch):
    launch = json.loads((OLDER_LAUNCH / "launch.json").read_text())["invocation"]
    run_id = next(name for name in launch["run_ids"] if name.endswith("-denovo"))
    run = RUNTIME.parent / "external_runs/cna_wgd_agent" / run_id
    panel = json.loads((run / "stages/wgd-development-panel/attempt-000/result.json").read_text())
    stage = run / "stages/round-001-review-inferred-application-probe/attempt-000"
    archived = json.loads((stage / "result.json").read_text())
    application_file = stage / "application/application.json"
    application = json.loads(application_file.read_text())
    monkeypatch.setattr(copykat_campaign, "apply_candidate", lambda *args, **kwargs: application)
    observed = copykat_campaign.review_execution_probe(
        panel, {}, application_file.parent, image=application["image"],
        limits={}, timeout=60, reference_mode="inferred",
    )
    assert observed == archived
    assert "finite_wgd_scores" not in observed
