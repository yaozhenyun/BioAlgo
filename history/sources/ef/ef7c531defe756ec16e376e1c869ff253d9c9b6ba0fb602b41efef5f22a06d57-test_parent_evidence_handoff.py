"""Reproduce the source-bound historical-parent inputs at the native role boundary."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from bioalgo import planning_start
from bioalgo.workers import DeepAgentsWorker, dual_development_context


RELEASE = Path(__file__).resolve().parents[1]
ORIGINAL_RUN = "studio-20261205T103909Z-c02d2ea8-parent"

def test_parent_planner_accepts_the_actual_previously_blocked_input(tmp_path, monkeypatch):
    archive = RELEASE.parents[2] / "external_runs/cna_wgd_agent" / ORIGINAL_RUN
    stage = archive / "stages/round-001-plan-submission-0/attempt-000"
    assert "read-only archive" in json.loads((stage / "failure.json").read_text())["reason"]
    prior = next((stage / "workers").glob("session_*"))
    documents = {str(p.relative_to(prior)):p.read_text() for p in prior.rglob("*") if p.is_file()}
    package = json.loads((RELEASE / "evidence/strong-parent.json").read_text())
    documents["strong_parent_development.json"] = json.dumps(package)
    prompt, files = dual_development_context("parent", 1, "experiment_manager", "Plan", documents)
    assert package["source_sha256"] in prompt and "strong_parent_development.json" not in files
    class ReachedPlanningNavigation(Exception):
        pass
    def stop_after_native_validation(registry, archive, source_index):
        assert registry and archive and source_index
        raise ReachedPlanningNavigation()
    monkeypatch.setattr(planning_start, "planning_start_packet", stop_after_native_validation)
    worker = DeepAgentsWorker(SimpleNamespace(configured=True), "json_action", explicit_submission=True)
    with pytest.raises(ReachedPlanningNavigation):
        worker.run("experiment_manager", prompt, tmp_path, required_artifacts=["experiment.json","experiment-evidence.json"], initial_files=files)


def test_source_bound_evidence_adds_no_input_file_to_any_implementation_role():
    package = json.loads((RELEASE / "evidence/strong-parent.json").read_text())
    for role in ("experiment_manager", "developer", "code_reviewer"):
        original = {"existing.json":"{}", "strong_parent_development.json":json.dumps(package)}
        prompt, submitted = dual_development_context("parent", 1, role, "Proceed", original)
        assert submitted == {"existing.json":"{}"} and len(original)==2
        assert package["source_sha256"] in prompt
        assert "reuse_inferred_normal_mask" in prompt
        fresh, inputs = dual_development_context("denovo", 1, role, "Proceed", {"existing.json":"{}"})
        assert package["source_sha256"] not in fresh and inputs == {"existing.json":"{}"}
