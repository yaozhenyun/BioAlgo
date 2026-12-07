"""Reach the analyst graph with the handoff that stopped the prior campaign."""

import json
from pathlib import Path
from types import SimpleNamespace

import deepagents
import pytest
from deepagents.middleware import summarization

from bioalgo import workers
from bioalgo.feedback_paging import feedback_initial_files
from bioalgo.research_workflow import analyst_figure_inputs

NAME = "wgd_mechanism_observations.json"
ROOT = Path("/opt/bioalgo")
LAUNCH = ROOT / "runtime/launches/dual-reference-reachability-20261130-r1"


class GraphReady(Exception):
    pass


@pytest.fixture()
def archived_handoff():
    invocation = json.loads((LAUNCH / "launch.json").read_text())["invocation"]
    run_id, = (value for value in invocation["run_ids"] if value.endswith("-denovo"))
    run = ROOT / "external_runs/cna_wgd_agent" / run_id
    feedback = json.loads((run / "round-002-feedback.json").read_text())
    report = json.loads(
        (run / "stages/round-002-figures/attempt-000/result.json").read_text()
    )
    observations = feedback["wgd"]["mechanism_observations"]
    assert observations["status"] == "observed"
    assert observations["candidate_sha256"] == feedback["measurement_identity"]["code_sha256"]
    initial = {
        NAME: json.dumps(observations, separators=(",", ":")),
        **feedback_initial_files(feedback),
    }
    assembled = analyst_figure_inputs(initial, feedback, report)
    assert assembled[NAME] == initial[NAME]
    assert "feedback.json" in assembled
    assert any(name.startswith("feedback.part-") for name in assembled)
    return assembled


def test_measured_analyst_handoff_reaches_read_only_graph(archived_handoff, tmp_path, monkeypatch):
    analyst_profiles = []

    def capture_profile(name, profile):
        if name != "bioalgo_performance_analyst":
            return
        analyst_profiles.append(profile)
        assert {"execute", "task", "write_file", "edit_file", "delete"} <= profile.excluded_tools
        assert not profile.general_purpose_subagent.enabled

    def capture_graph(**options):
        assert len(analyst_profiles) == 1
        snapshot = options["backend"].read(NAME)
        assert json.loads(snapshot.file_data["content"]) == json.loads(archived_handoff[NAME])
        assert "submit_analysis" in {tool.name for tool in options["tools"]}
        raise GraphReady()

    monkeypatch.setattr(deepagents, "register_harness_profile", capture_profile)
    monkeypatch.setattr(deepagents, "create_deep_agent", capture_graph)
    monkeypatch.setattr(workers, "responses_chat_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(summarization, "create_summarization_middleware", lambda *args: None)
    worker = workers.DeepAgentsWorker(SimpleNamespace(configured=True), explicit_submission=True)
    with pytest.raises(GraphReady):
        worker.run("performance_analyst", "Read the measured results.", tmp_path,
                   required_artifacts=["analysis.md"], initial_files=archived_handoff)


@pytest.mark.parametrize("unknown", ["wgd_mechanism_observations.extra.json",
                                    "unexpected/wgd_mechanism_observations.json", "analysis.md"])
def test_analyst_still_rejects_unlisted_initial_file(archived_handoff, tmp_path, unknown):
    worker = workers.DeepAgentsWorker(SimpleNamespace(configured=True), explicit_submission=True)
    with pytest.raises(ValueError, match="Analyst initial files must be read-only"):
        worker.run("performance_analyst", "Read the measured results.", tmp_path,
                   required_artifacts=["analysis.md"],
                   initial_files={**archived_handoff, unknown: "{}"})
    assert not list(tmp_path.iterdir())
