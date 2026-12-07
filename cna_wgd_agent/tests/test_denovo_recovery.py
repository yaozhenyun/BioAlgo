"""Offline regression for bounded fresh-design recovery; no live model or science."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.autonomy_seal import verify_events
from bioalgo.experiment_manager import CandidateArchive
from bioalgo.provider import ProviderError
from bioalgo.util import read_json, write_json, sha256
from test_copykat_campaign_flow import framework
from test_denovo_campaign import denovo


def install_reviews(monkeypatch, *, reject_count, failure=None, tamper=None):
    original = campaign.DeepAgentsWorker.run
    seen = {"ideas": [], "reviews": [], "developers": [], "literature": []}

    def scripted(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        files = dict(initial_files or {})
        if role == "idea_generator":
            seen["ideas"].append((str(output), files, prompt))
            if failure and len(seen["ideas"]) == 3:
                raise ProviderError(failure, "Fixture failure; do not continue another design round")
        if role == "developer":
            seen["developers"].append((str(output), files))
        result = original(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
        if role == "literature_researcher":
            seen["literature"].append(Path(result.workspace) / "literature-review.json")
        if role == "code_reviewer" and kwargs.get("review_scope") == "fresh_design":
            seen["reviews"].append((str(output), files))
            number = len(seen["reviews"])
            blocker = {
                "id": "range" if number == 1 else "empty_denominator",
                "kind": "missing_scientific_definition",
                "claim": "Fixture output-changing ambiguity " + str(number),
                "reason": "Different unspecified conventions give different outputs.",
                "limits": "Scripted control-flow evidence only; no measured result.",
                "citations": [{"path": "experiment.json",
                    "sha256": hashlib.sha256(files["experiment.json"].encode()).hexdigest(),
                    "json_pointer": "/specification/uncertainty"}],
            }
            review = {"blockers": [blocker] if number <= reject_count else [], "recommendations": []}
            path = write_json(Path(result.workspace) / "review.json", review)
            next(item for item in result.artifacts if item["path"] == str(path))["sha256"] = sha256(path)
            if kwargs.get("review_history_contract") is not None:
                from bioalgo.review_history import ReviewHistoryContext
                history = ReviewHistoryContext(files, kwargs["review_history_contract"], result.workspace)
                task = history.task(prompt)
                history.before_request([{"role": "user", "content": task}])
                history.after_response(SimpleNamespace(response_id="fixture-history"), SimpleNamespace(request_count=1), {})
                result.audit["review_history"] = history.summary()
            if number == 2 and tamper:
                if tamper == "literature":
                    seen["literature"][0].write_text("{}")
                elif tamper == "proposal":
                    # This is the actual model artifact, not the review workspace copy.
                    last_idea_dir = Path(seen["ideas"][-1][0])
                    (last_idea_dir / "design-proposal.json").write_text("{}")
        return result

    monkeypatch.setattr(campaign.DeepAgentsWorker, "run", scripted)
    return seen


def test_revised_design_new_blocker_can_continue_next_round_without_research_restart(denovo, monkeypatch):
    root, config, roles, _, inspected, _ = denovo
    config.update(max_rounds=3, proposal_revision_attempts=1)
    seen = install_reviews(monkeypatch, reject_count=2)
    result = campaign.run_campaign(root, config, "fresh-recovery")
    assert result["status"] == "qualified", result
    assert result["rounds"] == 2 and result["measured_candidate_count"] == 1
    assert len(seen["literature"]) == 1
    assert len(seen["reviews"]) == len(seen["ideas"]) == 3
    assert len(seen["developers"]) == 1
    assert "round-002-develop" in seen["developers"][0][0]
    assert seen["developers"][0][1]["candidate.py"] == ""
    assert "parent.py" not in seen["developers"][0][1]
    folder = root / "runs/fresh-recovery"
    rejected = read_json(folder / "round-001-fresh-design-rejected.json")
    assert rejected["measurement_status"] == "unimplemented_unscored"
    assert rejected["remaining_research_rounds"] == 2
    assert rejected["review"]["blockers"][0]["id"] == "empty_denominator"
    resumed = seen["ideas"][2][1]
    assert resumed["previous_design.json"] == Path(rejected["proposal_artifact"]["path"]).read_text()
    assert resumed["design_review.json"] == Path(rejected["review_artifact"]["path"]).read_text()
    assert "previous_design.json" in seen["ideas"][2][2]
    assert "design_review_citations.json" in resumed
    history = json.loads(seen["reviews"][2][1]["review_history_identity.json"])
    assert history["previous"]["attempted_candidate_id"] == "round-001"
    assert history["previous"]["revision"] == 1
    assert history["current"]["attempted_candidate_id"] == "round-002"
    assert history["current"]["revision"] == 0
    records = CandidateArchive(folder / "archive").records()
    assert [r["id"] for r in records] == ["round-002"]
    assert records[0]["parent_id"] is None
    assert "PRIOR_" not in json.dumps(inspected)
    events = [e for e in verify_events(folder) if e["event"] == "fresh_design_rejected"]
    assert len(events) == 1
    assert events[0]["payload"]["rejected_design"]["sha256"] == sha256(folder / "round-001-fresh-design-rejected.json")


@pytest.mark.parametrize("rounds", [1, 2, 5])
@pytest.mark.parametrize("revisions", [0, 1, 2])
def test_persistent_blockers_exhaust_only_configured_rounds_never_implement(denovo, monkeypatch, rounds, revisions):
    root, config, roles, _, _, _ = denovo
    config.update(max_rounds=rounds, proposal_revision_attempts=revisions)
    seen = install_reviews(monkeypatch, reject_count=99)
    result = campaign.run_campaign(root, config, "fresh-bounded")
    assert result["status"] == "not_qualified", result
    assert result["category"] == "proposal_review"
    assert result["rounds"] == result["attempted_rounds"] == rounds
    assert result["measured_candidate_count"] == 0
    assert len(seen["literature"]) == 1
    assert len(seen["ideas"]) == len(seen["reviews"]) == rounds * (revisions + 1)
    assert seen["developers"] == []
    assert len({name for name, *_ in seen["ideas"]}) == len(seen["ideas"])
    folder = root / "runs/fresh-bounded"
    assert not CandidateArchive(folder / "archive").records()
    failures = sorted(folder.glob("*-fresh-design-rejected.json"))
    assert len(failures) == rounds
    assert read_json(failures[-1])["remaining_research_rounds"] == 0
    assert all(read_json(f)["measurement_status"] == "unimplemented_unscored" for f in failures)


@pytest.mark.parametrize("category", ["network", "role_request_limit", "context_integrity"])
def test_non_review_failure_is_not_restarted_as_another_design_round(denovo, monkeypatch, category):
    root, config, _, _, _, _ = denovo
    config.update(max_rounds=5, proposal_revision_attempts=1, model_submission_attempts=1)
    seen = install_reviews(monkeypatch, reject_count=2, failure=category)
    result = campaign.run_campaign(root, config, "fresh-failure")
    assert result["status"] != "qualified"
    assert result["attempted_rounds"] == 2
    assert result["measured_candidate_count"] == 0
    assert len(seen["ideas"]) == 3 and len(seen["reviews"]) == 2
    assert seen["developers"] == []
    assert len(list((root / "runs/fresh-failure").glob("*-fresh-design-rejected.json"))) == 1


@pytest.mark.parametrize("target", ["literature", "proposal"])
def test_continuation_checks_original_artifacts_before_new_model_call(denovo, monkeypatch, target):
    root, config, _, _, _, _ = denovo
    config.update(max_rounds=5, proposal_revision_attempts=1)
    seen = install_reviews(monkeypatch, reject_count=2, tamper=target)
    result = campaign.run_campaign(root, config, "fresh-tamper")
    assert result["status"] != "qualified"
    assert result["measured_candidate_count"] == 0
    assert len(seen["ideas"]) == 2 and len(seen["reviews"]) == 2
    assert seen["developers"] == []
