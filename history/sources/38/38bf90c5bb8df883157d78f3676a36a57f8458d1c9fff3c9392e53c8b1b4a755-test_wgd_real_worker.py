"""Real installed worker graphs with scripted provider responses; no network or candidate execution."""
from dataclasses import asdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import sys
sys.path.insert(0,"/opt/bioalgo/cna_wgd_agent/tests")
import pytest

from bioalgo.copykat_campaign import validate_review_artifact
from bioalgo.denovo_campaign import fresh_initial_design
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from bioalgo import wgd_task
from test_analysis_submission import provider_for, tool_response, bound_tools
from test_denovo_campaign import design, literature


@pytest.mark.parametrize("backend", ["native", "json_action"])
@pytest.mark.parametrize("review_accepts_revision", [True, False], ids=["revised-design-accepted", "blocker-persists"])
def test_fresh_design_blocker_revision_and_developer_order_with_real_workers(
        tmp_path, monkeypatch, backend, review_accepts_revision):
    provider = provider_for(tmp_path, monkeypatch)
    stages, state, stage_results, review_documents = [], {}, [], []
    idea_count = review_count = 0
    blocker = {
        "id": "missing_abstention_rule",
        "kind": "missing_scientific_definition",
        "claim": "ABSTENTION_RULE_REQUIRED",
        "citations": [],
        "reason": "NO_EXPLICIT_RULE names abstention without defining which observations remain callable.",
        "limits": "A missing definition is a design blocker; no code or measured performance exists."
    }

    def transport(payload):
        state["calls"] += 1
        count, role = state["calls"], state["role"]
        tools = bound_tools(payload, backend)
        evidence = json.dumps(payload["input"])
        assert "JOINT CNA + WGD TASK" in evidence
        assert "clone_coverage_min" in evidence
        assert not tools & {"execute", "task", "probe_source"}
        if role == "literature_researcher":
            if count == 1:
                return tool_response(backend, "read_file", {"file_path": "/sources/index.json"}, "sources")
            assert "PMID:3" in evidence
            return tool_response(backend, "submit_literature", {"content": json.dumps(literature())}, "literature")
        if role == "idea_generator":
            if count == 1:
                path = "/design_review.json" if state["revision"] else "/literature-review.json"
                return tool_response(backend, "read_file", {"file_path": path}, "idea-evidence")
            document = design()
            document["specification"]["uncertainty"] = "NO_EXPLICIT_RULE"
            if state["revision"]:
                assert "ABSTENTION_RULE_REQUIRED" in evidence
                document["specification"]["uncertainty"] = "MASK_WHEN_UNCERTAIN: exclude missing input calls; retain finite eligible calls."
            else:
                assert "Evidence is uncertain" in evidence
            return tool_response(backend, "submit_ideas", {"content": json.dumps(document)}, "ideas")
        if role == "code_reviewer":
            assert not any(name.endswith(".py") for name in state["initial"])
            if count == 1:
                return tool_response(backend, "read_file", {"file_path": "/experiment.json"}, "review-design")
            marker = "MASK_WHEN_UNCERTAIN" if state["revision"] else "NO_EXPLICIT_RULE"
            assert marker in evidence
            accepted = bool(state["revision"] and review_accepts_revision)
            current_blocker = deepcopy(blocker)
            current_blocker["citations"] = [{"path": "experiment.json",
                "sha256": hashlib.sha256(state["initial"]["experiment.json"].encode()).hexdigest(),
                "json_pointer": "/specification/uncertainty"}]
            document = {"blockers": [] if accepted else [current_blocker], "recommendations": []}
            review_documents.append(document)
            return tool_response(backend, "submit_review", {"document": document}, "review")
        assert role == "developer"
        assert review_accepts_revision and review_documents[-1]["blockers"] == []
        assert state["initial"]["candidate.py"] == ""
        assert "parent.py" not in state["initial"]
        if count == 1:
            return tool_response(backend, "read_file", {"file_path": "/experiment.json"}, "accepted-design")
        assert "MASK_WHEN_UNCERTAIN" in evidence
        if count == 2:
            return tool_response(backend, "write_file", {"file_path": "/candidate.py",
                "content": "# Scripted graph fixture, not a scientific candidate.\nvalue = 1\n"}, "write-candidate")
        assert count == 3
        return tool_response(backend, "submit_candidate",
            {"design_content": "Accepted revised design fixture; no scientific or measured performance claim."}, "candidate")

    monkeypatch.setattr(provider, "_transport", transport)

    def model_stage(tag, role, prompt, artifacts, *, initial=None, context=None, validator=None, review_scope=None, review_history_contract=None):
        prompt = wgd_task.worker_prompt(role,prompt)
        nonlocal idea_count, review_count
        if role == "idea_generator":
            revision = idea_count
            idea_count += 1
            if revision:
                assert "design_review.json" in initial and "previous_design.json" in initial
                assert "ABSTENTION_RULE_REQUIRED" in initial["design_review.json"]
        elif role == "code_reviewer":
            revision = review_count
            review_count += 1
        else:
            revision = 0
        if role == "developer":
            assert review_count == 2 and review_documents[-1]["blockers"] == []
        stages.append(role)
        state.clear()
        state.update(role=role, revision=revision, initial=dict(initial or {}), calls=0)
        scoped = {}
        if review_scope is not None:
            from bioalgo.design_review import design_review_packet
            packet, contract = design_review_packet(initial)
            prompt += packet
            scoped = {"review_scope": review_scope, "review_input_contract": contract}
        if review_history_contract is not None:
            assert role == 'code_reviewer' and revision == 1
            assert 'ABSTENTION_RULE_REQUIRED' in initial['previous_review.json']
            assert 'NO_EXPLICIT_RULE' in initial['previous_review_proposal.json']
            scoped['review_history_contract'] = review_history_contract
        with provider.role_budget(role, max_requests=8, timeout_seconds=120):
            result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
                role, prompt, tmp_path / tag, required_artifacts=artifacts,
                initial_files=initial, evidence=context, **scoped)
        result = asdict(result)
        stage_results.append(result)
        if review_scope:
            from bioalgo.design_review import validate_design_review_result
            validate_design_review_result(result, contract, initial)
        if review_history_contract is not None:
            from bioalgo.review_history import validate_review_history_result
            validate_review_history_result(result, review_history_contract, initial)
        if validator is not None:
            validator(result)
        return result

    arguments = dict(contract=wgd_task.contract("Define reference-free RNA/H&E dataflow and callable-mask units."),
        context={"sources": ["PMID:1", "PMID:2", "PMID:3"]},
        source_files={"sources/index.json": json.dumps({"sources": ["PMID:1", "PMID:2", "PMID:3"]})},
        source_ids={"PMID:1", "PMID:2", "PMID:3"}, brief={"task": "fixture"},
        validate_review=validate_review_artifact, review_attempts=1)
    if review_accepts_revision:
        outcome = fresh_initial_design(model_stage, **arguments)
        assert outcome["proposal"]["parent_id"] is None and outcome["proposal"]["action"] == "denovo"
        assert outcome["proposal"]["specification"]["uncertainty"].startswith("MASK_WHEN_UNCERTAIN")
        generated = Path(outcome["generated"]["workspace"])
        assert generated.joinpath("candidate.py").read_text().endswith("value = 1\n")
        assert generated.joinpath("design.md").read_text().startswith("Accepted revised design fixture")
        assert stages == ["literature_researcher", "idea_generator", "code_reviewer",
                          "idea_generator", "code_reviewer", "developer"]
        assert provider.request_count == 13
    else:
        with pytest.raises(ProviderError) as error:
            fresh_initial_design(model_stage, **arguments)
        assert error.value.category == "proposal_review"
        assert stages == ["literature_researcher", "idea_generator", "code_reviewer",
                          "idea_generator", "code_reviewer"]
        assert not list(tmp_path.rglob("candidate.py"))
        assert provider.request_count == 10
    assert len(review_documents) == 2 and [row["id"] for row in review_documents[0]["blockers"]] == [blocker["id"]]
    review_results = [item for item in stage_results if Path(item["workspace"]).joinpath("review.json").exists()]
    saved_first = json.loads(Path(review_results[0]["workspace"]).joinpath("review.json").read_text())
    assert saved_first == review_documents[0]
    for item in review_results:
        validations = [entry for binding in item["audit"]["effective_model_bindings"]
                       for entry in binding.get("review_submission_validation", [])]
        assert [entry["accepted"] for entry in validations] == [True]
        assert item["audit"]["requests_used"] == 2
