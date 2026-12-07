"""Offline regression for authoritative planning contracts; no model or Docker calls."""
import json
from pathlib import Path

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.campaign_planning import proposal_revision_prompt
from bioalgo.copykat_cohort import cohort_policy
from bioalgo.provider import ProviderError
from bioalgo.util import read_json, sha256, write_json
from test_copykat_campaign_flow import framework


BIN_REQUIREMENTS = (
    "B=len(bin_ids)",
    "relative_cna is floating log2_relative_expression (spots, B)",
    "callable_mask is boolean (spots, B)",
    "Aggregate observed gene evidence onto the supplied bins early",
    "Do not create a full spot-by-gene CNA prediction merely to average it at save time",
    "All newly generated candidates and repairs must follow this bin contract",
)


@pytest.mark.parametrize("retry_first_submission,genes_per_bin", [(False, 25), (True, 50)])
def test_campaign_delivers_same_full_contract_to_planner_revision_and_reviewer(
    framework, monkeypatch, retry_first_submission, genes_per_bin
):
    root, config, roles, _ = framework
    config.update(max_rounds=1, proposal_revision_attempts=1,
                  model_submission_attempts=2, genes_per_bin=genes_per_bin)
    original_worker = campaign.DeepAgentsWorker.run
    original_contract = campaign.campaign_candidate_contract
    rendered, managers, reviewers = [], [], []

    def render(*args, **kwargs):
        value = original_contract(*args, **kwargs)
        rendered.append(value)
        return value

    def scripted(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        if role == "experiment_manager":
            managers.append((prompt, dict(initial_files), kwargs.get("evidence")))
            if retry_first_submission and len(managers) == 1:
                raise ProviderError("model_output", "Fixture: retry the same planning submission")
        result = original_worker(self, role, prompt, output, required_artifacts,
                                 initial_files=initial_files, **kwargs)
        if role == "code_reviewer" and "candidate.py" not in initial_files:
            reviewers.append(prompt)
            if len(reviewers) == 1:
                path = Path(result.workspace) / "review.json"
                write_json(path, {"blockers": ["Fixture: revise the proposed mechanism"],
                                  "recommendations": []})
                result.artifacts[0]["sha256"] = sha256(path)
        return result

    monkeypatch.setattr(campaign, "campaign_candidate_contract", render)
    monkeypatch.setattr(campaign.DeepAgentsWorker, "run", scripted)
    result = campaign.run_campaign(root, config, "planner-contract-fixture")
    assert result["status"] == "not_qualified"  # Mocked control flow only.
    assert len(rendered) == 1
    contract = rendered[0]
    assert f"{genes_per_bin} consecutive genes per bin" in contract
    assert len(managers) == 2 + int(retry_first_submission)
    assert len(reviewers) == 2
    for prompt, initial, evidence in managers:
        assert prompt.count(contract) == 1
        assert all(requirement in prompt for requirement in BIN_REQUIREMENTS)
        assert len(prompt) < 40000
        assert len(evidence) <= 24000
        assert "task_contract.md" not in initial  # Inline delivery needs no new reader permission.
    assert "proposal_review.json" not in managers[0][1]
    assert "proposal_review.json" in managers[-1][1]
    assert "Pre-implementation review requires a revised experiment" in managers[-1][0]
    if retry_first_submission:
        assert "Previous submission was rejected" in managers[1][0]
    assert all(prompt.count(contract) == 1 for prompt in reviewers)
    assert roles.count("developer") == 1
    folder = root / "runs" / result["run_id"]
    receipts = sorted((folder / "stages").glob("round-001-plan*/complete.json"))
    assert len(receipts) == 2
    assert all(read_json(path)["inputs_sha256"] for path in receipts)


@pytest.mark.parametrize("require_exploration", [False, True])
def test_optional_contract_preserves_legacy_helper_and_exact_contract(require_exploration):
    kwargs = {"require_exploration": require_exploration}
    legacy = campaign.manager_request_prompt("seed", {}, {}, **kwargs)
    assert legacy == campaign.manager_request_prompt("seed", {}, {}, contract=None, **kwargs)
    contract = "Authoritative contract: Unicode Ω; preserve this exact text and newline.\nEND"
    supplied = campaign.manager_request_prompt("seed", {}, {}, contract=contract, **kwargs)
    assert supplied.count(contract) == 1
    assert supplied.endswith(legacy)
    assert ("Your next action must be explore" in supplied) is require_exploration


def test_full_cohort_supplemental_contract_fits_without_competing_with_research_brief():
    supplemental = {
        "candidate_execution_limits": {"memory_limit": "16g", "cpu_limit": 2},
        "candidate_timeout_seconds": 1800, "maximum_dense_entries": 200000000,
        "copykat_baseline": "frozen/manifest.json",
    }
    contract = campaign.campaign_candidate_contract(cohort_policy(), 600) + campaign.supplemental_candidate_contract(supplemental)
    base = campaign.manager_request_prompt("seed", {}, {}, contract=contract)
    review = {"blockers": ["A complete review remains in its immutable file. " * 500],
              "recommendations": []}
    revised = proposal_revision_prompt(base, review)
    brief = campaign.bounded_research_brief("R" * 22000, "L" * 15170)
    assert len(brief) == 24000
    assert all(requirement in base for requirement in BIN_REQUIREMENTS)
    assert base.count(contract) == revised.count(contract) == 1
    assert len(base) < 40000 and len(revised) < 40000
    assert len(revised) + len(brief) < 180000
    assert "Supplemental release additionally requires" in base
