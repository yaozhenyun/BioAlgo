"""Check request routing without model calls or acceptance changes."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from bioalgo.campaign_limits import RoundModelBudget, campaign_limits
from bioalgo.copykat_campaign import _model_stage_request_budget
from bioalgo.provider import ProviderError


RELEASE = Path(__file__).resolve().parents[1]
FUNCTION = _model_stage_request_budget
TAG = "round-003"


@pytest.fixture
def campaign():
    cfg = yaml.safe_load((RELEASE / "dual.yaml").read_text())
    provider = SimpleNamespace(request_count=0, records=[], engineering_limits=cfg["engineering_limits"])
    return provider, campaign_limits(cfg)["role_budgets"]


def test_exact_incident_exhausts_current_budget_and_new_policy_keeps_stage_capacity(campaign):
    provider, roles = campaign
    incident = json.loads((RELEASE / "evidence/request-starvation-source.json").read_text())
    budget = RoundModelBudget(provider, TAG)
    assert budget.max_requests == 96
    assert budget.max_model_seconds == 7200
    for stage, recorded in incident["stages"].items():
        role = "code_reviewer" if "review" in stage else "developer" if stage == "develop" else "experiment_manager"
        assert budget.stage_budget(roles[role])["max_requests"] == recorded["max_requests"]
        provider.request_count += recorded["physical_requests"]
    assert budget.stage_budget(roles["developer"])["max_requests"] == 1
    provider.request_count += incident["review-repair-1"]["physical_requests"]
    with pytest.raises(ProviderError, match="Shared research-round model request budget exhausted"):
        budget.stage_budget(roles["code_reviewer"])

    provider.request_count = 0
    # A stage exercising its entire allocation leaves these minimum later allowances.
    for stage, role, expected in (
        ("plan", "experiment_manager", 20),
        ("proposal-review", "code_reviewer", 16),
        ("plan-revision-1", "experiment_manager", 10),
        ("proposal-review-revision-1", "code_reviewer", 8),
        ("develop", "developer", 16),
        ("review", "code_reviewer", 6),
        ("review-repair-1", "developer", 10),
        ("review-after-repair-1", "code_reviewer", 4),
    ):
        actual = FUNCTION(budget, TAG + "-" + stage, roles[role], has_review_repair=True)
        assert actual["max_requests"] == expected
        assert actual["timeout_seconds"] == 7200
        provider.request_count += expected
    assert budget.snapshot()["physical_requests"] == 90
    assert FUNCTION(budget, TAG + "-analysis", roles["performance_analyst"],
                    has_review_repair=True)["max_requests"] == 6


@pytest.mark.parametrize("prefix", ["", "clarification-1-"])
def test_reservation_keeps_more_requests_after_revision_while_initial_roles_remain_available(campaign, prefix):
    provider, roles = campaign
    budget = RoundModelBudget(provider, TAG)
    provider.request_count = 40  # Recorded initial plan and review requests.
    cap = FUNCTION(budget, TAG + "-" + prefix + "plan-revision-1", roles["experiment_manager"],
                   has_review_repair=True)
    assert cap["max_requests"] == 6
    provider.request_count += cap["max_requests"]
    cap = FUNCTION(budget, TAG + "-" + prefix + "proposal-review-revision-1", roles["code_reviewer"],
                   has_review_repair=True)
    assert cap["max_requests"] == 8
    provider.request_count += cap["max_requests"]
    cap = FUNCTION(budget, TAG + "-" + prefix + "develop", roles["developer"], has_review_repair=True)
    assert cap["max_requests"] == 16
    assert roles["developer"]["max_requests"] == 32


def test_unrevised_and_non_joint_paths_preserve_original_caps(campaign):
    provider, roles = campaign
    budget = RoundModelBudget(provider, TAG)
    provider.request_count = 36
    cap = FUNCTION(budget, TAG + "-develop", roles["developer"], has_review_repair=True)
    assert cap["max_requests"] == 34 and roles["developer"]["max_requests"] == 32
    provider.request_count = 80
    untouched = budget.stage_budget(roles["developer"])
    assert FUNCTION(budget, TAG + "-develop", roles["developer"], has_review_repair=False) == untouched
    assert FUNCTION(budget, "round-002-develop", roles["developer"], has_review_repair=True) == untouched


def test_request_reservation_preserves_existing_deadline_and_low_budget_handling(campaign):
    provider, roles = campaign
    budget = RoundModelBudget(provider, TAG)
    provider.request_count = 95
    assert FUNCTION(budget, TAG + "-review", roles["code_reviewer"], has_review_repair=True)["max_requests"] == 1
    provider.records.append({"event": "request_end", "latency_seconds": 7200})
    with pytest.raises(ProviderError, match="Shared research-round model time budget exhausted"):
        FUNCTION(budget, TAG + "-review", roles["code_reviewer"], has_review_repair=True)


def test_initial_de_novo_keeps_existing_joint_total(campaign):
    provider, roles = campaign
    budget = RoundModelBudget(provider, "round-001", fresh_design=True)
    assert budget.max_requests == 144
    assert budget.max_model_seconds == 10800
    assert FUNCTION(budget, "denovo-ideas", roles["idea_generator"], has_review_repair=True) == roles["idea_generator"]


def test_initial_plan_can_leave_enough_for_repair_and_re_review_after_measured_round_five(campaign):
    provider, roles = campaign
    incident = json.loads((RELEASE / "evidence/request-starvation-round-five.json").read_text())
    old = incident["requests_by_stage"]
    assert sum(old.values()) + incident["repair_requests"] == 96
    budget = RoundModelBudget(provider, "round-005")
    provider.request_count = 20 + 16
    assert FUNCTION(budget, "round-005-develop", roles["developer"],
                    has_review_repair=True)["max_requests"] >= old["develop"]
    provider.request_count += old["develop"]
    review = FUNCTION(budget, "round-005-review", roles["code_reviewer"], has_review_repair=True)
    assert review["max_requests"] == 10
    provider.request_count += review["max_requests"]
    repair = FUNCTION(budget, "round-005-review-repair-1", roles["developer"], has_review_repair=True)
    assert repair["max_requests"] == 10
    assert repair["max_requests"] >= incident["repair_requests"] + 2
    provider.request_count += repair["max_requests"]
    re_review = FUNCTION(budget, "round-005-review-after-repair-1", roles["code_reviewer"], has_review_repair=True)
    assert re_review["max_requests"] == 4
    provider.request_count += re_review["max_requests"]
    assert budget.snapshot()["physical_requests"] == 90
    assert FUNCTION(budget, "round-005-analysis", roles["performance_analyst"],
                    has_review_repair=True)["max_requests"] == 6
    assert budget.max_requests == 96
