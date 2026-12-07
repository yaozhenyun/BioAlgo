"""A replay of the native controller's round request allocation."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bioalgo.campaign_limits import RoundModelBudget
from bioalgo.copykat_campaign import _model_stage_request_budget
from bioalgo.provider import ProviderError


STAGED = Path(__file__).resolve().parents[1]
SOURCE = STAGED / 'evidence/stage-budget-source.json'


def budget(round_id, *, multiplier=4, fresh_design=False):
    provider = SimpleNamespace(
        request_count=0, records=[], engineering_limits={
            'mode': 'unrestricted', 'context_target_characters': 120000,
            'context_hard_characters': None, 'planning_pacing': True, 'efficient_rounds': True,
            'model_budget_multiplier': multiplier,
        },
    )
    return RoundModelBudget(provider, round_id, fresh_design=fresh_design)


def stage_allowance(round_budget, stage, requests, *, repair=True):
    return _model_stage_request_budget(
        round_budget, round_budget.round_id + '-' + stage,
        {'max_requests': requests, 'timeout_seconds': 7200, 'unrestricted': True},
        has_review_repair=repair,
    )


def observed_usage(lane):
    binding = json.loads(SOURCE.read_text())
    receipt = json.loads(Path(binding['v80_observation']).read_text())
    return receipt['engineering'][lane]


def test_parent_round_keeps_analysis_capacity():
    run = budget('round-005')
    observed = observed_usage('parent')
    assert observed['usage']['max_requests'] == run.max_requests == 96
    caps = [('plan', 24), ('proposal-review', 20), ('plan-revision-1', 24),
            ('proposal-review-revision-1', 20), ('develop', 32), ('review', 20),
            ('review-repair-1', 32), ('review-after-repair-1', 20)]
    previous_observed_total = 0
    for index, (stage, requested) in enumerate(caps):
        recorded_total = observed['stage_totals'][run.round_id + '-' + stage]['used']
        observed_requests = recorded_total - previous_observed_total
        previous_observed_total = recorded_total
        if index == 0:
            assert stage_allowance(run, stage, requested)['max_requests'] == 20
            assert observed_requests == 22
            modeled_requests = 20
        elif index == 1:
            assert stage_allowance(run, stage, requested)['max_requests'] == 16
            assert observed_requests == 18
            modeled_requests = 16
        else:
            assert stage_allowance(run, stage, requested)['max_requests'] >= observed_requests
            modeled_requests = observed_requests
        run.provider.request_count += modeled_requests
    assert observed['stage_totals']['round-005-review-after-repair-1']['remaining'] == 2
    assert run.provider.request_count == 90
    assert stage_allowance(run, 'analysis', 20)['max_requests'] == 6


def test_denovo_development_uses_shared_capacity_without_spending_reserve():
    run = budget('round-004')
    observed = observed_usage('denovo')
    assert observed['stage_totals']['round-004-proposal-review']['used'] == 41
    assert observed['usage']['by_role']['developer'] == 32
    run.provider.request_count += stage_allowance(run, 'plan', 24)['max_requests']
    run.provider.request_count += stage_allowance(run, 'proposal-review', 20)['max_requests']
    assert run.snapshot()['remaining_requests'] == 60
    available = stage_allowance(run, 'develop', 32)['max_requests']
    assert available == 34
    run.provider.request_count += available
    assert run.snapshot()['remaining_requests'] == 26
    assert stage_allowance(run, 'review', 20)['max_requests'] == 6


def test_review_repair_and_visualization_share_only_unprotected_requests():
    run = budget('round-005')
    run.provider.request_count = 76
    assert stage_allowance(run, 'review-repair-1', 32)['max_requests'] == 10
    run.provider.request_count += 10
    assert stage_allowance(run, 'review-after-repair-1', 20)['max_requests'] == 4
    assert stage_allowance(run, 'visualization', 12)['max_requests'] == 4
    run.provider.request_count += 4
    with pytest.raises(ProviderError, match='Remaining round requests are reserved for analysis'):
        stage_allowance(run, 'visualization', 12)
    assert stage_allowance(run, 'analysis', 20)['max_requests'] == 6


@pytest.mark.parametrize('stage, requested, expected', [
    ('clarification-1-plan', 24, 20), ('clarification-1-proposal-review', 20, 16),
    ('clarification-1-develop', 32, 36), ('ordinary-other-stage', 12, 12),
])
def test_stage_aliases(stage, requested, expected):
    run = budget('round-005')
    assert stage_allowance(run, stage, requested)['max_requests'] == expected


def test_legacy_and_no_repair_paths_keep_their_original_limits():
    run = budget('round-005', multiplier=1)
    assert run.max_requests == 24
    assert stage_allowance(run, 'plan', 6)['max_requests'] == 6
    assert stage_allowance(run, 'proposal-review', 5)['max_requests'] == 5
    assert stage_allowance(run, 'develop', 8)['max_requests'] == 4
    assert stage_allowance(run, 'review-repair-1', 8)['max_requests'] == 8
    run = budget('round-005')
    assert stage_allowance(run, 'plan', 24, repair=False)['max_requests'] == 24
    assert stage_allowance(run, 'develop', 32, repair=False)['max_requests'] == 32


def test_role_clock_and_whole_round_hard_limits_still_apply():
    run = budget('round-005')
    run.provider.records.append({'event': 'request_end', 'latency_seconds': 7000})
    assert stage_allowance(run, 'develop', 32)['timeout_seconds'] == 200
    run.provider.request_count = 95
    assert stage_allowance(run, 'develop', 32)['max_requests'] == 1
    assert stage_allowance(run, 'review-after-repair-1', 20)['max_requests'] == 1
    run.provider.request_count += 1
    with pytest.raises(ProviderError, match='Shared research-round model request budget exhausted'):
        stage_allowance(run, 'analysis', 20)
