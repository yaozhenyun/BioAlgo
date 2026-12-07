import pytest

from bioalgo.campaign_limits import campaign_limits, RoundDeadline, RoundDeadlineExceeded


@pytest.mark.parametrize('config', [
    {'role_budgets': {'unknown': {}}},
    {'role_budgets': {'developer': {'max_requests': None}}},
    {'role_budgets': {'developer': {'max_requests': True}}},
    {'role_budgets': {'developer': {'timeout_seconds': 3601}}},
    {'model_submission_attempts': 4},
    {'review_repair_attempts': 3},
    {'proposal_revision_attempts': 3},
    {'consecutive_generation_failure_limit': None},
    {'research_synthesis_character_limit': True},
    {'research_synthesis_character_limit': 1999},
    {'research_synthesis_character_limit': 14001},
    {'round_timeout_seconds': 0},
])
def test_unbounded_or_unknown_work_limits_rejected(config):
    with pytest.raises(ValueError):
        campaign_limits(config)


def test_role_override_preserves_other_limits():
    limits = campaign_limits({'role_budgets': {'developer': {'max_requests': 20}}})
    assert limits['role_budgets']['developer'] == {'max_requests': 20, 'timeout_seconds': 900}
    assert limits['role_budgets']['code_reviewer']['max_requests'] == 12
    assert limits['review_repair_attempts'] == 1
    assert limits['proposal_revision_attempts'] == 1
    assert limits['research_synthesis_character_limit'] == 14000


def test_deadline_charges_elapsed_time_and_rejects_next_work():
    now = [100.]
    deadline = RoundDeadline(60, clock=lambda: now[0])
    assert deadline.execution_timeout(600) == 60
    now[0] = 141.
    assert deadline.execution_timeout(600) == 19
    now[0] = 160.
    with pytest.raises(RoundDeadlineExceeded):
        deadline.execution_timeout(600)
