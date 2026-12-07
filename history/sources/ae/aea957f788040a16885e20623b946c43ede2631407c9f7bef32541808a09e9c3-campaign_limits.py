"""Controller-owned finite work limits, separate from scientific acceptance."""
import time
from .engineering_limits import validate, unrestricted, current


ROLE_BUDGET_FAILURES = frozenset({'role_request_limit', 'role_deadline'})
DEFAULT_ROLE_BUDGETS = {
    'researcher': {'max_requests': 2, 'timeout_seconds': 180},
    'literature_researcher': {'max_requests': 8, 'timeout_seconds': 600},
    'idea_generator': {'max_requests': 8, 'timeout_seconds': 600},
    'experiment_manager': {'max_requests': 8, 'timeout_seconds': 300},
    'developer': {'max_requests': 24, 'timeout_seconds': 900},
    'code_reviewer': {'max_requests': 12, 'timeout_seconds': 600},
    'performance_analyst': {'max_requests': 12, 'timeout_seconds': 600},
    'visualization_agent': {'max_requests': 4, 'timeout_seconds': 180},
}


def campaign_limits(config):
    engineering = validate(config.get('engineering_limits'))
    if engineering is not None:
        limits = {
            'role_budgets': {role: {'max_requests': None, 'timeout_seconds': None, 'unrestricted': True}
                             for role in DEFAULT_ROLE_BUDGETS},
            **{name: None for name in ('model_submission_attempts', 'review_repair_attempts',
                'proposal_revision_attempts', 'consecutive_generation_failure_limit',
                'research_synthesis_character_limit', 'round_timeout_seconds',
                'seed_timeout_seconds', 'qualification_timeout_seconds')}
        }
        if engineering.get('planning_pacing'):
            limits.update(model_submission_attempts=2, proposal_revision_attempts=2, review_repair_attempts=2)
        if engineering.get('efficient_rounds'):
            requests = {'researcher': 3, 'literature_researcher': 6, 'idea_generator': 8,
                        'experiment_manager': 6, 'developer': 8, 'code_reviewer': 5,
                        'performance_analyst': 5, 'visualization_agent': 3}
            multiplier = engineering.get('model_budget_multiplier', 1)
            limits['role_budgets'] = {
                role: {'max_requests': count * multiplier, 'timeout_seconds': 1800 * multiplier, 'unrestricted': True}
                for role, count in requests.items()
            }
            for role in ('experiment_manager', 'idea_generator'):
                limits['role_budgets'][role]['max_requests'] += engineering.get('planning_extra_requests', 0)
            limits.update(proposal_revision_attempts=1, review_repair_attempts=engineering.get('review_repair_attempts', 1),
                          consecutive_generation_failure_limit=2)
        return limits
    cohort = config.get('campaign_version') == 'copykat-four-patient-multimodal-3'
    supplied = config.get('role_budgets', {})
    if not isinstance(supplied, dict) or set(supplied) - set(DEFAULT_ROLE_BUDGETS):
        raise ValueError('Unknown role budget configuration')
    roles = {}
    for role, defaults in DEFAULT_ROLE_BUDGETS.items():
        overrides = supplied.get(role, {})
        if not isinstance(overrides, dict) or set(overrides) - set(defaults):
            raise ValueError('Unknown budget field for ' + role)
        value = {**defaults, **overrides}
        for name, lower, upper in (('max_requests', 1, 64), ('timeout_seconds', 30, 3600)):
            if type(value[name]) is not int or not lower <= value[name] <= upper:
                raise ValueError('Invalid role budget: ' + role + '.' + name)
        roles[role] = value
    limits = {'role_budgets': roles}
    for name, default, lower, upper in (
        ('model_submission_attempts', 2, 1, 3),
        ('review_repair_attempts', 1, 0, 2),
        ('proposal_revision_attempts', 1, 0, 2),
        ('consecutive_generation_failure_limit', 2, 1, 3),
        ('research_synthesis_character_limit', 14000, 2000, 14000),
        ('round_timeout_seconds', 3600, 60, 21600 if cohort else 7200),
        ('seed_timeout_seconds', 3600, 60, 21600 if cohort else 7200),
        ('qualification_timeout_seconds', 14400, 300, 43200 if cohort else 21600),
    ):
        value = config.get(name, default)
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError('Invalid campaign limit: ' + name)
        limits[name] = value
    return limits


class RoundDeadlineExceeded(RuntimeError):
    category = 'round_deadline'


class RoundDeadline:
    """Cooperative stage/case deadline; this is not an OS-level I/O watchdog."""
    def __init__(self, seconds, *, clock=None):
        self.clock = clock or time.monotonic
        self.seconds = seconds
        self.started = self.clock()

    def remaining(self):
        if self.seconds is None:
            return None
        value = self.seconds - (self.clock() - self.started)
        if value <= 0:
            raise RoundDeadlineExceeded('Research round elapsed-time budget exhausted; no further work started')
        return value

    def execution_timeout(self, requested):
        remaining = self.remaining()
        return requested if remaining is None else max(1, min(requested, int(remaining)))


class RoundModelBudget:
    """Count every physical provider request across one complete research round.

    Existing provider role scopes enforce the remaining shared allowance, including
    transport retries and fresh worker sessions. Completed transport latency provides
    the cumulative model-time measure; numerical evaluation time is excluded.
    """

    def __init__(self, provider, round_id, *, fresh_design=False):
        self.provider = provider
        self.round_id = round_id
        self.start_requests = provider.request_count
        self.start_record = len(provider.records)
        self.target_requests = 14 if fresh_design else 10
        engineering = validate(getattr(provider, "engineering_limits", None) or current() or None) or {}
        multiplier = engineering.get("model_budget_multiplier", 1)
        self.planning_extra_requests = engineering.get("planning_extra_requests", 0)
        self.extra_repair_reserve = 12 * (engineering.get("review_repair_attempts", 1) - 1)
        self.max_requests = ((36 if fresh_design else 24) * multiplier
                             + self.planning_extra_requests + self.extra_repair_reserve)
        self.max_model_seconds = (2700 if fresh_design else 1800) * multiplier

    def snapshot(self):
        from collections import Counter
        records = self.provider.records[self.start_record:]
        starts = [row for row in records if row.get('event') == 'request_start']
        endings = [row for row in records if row.get('event') == 'request_end']
        used = self.provider.request_count - self.start_requests
        if used < 0:
            raise RuntimeError('Provider request count decreased within a research round')
        elapsed = sum(float(row.get('latency_seconds', 0)) for row in endings)
        return {
            'round_id': self.round_id, 'target_requests': self.target_requests,
            'max_requests': self.max_requests, 'physical_requests': used,
            'remaining_requests': max(0, self.max_requests - used),
            'max_model_seconds': self.max_model_seconds,
            'model_seconds': elapsed,
            'remaining_model_seconds': max(0.0, self.max_model_seconds - elapsed),
            'by_role': dict(Counter(row.get('role', 'unknown') for row in starts)),
            'completion': dict(Counter(row.get('completion', 'unknown') for row in endings)),
            'scope': 'All physical requests in this round, including reads, submissions, corrections and transport retries.',
        }

    def stage_budget(self, requested):
        from .provider import ProviderError
        state = self.snapshot()
        if state['remaining_requests'] == 0:
            raise ProviderError('role_request_limit', 'Shared research-round model request budget exhausted',
                                diagnostic={'round_model_budget': state})
        if state['remaining_model_seconds'] == 0:
            raise ProviderError('role_deadline', 'Shared research-round model time budget exhausted',
                                diagnostic={'round_model_budget': state})
        budget = dict(requested)
        budget['max_requests'] = min(budget['max_requests'], state['remaining_requests'])
        budget['timeout_seconds'] = min(budget['timeout_seconds'], state['remaining_model_seconds'])
        return budget

    def prompt(self):
        state = self.snapshot()
        return (
            '\nController round accounting: '
            f"{state['physical_requests']} physical model requests have been used in {self.round_id}. "
            f"The normal target is {self.target_requests}, with {state['remaining_requests']} requests "
            'remaining in the shared finite allowance for all stages and corrections. '
            'Use the preloaded evidence and submit a complete artifact as soon as ready. '
            'Preserve previously completed work; every supplementary read and retry uses this same allowance.'
        )
