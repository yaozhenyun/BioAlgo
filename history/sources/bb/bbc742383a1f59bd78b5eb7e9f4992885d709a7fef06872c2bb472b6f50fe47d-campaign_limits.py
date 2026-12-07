"""Controller-owned finite work limits, separate from scientific acceptance."""
import time
from .engineering_limits import validate, unrestricted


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
