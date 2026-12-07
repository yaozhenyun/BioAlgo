"""Fail closed on explicit upstream response failures in the owned Studio lane.

This scoped adapter changes operational routing only. It neither retries a
rejected request nor modifies prompts, scientific code, budgets or cache keys.
The lane seal binds this file alongside the unmodified workflow sources.
"""
from contextlib import contextmanager

@contextmanager
def install(campaign):
    previous = campaign.OPERATIONAL_PROVIDER_FAILURES
    campaign.OPERATIONAL_PROVIDER_FAILURES = previous | {'upstream_response_failed'}
    try:
        yield
    finally:
        campaign.OPERATIONAL_PROVIDER_FAILURES = previous
