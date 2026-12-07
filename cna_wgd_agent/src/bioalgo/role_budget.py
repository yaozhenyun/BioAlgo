"""Cumulative model-stage limits, shared by all requests within one role scope."""
from __future__ import annotations

import math
import time
import uuid
from contextlib import contextmanager


class RoleBudgetExceeded(RuntimeError):
    def __init__(self, category: str, message: str):
        self.category = category
        super().__init__(message)


class RoleBudget:
    """Provider owns synchronization; elapsed time includes tools and outer retries.

    This clock cannot interrupt arbitrary Python tools or system DNS resolution.
    It prevents new requests after expiry and tightens transport socket timeouts.
    """

    def __init__(self, role: str, *, max_requests: int | None, timeout_seconds: float | None, unrestricted: bool = False):
        if not isinstance(role, str) or not role.strip():
            raise ValueError('Role budget requires a nonempty role name')
        if type(unrestricted) is not bool:
            raise ValueError('unrestricted must be explicit boolean')
        if not (unrestricted and max_requests is None) and (type(max_requests) is not int or max_requests < 1):
            raise ValueError('Role max_requests must be a positive integer')
        if not (unrestricted and timeout_seconds is None) and (type(timeout_seconds) not in (int, float) or
                not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError('Role timeout_seconds must be finite and positive')
        self.id = uuid.uuid4().hex
        self.role = role
        self.max_requests = max_requests
        self.timeout_seconds = None if timeout_seconds is None else float(timeout_seconds)
        self.unrestricted = unrestricted
        self.started = time.monotonic()
        self.requests = 0
        self._suspend_started = None
        self._paused_seconds = 0.0

    @property
    def elapsed_seconds(self) -> float:
        now = self._suspend_started if self._suspend_started is not None else time.monotonic()
        return max(0.0, now - self.started - self._paused_seconds)

    @property
    def remaining_seconds(self) -> float:
        return None if self.timeout_seconds is None else max(0.0, self.timeout_seconds - self.elapsed_seconds)

    @contextmanager
    def suspend(self):
        """Exclude a serial cooperative wait without renewing time or requests.

        Provider owns synchronization. Nested suspensions are rejected; expired
        allowances remain expired after the wait.
        """
        if self._suspend_started is not None:
            raise RuntimeError('A role budget is already suspended')
        self._suspend_started = time.monotonic()
        try:
            yield self
        finally:
            self._paused_seconds += max(0.0, time.monotonic() - self._suspend_started)
            self._suspend_started = None

    def check(self, *, for_request=False, delay_seconds=0.0):
        if self._suspend_started is not None:
            raise RoleBudgetExceeded('role_suspended', 'A suspended role cannot execute provider operations')
        if self.remaining_seconds is not None and self.remaining_seconds <= delay_seconds:
            raise RoleBudgetExceeded('role_deadline', 'Cumulative role time budget cannot accommodate this operation')
        if for_request and self.max_requests is not None and self.requests >= self.max_requests:
            raise RoleBudgetExceeded('role_request_limit', 'Cumulative role model request budget exhausted')

    def snapshot(self) -> dict:
        return {'id': self.id, 'role': self.role, 'max_requests': self.max_requests,
                'unrestricted': self.unrestricted,
                'requests': self.requests, 'timeout_seconds': self.timeout_seconds,
                'elapsed_seconds': self.elapsed_seconds,
                'remaining_seconds': self.remaining_seconds,
                'suspended': self._suspend_started is not None,
                'paused_seconds': self._paused_seconds + (max(0.0, time.monotonic() - self._suspend_started)
                    if self._suspend_started is not None else 0.0),
                'enforcement': 'before/after provider operations; socket timeouts use remaining time; '
                               'local tools, DNS and urllib connection/framing work are not forcibly interrupted'}
