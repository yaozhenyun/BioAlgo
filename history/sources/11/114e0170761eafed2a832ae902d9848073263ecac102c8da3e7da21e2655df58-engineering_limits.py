"""Explicit per-campaign engineering mode; scientific policy is never changed here."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from itertools import count
import math

_ACTIVE = ContextVar("bioalgo_engineering_limits", default=None)


def validate(value):
    if value is None:
        return None
    required = {"mode", "context_target_characters", "context_hard_characters"}
    if not isinstance(value, dict) or not required <= set(value) <= required | {"planning_pacing", "efficient_rounds", "model_budget_multiplier", "planning_extra_requests", "review_repair_attempts"}:
        raise ValueError("Engineering limits require the exact explicit mode/context configuration")
    if value["mode"] != "unrestricted":
        raise ValueError("Unknown engineering-limit mode")
    target, hard = value["context_target_characters"], value["context_hard_characters"]
    if type(target) is not int or not 32000 <= target <= 1000000 or hard is not None:
        raise ValueError("Invalid LLM context transport targets")
    if "planning_pacing" in value and type(value["planning_pacing"]) is not bool:
        raise ValueError("Invalid planning pacing option")
    if "efficient_rounds" in value and type(value["efficient_rounds"]) is not bool:
        raise ValueError("Invalid efficient rounds option")
    if value.get("efficient_rounds") and not value.get("planning_pacing"):
        raise ValueError("Efficient rounds require planning pacing")
    multiplier = value.get("model_budget_multiplier", 1)
    if type(multiplier) is not int or not 1 <= multiplier <= 8:
        raise ValueError("Invalid model budget multiplier")
    if "model_budget_multiplier" in value and not value.get("efficient_rounds"):
        raise ValueError("Model budget multiplier requires efficient rounds")
    for name, low, high in (("planning_extra_requests", 0, 64), ("review_repair_attempts", 1, 2)):
        if name in value:
            if not value.get("efficient_rounds") or type(value[name]) is not int or not low <= value[name] <= high:
                raise ValueError("Invalid efficient round option: " + name)
    return dict(value)


def current():
    value = _ACTIVE.get()
    return dict(value) if value is not None else None


def unrestricted():
    return _ACTIVE.get() is not None


def ceiling(legacy):
    """Comparison-only unlimited bound; never serialize this internal value."""
    return math.inf if unrestricted() else legacy


def maximum(legacy):
    """JSON/schema form of an optional maximum."""
    return None if unrestricted() else legacy


def exceeds(size, legacy):
    return not unrestricted() and size > legacy


def rounds(value, *, initial=False):
    return count() if value is None else range(value + int(initial))


@contextmanager
def scope(value):
    token = _ACTIVE.set(validate(value))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def campaign_scope(function):
    @wraps(function)
    def wrapped(root, config, run_id):
        with scope(config.get("engineering_limits")):
            return function(root, config, run_id)
    return wrapped


def worker_scope(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        value = getattr(self.provider, "engineering_limits", current())
        with scope(value):
            return function(self, *args, **kwargs)
    return wrapped


def text_limits(text):
    if not unrestricted():
        return text
    replacements = {
        "Use at most 32 nonoverlapping replacements": "Use nonoverlapping replacements",
        "within 24000 characters": "without a local character quota",
        "at most 24000 characters": "without a local character quota",
        "limited to 24000 characters": "not subject to a local character quota",
        "24000-character limit": "complete-document requirement (no local length quota)",
        "24000-character submission limit": "complete-document requirement (no local length quota)",
        "original design schema and 24000-character limit": "original design schema, without a local character quota",
        "Keep the complete JSON <=24000 characters; target 14000.": "Keep the complete JSON concise; preserve all necessary definitions and citations. There is no local document-length quota.",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def text_scope(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        return text_limits(function(*args, **kwargs))
    return wrapped
