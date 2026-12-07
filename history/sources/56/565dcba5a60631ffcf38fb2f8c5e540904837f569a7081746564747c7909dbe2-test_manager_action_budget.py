"""Exercise the real efficient manager wire budget and submission contract."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bioalgo.campaign_limits import campaign_limits
from bioalgo.engineering_limits import scope
from bioalgo.workers import DeepAgentsWorker, MANAGER_COMPACT_ACTION, MANAGER_OUTPUT_TOKENS, _worker_request
from test_measured_development_feedback import EFFICIENT, efficient_provider, inputs_for, tool_response


@pytest.mark.parametrize("backend", ["json_action", "native"])
def test_manager_limits_discovery_and_submission_on_wire(tmp_path, monkeypatch, backend):
    role = "experiment_manager"
    provider = efficient_provider(tmp_path, monkeypatch)
    tool, artifacts, args, initial, prompt = inputs_for(role)
    calls = []

    def transport(payload):
        calls.append(payload)
        assert payload["max_output_tokens"] == MANAGER_OUTPUT_TOKENS
        assert provider.reasoning_effort == "high"
        assert MANAGER_COMPACT_ACTION in json.dumps(payload, ensure_ascii=False)
        if len(calls) == 1:
            return tool_response(backend, "read_batch", {"requests": [{"path": next(iter(initial))}]}, "read")
        return tool_response(backend, tool, args, "submit")

    monkeypatch.setattr(provider, "_transport", transport)
    budget = campaign_limits({"engineering_limits": EFFICIENT})["role_budgets"][role]
    with provider.role_budget(role, **budget):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            role, prompt, tmp_path / "worker", required_artifacts=artifacts, initial_files=initial
        )
    assert len(calls) == provider.request_count == 2
    assert provider.max_output_tokens is None and provider.generation_timeout is None
    assert all((Path(result.workspace) / name).is_file() for name in artifacts)


@pytest.mark.parametrize("role, configured, expected", [
    ("experiment_manager", 9000, 9000),
    ("experiment_manager", 40000, MANAGER_OUTPUT_TOKENS),
    ("algorithm_developer", 40000, 40000),
])
def test_manager_scope_respects_existing_limits_and_restores_after_error(role, configured, expected):
    def fail(inputs, **kwargs):
        assert provider.max_output_tokens == expected
        raise RuntimeError("offline transport failure")

    provider = SimpleNamespace(reasoning_effort="max", generation_timeout=42,
                               max_output_tokens=configured, request=fail)
    with scope(EFFICIENT), pytest.raises(RuntimeError, match="offline transport failure"):
        _worker_request(provider, [], role=role)
    assert (provider.reasoning_effort, provider.generation_timeout, provider.max_output_tokens) == (
        "max", 42, configured
    )
