import json
from pathlib import Path
import pytest

from bioalgo.worker_context import bound_worker_inputs, request_characters
from bioalgo.provider import Provider, ProviderError


@pytest.mark.parametrize("native", [False, True])
def test_old_tool_results_are_lossless_retrievable_and_latest_diagnostics_remain(tmp_path, native):
    old = "数值 precision 0.123456789\n" * 2000
    latest = "LATEST REJECTION: failed threshold remains 0.005"
    initial = {"role": "user", "content": "Keep the complete original task."}
    calls = {"type": "function_call", "call_id": "call-1", "name": "read_json", "arguments": '{"path":"feedback.json"}'}
    if native:
        inputs = [initial, calls, {"type": "function_call_output", "call_id": "call-1", "output": old},
                  {"type": "function_call_output", "call_id": "last", "output": latest}]
        field = "output"
    else:
        old = "Tool result for read_json:\n" + old
        inputs = [initial, {"role": "assistant", "content": '{"tool":"read_json","arguments":{"path":"feedback.json"}}'},
                  {"role": "user", "content": old}, {"role": "user", "content": "Tool result for submit_review:\n" + latest}]
        field = "content"
    result, audit = bound_worker_inputs(inputs, "SYSTEM", [], tmp_path, max_characters=12000)
    assert request_characters(result, "SYSTEM", []) <= 12000
    assert result[0] == initial
    assert result[1] == inputs[1]  # tool-call identity and args never changed
    assert result[-1] == inputs[-1]
    reference = json.loads(result[2][field])["_bioalgo_history_reference"]
    restored = "".join((tmp_path / name).read_text(encoding="utf-8") for name in reference["parts"])
    assert restored == old
    assert audit["routed_tool_results"] == 1
    assert inputs[2][field] == old
    again, _ = bound_worker_inputs(inputs, "SYSTEM", [], tmp_path, max_characters=12000)
    assert again == result


def test_unroutable_contract_is_operational_and_never_truncated(tmp_path):
    with pytest.raises(ProviderError) as error:
        bound_worker_inputs([{"role": "user", "content": "contract" * 10000}], "", [], tmp_path, max_characters=12000)
    assert error.value.category == "context_budget"
    assert error.value.diagnostic["scientific_measurement"] is False


def test_provider_preflight_does_not_charge_role_or_issue_transport(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test")
    provider = Provider(tmp_path / "ledger.jsonl", max_input_characters=32000)
    def forbidden(_):
        raise AssertionError("Network must not be called")
    monkeypatch.setattr(provider, "_transport", forbidden)
    with provider.role_budget("developer", max_requests=2, timeout_seconds=60):
        with pytest.raises(ProviderError) as error:
            provider.request("x" * 33000, role="developer")
        assert error.value.category == "context_budget"
        assert provider.role_budget_snapshot()["requests"] == 0
    assert provider.request_count == 0
    assert any(row["event"] == "context_preflight_rejected" for row in provider.records)
