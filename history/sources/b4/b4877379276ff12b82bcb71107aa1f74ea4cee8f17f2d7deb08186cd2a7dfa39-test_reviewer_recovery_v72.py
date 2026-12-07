from pathlib import Path
import json
import runpy
import pytest
from bioalgo.provider import ProviderError
from test_manager_output_recovery_v68 import efficient_provider, tool_response

watch = runpy.run_path(str(Path(__file__).resolve().parents[1] / "runtime_error_watch.py"))

@pytest.mark.parametrize("recover", [True, False])
def test_reviewer_terminal_limit_uses_one_charged_recovery(tmp_path, monkeypatch, recover):
    provider = efficient_provider(tmp_path, monkeypatch)
    provider.log_path = tmp_path / "model_requests.jsonl"
    provider.streaming = True
    provider.max_retries = 1
    provider.max_output_tokens = 32768
    sent = []
    early_checks = []
    original_record = provider._record

    def record(row):
        original_record(row)
        if row.get("category") == "model_output":
            early_checks.append(watch["first_error"](tmp_path, set(), pending_pauses={}, now=0))

    def transport(payload):
        sent.append(payload)
        if recover and len(sent) == 2:
            return tool_response("json_action", "read_file", {"path":"design-proposal.json"}, "review")
        provider._transport_state.stats.update(last_event="response.incomplete", terminal_response_status="incomplete")
        return {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []}

    monkeypatch.setattr(provider, "_transport", transport)
    monkeypatch.setattr(provider, "_record", record)
    with provider.role_budget("code_reviewer", max_requests=4, timeout_seconds=180):
        if recover:
            provider.request("Review the proposal.", role="code_reviewer")
        else:
            with pytest.raises(ProviderError):
                provider.request("Review the proposal.", role="code_reviewer")
    assert len(sent) == provider.request_count == 2
    assert all(x["max_output_tokens"] == 32768 for x in sent)
    assert "preceding model response reached" not in json.dumps(sent[0])
    assert "preceding model response reached" in json.dumps(sent[1])
    starts = [e for e in provider.records if e["event"] == "request_start"]
    assert len({e["logical_request_id"] for e in starts}) == 1
    assert len({e["role_budget"]["id"] for e in starts}) == 1
    assert [e["attempt"] for e in starts] == [0, 1]
    assert early_checks[0] is None
    failure = watch["first_error"](tmp_path, set(), pending_pauses={}, now=100)
    if recover:
        assert failure is None
    else:
        assert failure["request_id"] == starts[-1]["request_id"]
