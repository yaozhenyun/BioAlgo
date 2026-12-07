"""Real C8 rejected actions must receive usable, bounded feedback in every developer phase."""
import hashlib
import json
from pathlib import Path
import pytest

from bioalgo.submission_diagnostics import json_action_diagnostic
from test_analysis_submission import provider_for, text_response, tool_response, bound_tools
from test_developer_submission_budget import run_developer, GOOD_SOURCE, DESIGN

FIXTURES = sorted((Path(__file__).parent / "fixtures/c8_developer_protocol").glob("*.txt"))
assert len(FIXTURES) == 10
FIELDS = ("parse_outcome", "decoder_error", "json_structure", "root_type",
          "root_key_labels", "root_key_count", "arguments_type",
          "starts_with_markdown_fence", "ends_with_markdown_fence")

@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem[:12])
@pytest.mark.parametrize("budget,phase", [(48, None), (6, "close"), (3, "submit"), (2, "repair")])
def test_real_rejection_feedback_at_next_provider_request_and_no_execution(
        tmp_path, monkeypatch, path, budget, phase):
    raw = path.read_text()
    assert hashlib.sha256(raw.encode()).hexdigest() == path.stem
    expected = json_action_diagnostic(raw, "submit_candidate", set())
    expected = {k: expected[k] for k in FIELDS if k in expected}
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        assert not bound_tools(payload, "json_action") & {"execute", "task"}
        if len(calls) == 1:
            return text_response(raw)
        assert len(calls) == 2
        correction = payload["input"][-1]["content"]
        assert "Sanitized response diagnostic: " in correction
        visible = json.loads(correction.split("Sanitized response diagnostic: ", 1)[1])
        assert visible == expected
        assert "not a repaired action" in correction
        assert sum(x.get("role") == "assistant" and x.get("content") == raw
                   for x in payload["input"]) == 1
        return tool_response("json_action", "submit_candidate", {}, "model-submit")
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget("developer", max_requests=budget, timeout_seconds=60):
        result = run_developer(provider, "json_action", tmp_path,
                              {"candidate.py": GOOD_SOURCE, "design.md": DESIGN})
    assert provider.request_count == len(calls) == 2
    assert Path(result.workspace, "candidate.py").read_text() == GOOD_SOURCE
    assert Path(result.workspace, "design.md").read_text() == DESIGN
    entries = result.audit["effective_model_bindings"]
    returned = [n for e in entries for n in e.get("returned_tools", [])]
    assert returned == ["submit_candidate"]
    diag, = [d for e in entries for d in e.get("developer_json_response_diagnostics", [])]
    assert diag["developer_phase"] == phase
    assert Path(result.workspace, diag["rejected_response"]["path"]).read_text() == raw
    assert not any("/diagnostics/" in x["path"] for x in result.artifacts)
    assert len(list((tmp_path / "workers").glob("session_*"))) == 1

def test_reserve_does_not_reuse_previous_format_diagnostic_after_valid_final(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return text_response('{"tool":"ls","arguments":{"path":"/"}}}')
        if len(calls) == 2:
            assert "Sanitized response diagnostic:" in payload["input"][-1]["content"]
            return text_response('{"final":"This is still not a submission."}')
        assert len(calls) == 3
        assert "Sanitized response diagnostic:" not in payload["input"][-1]["content"]
        return tool_response("json_action", "submit_candidate", {}, "submit")
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget("developer", max_requests=3, timeout_seconds=60):
        result = run_developer(provider, "json_action", tmp_path,
                              {"candidate.py": GOOD_SOURCE, "design.md": DESIGN})
    assert provider.request_count == 3 and len(result.artifacts) == 2

def test_diagnostic_does_not_echo_unknown_fields_or_values(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    raw = '{"tool":"ls","secret_marker_private":"private-value-4981"}'
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return text_response(raw)
        correction = payload["input"][-1]["content"]
        assert "secret_marker_private" not in correction and "private-value-4981" not in correction
        visible = json.loads(correction.split("Sanitized response diagnostic: ", 1)[1])
        assert visible["root_key_labels"] == ["other", "tool"]
        assert visible["root_key_count"] == 2 and visible["root_type"] == "object"
        return tool_response("json_action", "submit_candidate", {}, "submit")
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget("developer", max_requests=48, timeout_seconds=60):
        result = run_developer(provider, "json_action", tmp_path,
                              {"candidate.py": GOOD_SOURCE, "design.md": DESIGN})
    assert provider.request_count == 2 and len(result.artifacts) == 2

def test_developer_protocol_matches_required_artifact_submission(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    def transport(payload):
        instructions = payload["instructions"]
        assert "top-level keys tool and arguments" in instructions
        assert "No final object, explanatory text before or after" in instructions
        assert 'or {"final":"assistant final text"}' not in instructions
        assert "all of its parameters inside arguments" in instructions
        return tool_response("json_action", "submit_candidate", {}, "submit")
    monkeypatch.setattr(provider, "_transport", transport)
    with provider.role_budget("developer", max_requests=48, timeout_seconds=60):
        result = run_developer(provider, "json_action", tmp_path,
                              {"candidate.py": GOOD_SOURCE, "design.md": DESIGN})
    assert provider.request_count == 1 and len(result.artifacts) == 2
