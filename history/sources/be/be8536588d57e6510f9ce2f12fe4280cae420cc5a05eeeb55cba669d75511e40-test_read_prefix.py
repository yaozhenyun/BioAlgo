"""Replay verified production read-format failures and exercise real worker graphs."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

from bioalgo.campaign_limits import campaign_limits
from bioalgo.provider import ProviderError, parse_json_action
from bioalgo.workers import DeepAgentsWorker, _parse_worker_json_action, _recover_read_action_prefix

RELEASE = Path(__file__).resolve().parents[1]
PROJECT = RELEASE.parents[2] / "cna_wgd_agent"
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(RELEASE.parent / "cna-wgd-stepanalyst-20261114-r1/tests"))

from test_analysis_submission import tool_response, text_response
from test_efficient_rounds import EFFICIENT, efficient_provider, inputs_for


def test_exact_historical_failed_reader_envelopes():
    incident = json.loads((RELEASE / "evidence/reader-tail-incident.json").read_text())
    for source in incident["sources"]:
        assert hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest() == source["sha256"]
    examples = incident["examples"]
    assert len(examples) == 21 and sum(row["expected_recovery"] for row in examples) == 14
    for row in examples:
        raw = Path(row["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        with pytest.raises(ProviderError):
            parse_json_action(raw.decode(), strict_json=True)
        parsed = _recover_read_action_prefix(raw.decode(), {"read_file", "read_batch"})
        if row["expected_recovery"]:
            action, prefix = parsed
            assert action["tool"] == row["action"]
            assert action == parse_json_action(prefix, strict_json=True)
            assert raw.decode().lstrip().startswith(prefix)
        else:
            assert parsed is None


@pytest.mark.parametrize(
    "text",
    [
        '{"tool":"read_file","arguments":{"file_path":"/a"}} {"tool":"read_file","arguments":{"file_path":"/b"}}',
        '{"tool":"read_file","arguments":{"file_path":"/a"}} {}',
        '{"tool":"read_file","arguments":{"file_path":"/a"}} null',
        '{"tool":"read_file","arguments":{"file_path":"/a"}} [1]',
        '{"tool":"read_file","arguments":{"file_path":"/a"}} 456',
        '{"tool":"read_file","arguments":{"file_path":"/a"}} ' + "t" * 129,
        '{"tool":"read_file","arguments":{"file_path":"/a"}} \\next',
        '{"tool":"read_file","arguments":{"file_path":"/a"}}\u202c',
        '{"tool":"read_file","arguments":{"file_path":"/a","file_path":"/b"}} stray',
        '{"tool":"read_file","arguments":{"offset":NaN}} stray',
        '{"tool":"read_file","arguments":{"file_path":"\\ud800"}} stray',
        '{"tool":"read_file","arguments":{"file_path":"/a"} stray',
        '{"tool":"read_file","arguments":{"file_path":"/a"},"extra":1} stray',
        '{"tool":"submit_experiment","arguments":{"content":"proposal"}} stray',
        '{"tool":"submit_review","arguments":{"content":"report"}} stray',
        '{"tool":"submit_candidate","arguments":{"content":"content"}} stray',
        '{"tool":"write_file","arguments":{"file_path":"/a"}} stray',
        '{"tool":"read_json","arguments":{"path":"evidence.json"}} stray',
        '{"final":"text"} stray',
    ],
)
def test_unapproved_or_ambiguous_text_remains_rejected(text):
    assert _recover_read_action_prefix(text, {"read_file", "read_batch", "read_json", "write_file"}) is None
    with pytest.raises(ProviderError):
        _parse_worker_json_action(text, strict_json=True, read_prefix_tools={"read_file", "read_batch"})


def test_recovery_requires_permission_in_the_current_request():
    prefix = '{"tool":"read_file","arguments":{"file_path":"/a"}}'
    with pytest.raises(ProviderError):
        _parse_worker_json_action(prefix + " stray", strict_json=True)
    with pytest.raises(ProviderError):
        _parse_worker_json_action(prefix + " stray", strict_json=True, read_prefix_tools={"read_batch"})
    assert _parse_worker_json_action(prefix, strict_json=True) == (
        {"tool": "read_file", "arguments": {"file_path": "/a"}}, prefix)


@pytest.mark.parametrize("role,tool", [("experiment_manager", "read_batch"), ("code_reviewer", "read_file")])
def test_actual_worker_executes_one_read_then_requires_strict_submission(tmp_path, monkeypatch, role, tool):
    provider = efficient_provider(tmp_path, monkeypatch)
    submit_tool, artifacts, args, initial, prompt = inputs_for(role)
    filename = next(iter(initial))
    read_args = {"requests": [{"path": filename}]} if tool == "read_batch" else {"file_path": "/" + filename}
    prefix = json.dumps({"tool": tool, "arguments": read_args})
    raw = prefix + " stray words after read."
    bad_submit = json.dumps({"tool": submit_tool, "arguments": args}) + " stray words after submission."
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            return text_response(raw)
        if len(calls) == 2:
            messages = payload["input"]
            assert any(item.get("role") == "assistant" and item.get("content") == prefix for item in messages)
            assert any(isinstance(item.get("content"), str) and item["content"].startswith("Tool result for " + tool + ":")
                       for item in messages)
            assert "stray words after read." not in json.dumps(messages)
            return text_response(bad_submit)
        assert len(calls) == 3
        assert all(not path.is_file() for path in (tmp_path / "workspace").rglob(artifacts[0]))
        return tool_response("json_action", submit_tool, args, "accepted")

    monkeypatch.setattr(provider, "_transport", transport)
    limits = campaign_limits({"engineering_limits": EFFICIENT})["role_budgets"][role]
    with provider.role_budget(role, **limits):
        result = DeepAgentsWorker(provider, "json_action", explicit_submission=True).run(
            role, prompt, tmp_path / "workspace", required_artifacts=artifacts, initial_files=initial)
    assert provider.request_count == 3
    workspace = Path(result.workspace)
    assert all((workspace / name).is_file() for name in artifacts)
    responses = [d for entry in result.audit["effective_model_bindings"]
                 for d in entry.get("reader_response_diagnostics", [])]
    one = next(d for d in responses if d.get("parse_outcome") == "read_prefix_with_inert_trailer")
    assert one["accepted"] == "read_tools" and one["read_prefix"]["accepted_artifact"] is False
    assert one["read_prefix"]["tool"] == tool
    saved = one["read_prefix"]["raw_response"]
    assert (workspace / saved["path"]).read_text() == raw
    assert hashlib.sha256(raw.encode()).hexdigest() == saved["sha256"]
    assert any(d.get("rejection_reason") == "missing_single_submission" for d in responses)
