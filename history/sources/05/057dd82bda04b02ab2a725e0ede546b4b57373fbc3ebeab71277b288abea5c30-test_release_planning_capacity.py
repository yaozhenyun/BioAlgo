"""Regression coverage for late-round planning exhaustion and a second validated repair."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import yaml

from bioalgo.campaign_limits import RoundModelBudget, campaign_limits
from bioalgo.copykat_campaign import _model_stage_request_budget
from bioalgo.engineering_limits import scope, validate
from bioalgo.planning_reader import malformed_navigation_history, planning_reader_packet
from bioalgo.workers import _reader_request_reserve


RELEASE = Path(__file__).resolve().parents[1]


def test_effective_stage_caps_and_second_repair_reserve():
    cfg = yaml.safe_load((RELEASE / "dual.yaml").read_text())
    new = cfg["engineering_limits"]
    old = dict(new)
    del old["planning_extra_requests"], old["review_repair_attempts"]
    for opts, regular, fresh, manager, idea, repairs in [
        (old, 96, 144, 20, 32, 1), (new, 128, 176, 40, 52, 2)
    ]:
        limits = campaign_limits({"engineering_limits": opts})
        provider = SimpleNamespace(records=[], request_count=0, engineering_limits=opts)
        shared = RoundModelBudget(provider, "round-003")
        fresh_round = RoundModelBudget(provider, "round-001", fresh_design=True)
        assert (shared.max_requests, fresh_round.max_requests) == (regular, fresh)
        assert limits["review_repair_attempts"] == repairs
        def grant(name, role):
            return _model_stage_request_budget(shared, "round-003-" + name, limits["role_budgets"][role],
                                               has_review_repair=True)["max_requests"]
        assert grant("plan", "experiment_manager") == manager
        assert fresh_round.stage_budget(limits["role_budgets"]["idea_generator"])["max_requests"] == idea
        assert limits["role_budgets"]["code_reviewer"]["max_requests"] == 20
        assert limits["role_budgets"]["developer"]["max_requests"] == 32
        assert grant("develop", "developer") == 36
        with scope(opts):
            assert _reader_request_reserve("experiment_manager", manager, 3) == (8 if repairs == 2 else 3)
        if repairs == 2:
            provider.request_count = regular - 26
            assert grant("review-after-repair-1", "code_reviewer") == 8
            provider.request_count += 8
            assert grant("review-repair-2", "developer") == 8
            provider.request_count += 8
            assert grant("review-after-repair-2", "code_reviewer") == 4
            provider.request_count += 4
            assert shared.snapshot()["remaining_requests"] == 6


def test_invalid_options_are_rejected():
    cfg = yaml.safe_load((RELEASE / "dual.yaml").read_text())["engineering_limits"]
    for name, value in (("planning_extra_requests", True), ("review_repair_attempts", 0)):
        with pytest.raises(ValueError): validate({**cfg, name: value})


def test_parent_source_and_last_decision_are_preloaded_with_valid_reads():
    source = "def select():\n    return 1\n"
    digest = sha256(source.encode()).hexdigest()
    name = "parents/round-001.py"
    files = {"round_memory.json": '{"default_parent_id":"round-001"}',
             "round_decisions/latest.json": '{"round_id":"round-003","decision":{"action":"keep"}}',
             name: source}
    parent = {"id":"round-001","path":name,"code_sha256":digest,
              "top_level_definitions":[{"name":"select","line_start":1,"line_end":2}]}
    parsed = json.loads(planning_reader_packet(files, {"parents":[parent]}))
    assert parsed["sha256"] == digest and parsed["excerpts"][0]["content"] == source
    assert parsed["last_decision"] == "keep"
    assert parsed["read_example_if_needed"]["arguments"]["requests"] == [
        {"path":name,"start_line":1,"end_line":2}, {"path":"round_decisions/latest.json","pointer":"/decision"}]
    with pytest.raises(ValueError, match="identity mismatch"):
        planning_reader_packet({**files, name:"pass"}, {"parents":[parent]})
    assert planning_reader_packet({}, None) == ""


def test_only_audited_non_json_noise_is_replaced_in_planner_context():
    raw = "not a tool response " * 95
    digest = sha256(raw.encode()).hexdigest()
    record = {"status":"retained_complete","accepted_artifact":False,"sha256":digest,
              "path":"diagnostics/rejected-reader/" + digest + ".txt"}
    diag = {"rejected_response": record}
    summary = json.loads(malformed_navigation_history(raw, diag))
    assert summary["executed"] is False and summary["rejected_response_sha256"] == digest
    for text, diagnostic in [("short", diag), (raw, {}), ("{" + raw, diag), (raw, {"rejected_response":{**record,"sha256":"wrong"}})]:
        assert malformed_navigation_history(text, diagnostic) == text


@pytest.mark.parametrize(("round_id", "prefix"), [("004", "870d6899"), ("005", "8796732c")])
def test_actual_v89_malformed_reads_get_a_verified_early_submission(tmp_path, monkeypatch, round_id, prefix):
    # Replay the real, completed read failures through the worker with an offline transport.
    root = RELEASE.parents[2]
    monkeypatch.syspath_prepend(str(root / "cna_wgd_agent/tests"))
    from test_analysis_submission import provider_for, text_response, tool_response, bound_tools
    from test_manager_read_correction import run_manager
    from test_planning_evidence import evidence, arguments
    fixture = evidence.__wrapped__()
    old = root / "external_runs/cna_wgd_agent/studio-20261201T012232Z-3380ecbf-parent/stages"
    failure = next((old / ("round-" + round_id + "-plan-submission-0")).rglob(prefix+"*.txt"))
    noise = failure.read_bytes().decode("utf-8")
    assert failure.stem == sha256(noise.encode()).hexdigest()
    provider = provider_for(tmp_path, monkeypatch)
    opts = yaml.safe_load((RELEASE / "dual.yaml").read_text())["engineering_limits"]
    provider.engineering_limits = opts
    sequence = []
    def offline(payload):
        available = bound_tools(payload, "json_action")
        sequence.append(available)
        if len(sequence) <= 2:
            assert "read_batch" in available
            return text_response(noise)
        assert len(sequence) == 3 and available == {"submit_experiment"}
        serialized = json.dumps(payload, ensure_ascii=False)
        assert failure.stem in serialized and noise[:128] not in serialized
        return tool_response("json_action", "submit_experiment", arguments(fixture[2]), "submit-recovery")
    monkeypatch.setattr(provider, "_transport", offline)
    with scope(opts), provider.role_budget("experiment_manager", max_requests=40, timeout_seconds=7200, unrestricted=True):
        result = run_manager(provider, "json_action", tmp_path/"workers", fixture)
    assert provider.request_count == 3
    assert (Path(result.workspace)/"experiment-evidence.json").is_file()
    assert (Path(result.workspace)/"diagnostics/rejected-reader"/failure.name).read_bytes() == failure.read_bytes()
