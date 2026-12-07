"""Production read-tail fixtures and a developer worker graph with the same anomaly."""
import hashlib
import json
from pathlib import Path
import sys

import pytest
from bioalgo.campaign_limits import campaign_limits
from bioalgo.provider import ProviderError, parse_json_action
from bioalgo.workers import DeepAgentsWorker, _parse_worker_json_action

PROJECT=Path("/opt/bioalgo/cna_wgd_agent")
sys.path[:0]=[str(PROJECT/"tests"),"/opt/bioalgo/runtime/releases/cna-wgd-stepanalyst-20261114-r1/tests"]
from test_analysis_submission import text_response, tool_response
from test_efficient_rounds import EFFICIENT, efficient_provider, inputs_for

RUN=Path("/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261125T172151Z-35270aed-parent")
RAW=next((RUN/"stages/round-002-develop-submission-0").glob("attempt-*/workers/*/diagnostics/rejected-developer"))

@pytest.mark.parametrize("digest,tool",[
    ("b366f00019af061a0fa863874a44a97473cea200b01551a6b7a26ccb4fbd75dc","read_batch"),
    ("ee5ec8f790645b7837d01682956f1bc6601b1f10d0f35bc88459521f25c471c2","read_file"),
    ("22247de62a44be675c6d277befbc5f076c499e4a35b15c7f05f56cf3858b8d48",None),
])
def test_exact_parent_r2_rejected_responses(digest,tool):
    raw=(RAW/(digest+".txt")).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==digest
    with pytest.raises(ProviderError):
        parse_json_action(raw.decode(),strict_json=True)
    opts=dict(strict_json=True,read_prefix_tools={"read_batch","read_file","submit_candidate"})
    if tool is None:
        with pytest.raises(ProviderError):
            _parse_worker_json_action(raw.decode(),**opts)
    else:
        action,prefix=_parse_worker_json_action(raw.decode(),**opts)
        assert action["tool"]==tool and parse_json_action(prefix,strict_json=True)==action

def test_developer_executes_two_valid_read_prefixes_before_strict_submit(tmp_path,monkeypatch):
    provider=efficient_provider(tmp_path,monkeypatch)
    tool,artifacts,args,initial,prompt=inputs_for("developer")
    reads=[
        json.dumps({"tool":"read_batch","arguments":{"requests":[{"path":"candidate.py"}]}}),
        json.dumps({"tool":"read_file","arguments":{"file_path":"/candidate.py"}}),
    ]
    responses=[reads[0]+" Farewell?",reads[1]+" cicada?"]
    calls=[]
    def transport(payload):
        calls.append(payload)
        for read in reads[:len(calls)-1]:
            assert any(m.get("role")=="assistant" and m.get("content")==read for m in payload["input"])
        assert all(raw not in json.dumps(payload["input"]) for raw in responses)
        if len(calls)<=len(responses):
            return text_response(responses[len(calls)-1])
        assert len(calls)==3
        return tool_response("json_action",tool,args,"accepted")
    monkeypatch.setattr(provider,"_transport",transport)
    limits=campaign_limits({"engineering_limits":EFFICIENT})["role_budgets"]["developer"]
    with provider.role_budget("developer",**limits):
        result=DeepAgentsWorker(provider,"json_action",explicit_submission=True).run(
            "developer",prompt,tmp_path/"workspace",required_artifacts=artifacts,initial_files=initial)
    assert provider.request_count==3
    evidence=[row for entry in result.audit["effective_model_bindings"] for row in entry.get("developer_read_prefixes",[])]
    assert [row["tool"] for row in evidence]==["read_batch","read_file"]
    assert not any(row["accepted_artifact"] for row in evidence)
    for row,raw in zip(evidence,responses,strict=True):
        assert (Path(result.workspace)/row["raw_response"]["path"]).read_text()==raw
    assert (Path(result.workspace)/"candidate.py").read_text()=="value = 1\n"
