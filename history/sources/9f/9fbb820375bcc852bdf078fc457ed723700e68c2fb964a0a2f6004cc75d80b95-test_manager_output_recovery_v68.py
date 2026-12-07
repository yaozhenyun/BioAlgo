"""Exercise exact received output-limit failure and the bounded same-request recovery."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import hashlib
import json
import runpy
import sys

import pytest

ROOT=Path("/opt/bioalgo")
sys.path[:0]=[str(ROOT/"cna_wgd_agent/tests"),str(ROOT/"runtime/releases/cna-wgd-stepanalyst-20261114-r1/tests")]
from bioalgo.campaign_limits import campaign_limits
from bioalgo.provider import MANAGER_OUTPUT_RECOVERY_CAP, ProviderError
from bioalgo.response_stream import read_response_stream
from bioalgo.workers import DeepAgentsWorker, MANAGER_OUTPUT_TOKENS
from test_efficient_rounds import EFFICIENT, efficient_provider, inputs_for
from test_analysis_submission import tool_response

WATCH=runpy.run_path(str(Path(__file__).resolve().parents[1]/"runtime_error_watch.py"))
ROUTE="/opt/bioalgo/runtime/launches/histology-manager-dual-20261126-r1/heartbeat-audits/parent-r3-output-limit/bounded.response.sse"
EXACT_SHA="1d25c49b037d2fd89037c6f365d352300536fe14683f476364407b0d6ce4da82"

def put(run,rows):
    (run/"model_requests.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))

@pytest.mark.parametrize("backend,cache", [("json_action",True),("native",False)])
def test_received_v67_limit_retries_once_on_wire_and_keeps_other_lane_running(tmp_path,monkeypatch,backend,cache):
    provider=efficient_provider(tmp_path,monkeypatch)
    provider.max_retries=1
    provider.log_path=tmp_path / 'model_requests.jsonl'
    provider.model='gpt-6.2-sol'
    provider.streaming=True
    provider.prompt_cache_enabled=cache
    tool,artifacts,args,initial,prompt=inputs_for("experiment_manager")
    calls=[]
    entry_bytes=Path(ROUTE).read_bytes()
    assert hashlib.sha256(entry_bytes).hexdigest()==EXACT_SHA
    race=[]
    pending={}
    base_record=provider._record
    def record(row):
        base_record(row)
        if row.get("event")=="request_end" and row.get("category")=="model_output":
            race.append(WATCH["first_error"](provider.log_path.parent,set(),pending_pauses=pending,now=100))
    def transport(payload):
        calls.append(deepcopy(payload))
        if len(calls)==1:
            return read_response_stream(BytesIO(entry_bytes),provider._transport_state.stats,limit=None,event_limit=None)
        assert len(calls)==2
        return tool_response(backend,tool,args,"accepted")
    monkeypatch.setattr(provider,"_transport",transport)
    monkeypatch.setattr(provider,"_record",record)
    limits=campaign_limits({"engineering_limits":EFFICIENT})["role_budgets"]["experiment_manager"]
    with provider.role_budget("experiment_manager",**limits):
        result=DeepAgentsWorker(provider,backend,explicit_submission=True).run(
            "experiment_manager",prompt,tmp_path/"workspace",required_artifacts=artifacts,initial_files=initial)
    assert len(calls)==provider.request_count==2
    assert [c["max_output_tokens"] for c in calls]==[MANAGER_OUTPUT_TOKENS,MANAGER_OUTPUT_RECOVERY_CAP]
    assert "preceding model response reached the output limit" in json.dumps(calls[1])
    assert "preceding model response reached the output limit" not in json.dumps(calls[0])
    assert all((Path(result.workspace)/name).is_file() for name in artifacts)
    assert race==[None]
    starts=[r for r in provider.records if r["event"]=="request_start"]
    assert starts[0]["logical_request_id"]==starts[1]["logical_request_id"]
    assert starts[0]["role_budget"]["id"]==starts[1]["role_budget"]["id"]
    assert WATCH["first_error"](provider.log_path.parent,set(),pending_pauses=pending,now=1000) is None
    failed=next(r for r in provider.records if r["event"]=="request_end" and r["category"])
    parts=[r for r in provider.records if r.get("event") in ("request_start","request_end","retry_scheduled")]
    replay=tmp_path/"watch-test"
    replay.mkdir()
    put(replay,[failed])
    assert WATCH["first_error"](replay,set(),pending_pauses={},now=0) is None
    tracked={}
    assert WATCH["first_error"](replay,set(),pending_pauses=tracked,now=10) is None
    assert WATCH["first_error"](replay,set(),pending_pauses=tracked,now=20)["request_id"]==failed["request_id"]
    put(replay,parts[:-1]+[dict(parts[-1],category="model_output")])
    assert WATCH["first_error"](replay,set(),pending_pauses={},now=0)["request_id"]==starts[1]["request_id"]

@pytest.mark.parametrize("role,count,reason,n,eligible",[
    ("experiment_manager",1,"max_output_tokens",1,False),
    ("experiment_manager",4,"content_filter",1,False),
    ("code_reviewer",4,"max_output_tokens",1,False),
    ("experiment_manager",4,"max_output_tokens",2,True),
])
def test_only_typed_recoverable_terminal_output_limit_is_retried(tmp_path,monkeypatch,role,count,reason,n,eligible):
    p=efficient_provider(tmp_path,monkeypatch)
    p.max_output_tokens=MANAGER_OUTPUT_TOKENS
    p.log_path=tmp_path / 'model_requests.jsonl'
    p.streaming=True
    p.max_retries=1
    def transport(_):
        p._transport_state.stats.update(last_event="response.incomplete",terminal_response_status="incomplete")
        return {"status":"incomplete","incomplete_details":{"reason":reason},"output":[]}
    monkeypatch.setattr(p,"_transport",transport)
    with p.role_budget(role,max_requests=count,timeout_seconds=180):
        with pytest.raises(ProviderError,match="Model request failed"):
            p.request("Fixture input.",role=role)
    assert p.request_count==n
    assert bool([r for r in p.records if r.get("explicit_manager_output_retry")]) is eligible
    assert WATCH["first_error"](p.log_path.parent,set(),pending_pauses={},now=10)["request_id"]==[
        r["request_id"] for r in p.records if r["event"]=="request_end"][-1]
