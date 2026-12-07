"""Actual worker graphs and historical oversized drafts; no external/model/scientific jobs."""
import copy,hashlib,itertools,json,sys
from pathlib import Path
import pytest
sys.path.insert(0,"/opt/bioalgo/cna_wgd_agent/tests")
from bioalgo.engineering_limits import scope,unrestricted,rounds
from bioalgo.campaign_limits import campaign_limits,RoundDeadline
from bioalgo.provider import Provider,ProviderError
from bioalgo.role_budget import RoleBudget,RoleBudgetExceeded
from bioalgo.workers import DeepAgentsWorker
from bioalgo.worker_context import bound_worker_inputs,request_characters
from bioalgo.design_submission import make_design_submission
from test_analysis_submission import tool_response,bound_tools,text_response
from test_denovo_campaign import design

MODE={"mode":"unrestricted","context_target_characters":120000,"context_hard_characters":None}
R=Path(__file__).parents[1]

def provider(tmp_path,monkeypatch):
    monkeypatch.setenv("LLM_API_KEY","fixture-key")
    value=Provider(tmp_path/"requests.jsonl",max_retries=0,unrestricted=True,
        generation_timeout=None,max_output_tokens=None,max_input_characters=None,stream_wire_limit_bytes=None)
    value.engineering_limits=MODE
    return value

def test_unlimited_quota_semantics_and_legacy_isolation(monkeypatch):
    assert not unrestricted()
    limits=campaign_limits({"engineering_limits":MODE})
    assert all(value is None for key,value in limits.items() if key!="role_budgets")
    with scope(MODE):
        assert unrestricted()
        budget=RoleBudget("idea_generator",**limits["role_budgets"]["idea_generator"])
        budget.requests=1000000;budget.started-=1000000
        budget.check(for_request=True)
        assert budget.remaining_seconds is None and budget.snapshot()["max_requests"] is None
        json.dumps(budget.snapshot(),allow_nan=False)
        clock=[0.];deadline=RoundDeadline(None,clock=lambda:clock[0]);clock[0]=1e12
        assert deadline.remaining() is None and deadline.execution_timeout(600)==600
        assert list(itertools.islice(rounds(None),100))[-1]==99
    assert not unrestricted()
    finite=RoleBudget("idea_generator",max_requests=1,timeout_seconds=30);finite.requests=1
    with pytest.raises(RoleBudgetExceeded):finite.check(for_request=True)
    with pytest.raises(ValueError):RoleBudget("idea_generator",max_requests=None,timeout_seconds=None)

@pytest.mark.parametrize("backend",["native","json_action"])
def test_real_graph_exceeds_old_request_task_evidence_and_design_quotas(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);doc=design();doc["specification"]["objective"]="x"*50000
    calls=[]
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert "max_output_tokens" not in payload
        assert "read_file" in bound_tools(payload,backend)
        if len(calls)<=67:
            return tool_response(backend,"read_file",{"file_path":"/task_contract.md"},str(len(calls)))
        assert len(calls)==68
        args={"document":doc} if backend=="json_action" else {"content":json.dumps(doc)}
        return tool_response(backend,"submit_ideas",args,"complete")
    monkeypatch.setattr(p,"_transport",transport)
    with p.role_budget("idea_generator",max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run("idea_generator","p"*70000,tmp_path/"worker",
            evidence="e"*30000,initial_files={"task_contract.md":"fixture contract"},required_artifacts=["design-proposal.json"])
        assert p.role_budget_snapshot()["requests"]==68
    assert json.loads(Path(result.workspace,"design-proposal.json").read_text())==doc
    assert result.audit["graph_recursion_limit"] is None
    json.dumps(result.audit,allow_nan=False)
    assert len(calls)==68 and not unrestricted()

@pytest.mark.parametrize("name",["a8b47f3d397250c7d340545a9448c28be36f33d5984919fc84f87a04b2336da7",None])
def test_large_complete_design_keeps_schema_and_exact_contents(tmp_path,name):
    if name:
        # Current stopped run's authentic complete model-authored draft.
        paths=list((R/"evidence/current-rejected-designs").glob(name+".txt"));assert len(paths)==1
        doc=json.loads(paths[0].read_text())["arguments"]["document"]
    else:
        doc=design();doc["specification"]["objective"]="x"*300000
    compact=json.dumps(doc,ensure_ascii=False,separators=(",",":"))
    assert len(compact)>24000
    submitted=[];audit=[{}]
    with scope(MODE):
        tool=make_design_submission("idea_generator",tmp_path,submitted,audit,structured_document=True)
        tool.invoke({"document":doc})
    assert len(submitted)==1 and json.loads((tmp_path/"design-proposal.json").read_text())==doc
    assert audit[-1]["design_submission_validation"][-1]["maximum_characters"] is None
    # Removing required schema fields remains a rejection, regardless of size.
    other=tmp_path/"invalid";other.mkdir();submitted=[];audit=[{}]
    with scope(MODE):
        tool=make_design_submission("idea_generator",other,submitted,audit,structured_document=True)
        bad=copy.deepcopy(doc);bad.pop("selected_id")
        answer=tool.invoke({"document":bad})
    assert not submitted and not (other/"design-proposal.json").exists()

def test_proactive_lossless_compaction_pins_current_required_inputs(tmp_path):
    old="Tool result for read_file:\n"+"old evidence\n"*8000
    pinned="required complete review page "+"v"*45000
    latest="Tool result for submit_ideas:\nlatest exact validation error"
    inputs=[{"role":"user","content":"task stays complete"},
        {"role":"user","content":old},
        {"role":"user","content":"Tool result for read_revision_inputs:\n"+pinned},
        {"role":"user","content":latest}]
    original=copy.deepcopy(inputs)
    packed,audit=bound_worker_inputs(inputs,"instructions",[],tmp_path,max_characters=None,
        target_characters=60000,protected_outputs=(pinned,))
    assert inputs==original and packed[0]==inputs[0] and packed[-2:]==inputs[-2:]
    assert audit["characters_saved"]>50000 and request_characters(packed,"instructions",[])<60000
    ref=json.loads(packed[1]["content"])["_bioalgo_history_reference"]
    restored="".join((tmp_path/name).read_text() for name in ref["parts"])
    assert restored==old and hashlib.sha256(restored.encode()).hexdigest()==ref["sha256"]
    # A soft target cannot reject mandatory full evidence just because it is large.
    packed,audit=bound_worker_inputs(inputs,"instructions",[],tmp_path,max_characters=None,
        target_characters=1000,protected_outputs=(pinned,))
    assert packed[-2:]==inputs[-2:] and not audit["target_met"]

def test_no_local_input_or_output_quota_in_provider_payload(tmp_path,monkeypatch):
    p=provider(tmp_path,monkeypatch);seen=[]
    def transport(payload):seen.append(payload);return text_response("ok")
    monkeypatch.setattr(p,"_transport",transport)
    result=p.request([{"role":"user","content":"x"*500000}],role="idea_generator")
    assert result.text=="ok" and "max_output_tokens" not in seen[0]
    assert p.max_input_characters is None and p.generation_timeout is None

def test_no_generation_deadline_in_stream_decoder(monkeypatch):
    import bioalgo.response_stream as module
    class Stream:
        sent=False
        def read1(self,n):
            if self.sent:return b""
            self.sent=True
            return b'data: {"type":"response.completed","response":{"status":"completed","output":[]}}\n\n'
    times=iter([0,1000000,2000000,3000000,4000000,5000000])
    monkeypatch.setattr(module.time,"monotonic",lambda:next(times,6000000))
    got=module.read_response_stream(Stream(),{},seconds=None,limit=None,event_limit=None)
    assert got["status"]=="completed"

def test_unrestricted_auxiliary_schemas_and_legacy_isolation():
    from bioalgo.experiment_manager import experiment_submission_schema
    from bioalgo.research_submission import research_submission_arguments
    from bioalgo.source_probe import validate_probe
    with scope(MODE):
        schema=experiment_submission_schema(with_evidence=True).model_json_schema()
        assert "maxItems" not in schema["properties"]["evidence_refs"]
        assert "maxItems" not in schema["properties"]["target_checks"]
        edits=[{"old_string":f"marker{i:03d};", "new_string":f"new{i:03d};"} for i in range(40)]
        research_submission_arguments().model_validate({"base_sha256":"a"*64,"edits":edits})
        validate_probe("def probe(module):\n    #"+"x"*15000+"\n    return {}\n", [f"field{i}" for i in range(30)])
    assert experiment_submission_schema(with_evidence=True).model_json_schema()["properties"]["evidence_refs"]["maxItems"]==12
