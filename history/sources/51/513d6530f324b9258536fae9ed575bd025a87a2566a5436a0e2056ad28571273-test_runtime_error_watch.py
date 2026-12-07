from pathlib import Path
import json,runpy,time
import pytest
R=Path(__file__).resolve().parents[1]
M=runpy.run_path(str(R/'runtime_error_watch.py'))
def put(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))
@pytest.mark.parametrize('category',['timeout','quota','protocol','model_output'])
def test_model_errors_trigger_even_if_received(tmp_path,category):
 p=tmp_path/'model_requests.jsonl';p.write_text(json.dumps({'event':'request_end','request_id':'x','completion':'received','category':category})+'\n')
 assert M['first_error'](tmp_path,set())['category']==category
@pytest.mark.parametrize('code',[1,-9,137])
def test_failed_candidate_job_triggers(tmp_path,code):
 put(tmp_path/'stages/round-001/eval/jobs/candidate/job.json',{'status':'failed','exit_code':code})
 assert M['first_error'](tmp_path,set())['exit_code']==code
def test_unqualified_science_and_inflight_calls_do_not_trigger(tmp_path):
 put(tmp_path/'status.json',{'status':'not_qualified','scientific_qualification':False})
 (tmp_path/'model_requests.jsonl').write_text(json.dumps({'event':'request_start','request_id':'a'})+'\n'+json.dumps({'event':'request_end','request_id':'b','category':None,'completion':'received'})+'\n'+b'partial'.decode())
 put(tmp_path/'stages/round/eval/jobs/candidate/job.json',{'status':'completed','exit_code':0})
 put(tmp_path/'stages/round/eval/jobs/candidate/output/job.json',{'status':'failed','exit_code':1})
 assert M['first_error'](tmp_path,set()) is None
def test_unhandled_context_failure_triggers(tmp_path):
 put(tmp_path/'status.json',{'status':'blocked','category':'context_integrity'})
 assert M['first_error'](tmp_path,set())['kind']=='campaign_error'
def test_stage_failure_triggers(tmp_path):
 (tmp_path/'campaign-events.jsonl').write_text(json.dumps({'event':'stage_failed','payload':{'name':'x'}})+'\n')
 assert M['first_error'](tmp_path,set())['kind']=='stage_error'
def test_cancellation_append_only_preserves_completed_requests(tmp_path):
 rows=[{'event':'request_start','request_id':x,'role':'developer','timestamp':time.time()-1} for x in ['a','b']]
 rows.append({'event':'request_end','request_id':'a','completion':'received','usage':{'total_tokens':4}})
 raw=''.join(json.dumps(r)+'\n' for r in rows).encode();p=tmp_path/'model_requests.jsonl';p.write_bytes(raw)
 terminal={'cleanup':{'parent':{'status':'confirmed'},'denovo':{'status':'confirmed'}}}
 added=M['finalize_unknown'](tmp_path,'stop-1',terminal)
 assert p.read_bytes().startswith(raw) and len(added)==1
 assert added[0]['request_id']=='b' and added[0]['completion']=='unknown' and not added[0]['usage']
 assert M['finalize_unknown'](tmp_path,'stop-1',terminal)==[]
def test_no_cancellation_receipt_without_confirmed_cleanup(tmp_path):
 with pytest.raises(AssertionError):M['finalize_unknown'](tmp_path,'x',{'cleanup':{'denovo':{'status':'unresolved'}}})
def test_truncated_ledger_never_rewritten(tmp_path):
 p=tmp_path/'model_requests.jsonl';p.write_bytes(b'partial')
 with pytest.raises(AssertionError):M['finalize_unknown'](tmp_path,'x',{'cleanup':{'denovo':{'status':'confirmed'}}})
 assert p.read_bytes()==b'partial'
