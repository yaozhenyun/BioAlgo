from pathlib import Path
import importlib.util,runpy,json,threading,time,hashlib,uuid
import pytest
from bioalgo.response_stream import StreamGenerationTimeout
R=Path(__file__).resolve().parents[1]
W=runpy.run_path(str(R/'runtime_error_watch.py'))
def response():return {'status':'completed','model':'fixture','output':[{'type':'message','role':'assistant','content':[{'type':'output_text','text':'ok'}]}]}
@pytest.fixture
def f():
 spec=importlib.util.spec_from_file_location('new_pause_integration',R/'evidence/test_pause_integration.py')
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 case=mod.IntegrationTests(methodName='runTest');case.setUp()
 try:yield case
 finally:case.tearDown();case.doCleanups()

@pytest.mark.parametrize('mode',['relay','generation','quota'])
def test_pause_receipt_prevents_watch_stop_but_requires_real_resume(f,mode):
 p=f.provider;p.unrestricted=True;p.max_retries=0;p.streaming=True
 calls=[];race=[];pending={}
 original_record=p._record
 def recorded(row):
  original_record(row)
  if row.get('event')=='request_end' and row.get('category'):
   race.append(W['first_error'](f.run_folder,set(),lane_state=f.gate.value,pending_pauses=pending,now=10))
 p._record=recorded
 def transport(payload):
  calls.append(payload)
  if len(calls)==1:
   if mode=='relay':raise ConnectionResetError('fixture network unavailable')
   if mode=='generation':raise StreamGenerationTimeout('fixture generation deadline')
   return {'status':'failed','error':{'code':'credit_balance_exhausted','type':'insufficient_quota'},'output':[]}
  return response()
 p._transport=transport
 f.worker=threading.Thread(target=f.worker_call);f.worker.start();f.sleeper.wait(1)
 assert race==[None]
 end=next(r for r in f.ledger() if r.get('event')=='request_end')
 receipt=next(r for r in f.ledger() if r.get('event')=='transport_pause_registered')
 assert receipt['request_id']==end['request_id'] and receipt['lane']=='parent'
 assert receipt['request_end_sha256']==hashlib.sha256(json.dumps(end,sort_keys=True).encode()).hexdigest()
 assert receipt['reason']=={'relay':'relay_unavailable','generation':'generation_timeout','quota':'quota_exhausted'}[mode]
 assert W['first_error'](f.run_folder,set(),lane_state=f.gate.value,pending_pauses=pending,now=1000) is None
 snapshot=p.role_budget_snapshot();f.clock.advance(100);time.sleep(.02)
 assert len(calls)==1 and f.worker.is_alive() and p.role_budget_snapshot()['remaining_seconds']==snapshot['remaining_seconds']
 controller=f.control.Controller(engine_runner=f.engine.main);held=f.desired()
 assert f.status(controller)['can_resume']
 if end['completion']=='unknown':
  assert f.resume(controller,held,[])['error']['code']=='unknown_confirmation_required'
  assert len(calls)==1
 assert f.resume(controller,held,[end['request_id']] if end['completion']=='unknown' else [])['status']=='succeeded'
 f.sleeper.tick();f.worker.join(5)
 assert not f.worker.is_alive() and 'error' not in f.outcome,f.outcome
 assert len(calls)==2 and p.request_count==2 and calls[0]==calls[1]
 assert next(r for r in f.ledger() if r.get('event')=='request_end')==end
 assert W['first_error'](f.run_folder,set(),lane_state=f.gate.value,pending_pauses=pending,now=1001) is None
 assert f.outcome['final_snapshot']['requests']==2 and f.outcome['final_snapshot']['paused_seconds']==100

def failure():
 return {'event':'request_end','request_id':'request-a','category':'protocol','completion':'unknown','diagnostic':{
  'phase':'transport','endpoint':{'scheme':'http','hostname':'127.0.0.1','port':18765,'path':'/v1/responses'},
  'exception_classes':['StreamDisconnected'],'transport_observation':{}}}
def marker(row):
 return {'event':'transport_pause_registered','source':'studio_pause_gate','schema_version':1,'request_id':row['request_id'],
 'lane':'parent','reason':'relay_unavailable','category':row['category'],'completion':row['completion'],
 'request_end_sha256':hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest(),
 'pause_episode_id':str(uuid.uuid4()),'pause_revision':1,'hold_id':str(uuid.uuid4()),'pause_request_id':str(uuid.uuid4())}
def put_rows(path,rows):path.write_text(''.join(json.dumps(r,sort_keys=True)+chr(10) for r in rows))
STATE={'lane':'parent','relay_pause_enabled':True}

def test_missing_pause_receipt_has_bounded_grace_and_unrelated_error_still_stops(tmp_path):
 row=failure();p=tmp_path/'model_requests.jsonl';put_rows(p,[row]);pending={}
 assert W['first_error'](tmp_path,set(),lane_state=STATE,pending_pauses=pending,now=10) is None
 assert W['first_error'](tmp_path,set(),lane_state=STATE,pending_pauses=pending,now=19.9) is None
 assert W['first_error'](tmp_path,set(),lane_state=STATE,pending_pauses=pending,now=20)['request_id']=='request-a'
 other={'event':'request_end','request_id':'b','category':'authentication','completion':'received'}
 put_rows(p,[row,other])
 assert W['first_error'](tmp_path,set(),lane_state=STATE,pending_pauses={},now=10)['request_id']=='b'

@pytest.mark.parametrize('field,value',[('request_end_sha256','bad'),('request_id','other'),('lane','denovo'),('reason','quota_exhausted'),('source','untrusted'),('pause_episode_id','bad'),('pause_revision',0)])
def test_receipt_must_bind_exact_failure(tmp_path,field,value):
 row=failure();receipt=marker(row);receipt[field]=value
 put_rows(tmp_path/'model_requests.jsonl',[row,receipt])
 assert W['first_error'](tmp_path,set(),lane_state=STATE)['request_id']=='request-a'

@pytest.mark.parametrize('change',[
 {'phase':'parse'}, {'endpoint':{'scheme':'https','hostname':'api.example','port':443,'path':'/v1/responses'}},
 {'exception_classes':['ValueError']}, {'transport_observation':{'timeout_kind':'role_deadline'}}])
def test_unmanaged_protocol_failure_not_hidden(tmp_path,change):
 row=failure();row['diagnostic'].update(change)
 put_rows(tmp_path/'model_requests.jsonl',[row,marker(row)])
 assert W['first_error'](tmp_path,set(),lane_state=STATE,pending_pauses={},now=10)['kind']=='model_error'

def test_no_adapter_no_defer_and_candidate_errors_still_stop(tmp_path):
 row=failure();put_rows(tmp_path/'model_requests.jsonl',[row])
 assert W['first_error'](tmp_path,set(),lane_state={'lane':'parent','relay_pause_enabled':False},pending_pauses={},now=0)['kind']=='model_error'
 put_rows(tmp_path/'model_requests.jsonl',[row,marker(row)])
 p=tmp_path/'stages/r/e/jobs/candidate/job.json';p.parent.mkdir(parents=True);p.write_text(json.dumps({'status':'timed_out','exit_code':137}))
 assert W['first_error'](tmp_path,set(),lane_state=STATE)['kind']=='candidate_execution_error'

def test_registered_failure_kept_after_resume_does_not_mask_later_failure(tmp_path):
 row=failure();other={'event':'request_end','request_id':'next','category':'model_output','completion':'received'}
 put_rows(tmp_path/'model_requests.jsonl',[row,marker(row),other])
 assert W['first_error'](tmp_path,set(),lane_state=STATE)['request_id']=='next'

def test_live_incident_exact_rows_remain_unknown_and_are_pause_candidates(tmp_path):
 old=R.parent/'cna-wgd-runtimefeedback-20261116-r1'
 root=R.parents[2]/'external_runs/cna_wgd_agent'
 for lane in ['parent','denovo']:
  run=root/('studio-20261115T171155Z-2599118b-'+lane)
  ends=[json.loads(l) for l in (run/'model_requests.jsonl').read_text().splitlines() if json.loads(l).get('event')=='request_end' and json.loads(l).get('category')]
  assert len(ends)==1 and ends[0]['completion']=='unknown'
  state=json.loads((old/'state/invocations/62d14a66-cc3c-4731-bc2f-48d0202659f3'/(lane+'-state.json')).read_text())
  assert W['pause_candidate'](ends[0],state)=='relay_unavailable'
  case=tmp_path/lane;case.mkdir();put_rows(case/'model_requests.jsonl',ends)
  pending={}
  assert W['first_error'](case,set(),lane_state=state,pending_pauses=pending,now=0) is None
  assert W['first_error'](case,set(),lane_state=state,pending_pauses=pending,now=10)['request_id']==ends[0]['request_id']

def test_two_lanes_keep_individual_receipts_when_shared_hold_is_replaced(f):
 from bioalgo.provider import Provider
 first=f.provider
 first._transport=lambda payload:(_ for _ in ()).throw(ConnectionResetError('fixture'))
 f.worker=threading.Thread(target=f.worker_call);f.worker.start();f.sleeper.wait(1)
 run=f.runs/'studio-20261029T010203Z-12345678-denovo';run.mkdir()
 other=Provider(run/'model_requests.jsonl',max_retries=0)
 sleeper=type(f.sleeper)()
 gate=f.lane.PauseGate(f.folder,'denovo',relay_enabled=True,clock=f.clock.monotonic,sleeper=sleeper)
 gate.wrap_provider(other);gate.initialize_ledger(run)
 # Exercise the already-in-flight peer's failure boundary, not a new request
 # (new requests are correctly prevented by the first shared hold).
 row=failure();row['request_id']='peer-failure'
 other._record(row)
 context={'event':'request_failed','request_id':row['request_id'],'category':'protocol','completion':'unknown',
  'is_relay_outage':True,'generation_pause_eligible':False,'is_quota_exhausted':False}
 errors=[]
 def fail_peer():
  try:gate._transport_checkpoint(other,context)
  except BaseException as exc:errors.append(type(exc).__name__)
 thread=threading.Thread(target=fail_peer);thread.start();sleeper.wait(1)
 try:
  assert f.desired()['pause_revision']==2 and f.desired()['holds']['relay']['context']['lane']=='denovo'
  for path,state in [(f.run_folder,f.gate.value),(run,gate.value)]:
   assert W['first_error'](path,set(),lane_state=state,pending_pauses={},now=500) is None
  assert f.worker.is_alive() and thread.is_alive()
 finally:
  f.protocol.discard(f.folder,f.command('discard')['request_id']);f.sleeper.tick();sleeper.tick()
  f.worker.join(5);thread.join(5)
 assert not thread.is_alive() and not f.worker.is_alive()
 assert errors==['DiscardInvocation']
