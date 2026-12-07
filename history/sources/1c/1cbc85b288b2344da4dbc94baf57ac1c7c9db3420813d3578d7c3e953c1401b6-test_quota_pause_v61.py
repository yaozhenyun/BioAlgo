
import importlib.util,json,threading,time,runpy,io
from pathlib import Path
from urllib.error import HTTPError
import pytest
from bioalgo.provider import Provider,ProviderError
from bioalgo.response_stream import StreamDisconnected
R=Path(__file__).resolve().parents[1]
Q={'code':'credit_balance_exhausted','type':'insufficient_quota','message':'secret-detail'}
def response():return {'status':'completed','output':[{'type':'message','role':'assistant','content':[{'type':'output_text','text':'ok'}]}]}
@pytest.fixture
def f():
 spec=importlib.util.spec_from_file_location('quota_fixture',R/'evidence/test_pause_integration.py')
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 case=mod.IntegrationTests(methodName='runTest');case.setUp()
 try:yield case
 finally:case.tearDown();case.doCleanups()
@pytest.mark.parametrize('mode',['failed','http429','partial','direct'])
def test_quota_wait_then_same_request_with_new_key(f,mode):
 p=f.provider;p.max_retries=0;p.streaming=True
 if mode=='direct':f.gate.relay_enabled=False
 calls=[];keys=[]
 def transport(payload):
  calls.append(payload);keys.append(p._key)
  if len(calls)==1:
   if mode=='http429':raise HTTPError('http://fixture',429,'fixture',{},io.BytesIO(json.dumps({'error':Q}).encode()))
   if mode=='partial':
    p._transport_state.stats['api_quota_exhausted']=True
    raise StreamDisconnected('fixture')
   return {'status':'failed','error':Q,'output':[]}
  return response()
 p._transport=transport
 f.gate.refresh_credentials=lambda provider:setattr(provider,'_key','rotated-fixture')
 c=f.control.Controller(engine_runner=f.engine.main)
 def work():
  try:
   with p.role_budget('developer',max_requests=3,timeout_seconds=20) as b:
    f.outcome['before']=b.id;f.outcome['response']=p.request('original',role='developer');f.outcome['after']=b.snapshot()
  except BaseException as exc:f.outcome['error']=str(exc)
 f.worker=threading.Thread(target=work);f.worker.start();f.sleeper.wait(1)
 held=f.desired();assert held['holds']['manual']['context']['source']=='quota_exhausted'
 assert f.worker.is_alive() and len(calls)==1
 end=[x for x in f.ledger() if x['event']=='request_end'][0]
 assert end['completion']==('unknown' if mode=='partial' else 'received')
 watch=runpy.run_path(str(R/'runtime_error_watch.py'));assert watch['first_error'](f.run_folder,set()) is None
 snap=p.role_budget_snapshot();f.clock.advance(1000);time.sleep(.02)
 assert p.role_budget_snapshot()['remaining_seconds']==snap['remaining_seconds'] and len(calls)==1
 seen=f.status(c);assert seen['can_resume'] and seen['state']=='stopped'
 if mode=='partial':assert f.resume(c,held,[])['status']=='rejected'
 assert f.resume(c,held,[end['request_id']] if mode=='partial' else [])['status']=='succeeded'
 f.sleeper.tick();f.worker.join(5);assert not f.worker.is_alive() and 'error' not in f.outcome,f.outcome
 assert calls[0]==calls[1] and keys[1]=='rotated-fixture' and keys[0]!=keys[1]
 assert f.outcome['after']['id']==f.outcome['before'] and f.outcome['after']['paused_seconds']==1000
 assert [x for x in f.ledger() if x['event']=='request_end'][0]==end
 assert [x for x in f.ledger() if x['event']=='retry_scheduled'][0]['authorized_quota_resume']
 assert 'secret-detail' not in p.log_path.read_text()
def test_repeated_quota_needs_separate_manual_continue(f):
 p=f.provider;p.max_retries=0;calls=[];episodes=[];c=f.control.Controller(engine_runner=f.engine.main)
 def transport(payload):
  calls.append(payload)
  return {'status':'failed','error':Q,'output':[]} if len(calls)<3 else response()
 def resume(_):
  held=f.desired();episodes.append(held['pause_episode_id']);assert len(calls)==len(episodes)
  assert f.resume(c,held,[])['status']=='succeeded'
 p._transport=transport;f.gate.sleep=resume
 assert p.request('fixture').text=='ok';assert len(calls)==3 and len(set(episodes))==2
def test_discard_while_quota_paused(f):
 p=f.provider;p._transport=lambda _:{'status':'failed','error':Q,'output':[]}
 f.worker=threading.Thread(target=f.worker_call);f.worker.start();f.sleeper.wait(1)
 f.protocol.discard(f.folder,f.command('discard')['request_id']);f.sleeper.tick();f.worker.join(5)
 assert not f.worker.is_alive() and p.request_count==1
 assert f.outcome['error']['type']=='DiscardInvocation'
def test_rate_limit_without_exhaustion_still_errors(f):
 p=f.provider
 def transport(_):raise HTTPError('http://fixture',429,'fixture',{},io.BytesIO(b'{"error":{"code":"rate_limit_exceeded"}}'))
 p._transport=transport
 with pytest.raises(ProviderError):p.request('fixture')
 assert f.desired()['mode']=='run' and p.request_count==1
def test_watcher_still_stops_other_errors(tmp_path):
 m=runpy.run_path(str(R/'runtime_error_watch.py'))
 for category in ['timeout','quota','authentication','model_output']:
  (tmp_path/'model_requests.jsonl').write_text(json.dumps({'event':'request_end','request_id':'a','category':category})+'\n')
  assert m['first_error'](tmp_path,set())['category']==category
def test_defaults_and_science():
 import yaml
 old=R.parent/'cna-wgd-preparedcache-20261115-r1'
 a=yaml.safe_load((old/'dual.yaml').read_text());b=yaml.safe_load((R/'dual.yaml').read_text())
 prior=R.parent/'cna-wgd-review-controls-20261129-r4/dual.yaml'
 prior_cfg=yaml.safe_load(prior.read_text())
 seed=json.loads((R/'evidence/parent-seed-provenance.json').read_text())['seed_config']
 assert prior_cfg['seed_candidate']['code_sha256']=='41a764cfef97ed82451908a536716fb846d874b7b7b1cb6442ef79be0f6132ba'
 assert b=={**prior_cfg,'seed_candidate':seed,
            'resolved_search_merit_version':'joint-cna-wgd-subclone-v2-search-coverage-v2'}
 assert b.pop('subclone_refit_guidance') is True
 a.pop('provider');policy=b.pop('provider')
 assert b.pop('real_data_acceptance')=='copykat-relative-10-v1'
 vision=json.loads(Path('/opt/bioalgo/runtime/probes/he-resnet18-offline-20261125-r1/image-build-receipt.json').read_text())
 assert a.pop('candidate_image')==vision['base']
 assert b.pop('candidate_image')==vision['image']
 assert a.pop('resolved_search_merit_version')=='joint-cna-wgd-subclone-v2'
 assert b.pop('resolved_search_merit_version')=='joint-cna-wgd-subclone-v2-search-coverage-v2'
 assert a.pop('seed_candidate')==prior_cfg['seed_candidate']
 assert b.pop('seed_candidate')==seed
 assert a==b
 old_provider=yaml.safe_load((R.parent/'cna-wgd-wgdliterature-20261114-r1/dual.yaml').read_text())['provider']
 assert old_provider['socket_timeout_seconds']==120
 assert policy==dict(old_provider,socket_timeout_seconds=300)
 mod=runpy.run_path(str(R/'studio/model_config.py'));mod['credentials'].__globals__['private']=lambda _:dict(api_key='offline',base_url='http://127.0.0.1:18765/v1')
 auth=mod['credentials']();assert auth['model']=='gpt-6.2-sol' and auth['secondary_model']=='gpt-6.2-sol'

def test_dual_lane_hold_stops_next_request_without_losing_other_context(f):
 p=f.provider;p.max_retries=0;p._transport=lambda _:{'status':'failed','error':Q,'output':[]}
 f.worker=threading.Thread(target=f.worker_call);f.worker.start();f.sleeper.wait(1)
 other=Provider(f.root/'other-ledger',max_retries=0);calls=[]
 other._transport=lambda payload:(calls.append(payload) or response())
 sleeper=type(f.sleeper)()
 gate=f.lane.PauseGate(f.folder,'denovo',relay_enabled=True,clock=f.clock.monotonic,sleeper=sleeper)
 gate.wrap_provider(other);result=[]
 thread=threading.Thread(target=lambda:result.append(other.request('retained-other')))
 thread.start();sleeper.wait(1)
 assert thread.is_alive() and not calls and other.request_count==0
 held=f.desired();f.protocol.manual_resume(f.folder,dict(request_id=f.command('resume')['request_id'],
  expected_pause_episode_id=held['pause_episode_id'],expected_pause_revision=held['pause_revision'],ack_unknown_request_ids=[]),[])
 p._transport=lambda _:response()
 sleeper.tick();f.sleeper.tick();thread.join(5);f.worker.join(5)
 assert not thread.is_alive() and not f.worker.is_alive() and len(calls)==1
 assert result[0].text=='ok' and 'error' not in f.outcome
