from pathlib import Path
import io,json,runpy,sys
import pytest
from bioalgo.provider import Provider,ProviderError,parse_response
from bioalgo.response_stream import remember_api_error,read_response_stream,StreamProtocolError
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'tests'))
sys.path.insert(1,str(R.parent/'cna-wgd-astra-20261114-r1/tests'))
sys.path.insert(0,str(R.parents[2]/'cna_wgd_agent/tests'))
from test_quota_pause_v61 import f
from test_efficient_rounds import EFFICIENT,inputs_for
from bioalgo.workers import DeepAgentsWorker
W=runpy.run_path(str(R/'runtime_error_watch.py'))
PUBLIC_CODES=['server_error','rate_limit_exceeded','invalid_prompt','data_residency_mismatch',
 'bio_policy','misalignment_policy_violation','vector_store_timeout','invalid_image',
 'invalid_image_format','invalid_base64_image','invalid_image_url','image_too_large','image_too_small',
 'image_parse_error','image_content_policy_violation','invalid_image_mode','image_file_too_large',
 'unsupported_image_media_type','empty_image_file','failed_to_download_image','image_file_not_found','server_is_overloaded']
SECRET='private-fixture-value-must-not-be-logged'

def failed(code='server_error',kind='server_error'):
 return {'id':'response-fixture','status':'failed','model':'fixture','error':{'code':code,'type':kind,'message':SECRET,'param':SECRET},
         'output':[{'type':'function_call','call_id':'partial-tool','name':'submit_experiment','arguments':'{}'},
                   {'type':'message','role':'assistant','content':[{'type':'output_text','text':SECRET}]}]}
def events(*values):return io.BytesIO(b''.join(('data: '+json.dumps(x)+'\n\n').encode() for x in values))

def ends(p):return [json.loads(x) for x in p.log_path.read_text().splitlines() if json.loads(x).get('event')=='request_end']

@pytest.mark.parametrize('code',PUBLIC_CODES)
def test_public_error_codes_remain_diagnostic_not_quota(code):
 stats={};remember_api_error(stats,{'code':code,'type':'server_error','message':SECRET,'param':SECRET})
 assert stats['remote_api_error']['code']==code
 assert stats['remote_api_error']['type']=='server_error'
 assert stats['remote_api_error']['message_present'] and stats['remote_api_error']['param_present']
 assert not stats.get('api_quota_exhausted') and SECRET not in json.dumps(stats)

@pytest.mark.parametrize('unknown',[SECRET,None,123,{},[],True])
def test_unknown_codes_types_never_enter_log(unknown):
 stats={};remember_api_error(stats,{'code':unknown,'type':unknown,'message':SECRET,'param':SECRET})
 assert stats['remote_api_error']['code']==stats['remote_api_error']['type']=='other'
 assert not stats.get('api_quota_exhausted') and SECRET not in json.dumps(stats)

@pytest.mark.parametrize('q',[{'code':'credit_balance_exhausted'},{'code':'insufficient_quota'},{'type':'insufficient_quota'}])
def test_quota_sticky_across_later_errors(q):
 stats={};remember_api_error(stats,q);remember_api_error(stats,{'code':'server_error','type':'server_error'})
 assert stats['api_quota_exhausted'] is True

@pytest.mark.parametrize('mode',['json','sse_nested','sse_flattened'])
@pytest.mark.parametrize('code',['server_error','rate_limit_exceeded','invalid_prompt',SECRET])
def test_received_failed_response_has_operational_category_no_retry_or_executable_output(f,mode,code):
 p=f.provider;p.max_retries=1;calls=[]
 def transport(payload):
  calls.append(payload);f.clock.advance(2)
  envelope=failed(code)
  if mode=='json':return envelope
  event={'type':'error','error':envelope['error']} if mode=='sse_nested' else {'type':'error',**envelope['error']}
  return read_response_stream(events(event,{'type':'response.failed','response':envelope}),p._transport_state.stats)
 p._transport=transport
 with p.role_budget('experiment_manager',max_requests=3,timeout_seconds=20) as budget:
  with pytest.raises(ProviderError) as exc:p.request('retained context',role='experiment_manager')
  assert exc.value.category=='upstream_response_failed'
  assert budget.requests==1 and budget.snapshot()['remaining_seconds']==18
 assert len(calls)==1 and p.request_count==1 and f.desired()['mode']=='run'
 end=ends(p)[0];assert end['category']=='upstream_response_failed' and end['completion']=='received'
 obs=end['diagnostic']['transport_observation'];assert obs['terminal_response_status']=='failed'
 assert obs['remote_api_error']['code']==(code if code!=SECRET else 'other')
 assert not obs.get('api_quota_exhausted') and not any(x.get('event')=='retry_scheduled' for x in f.ledger())
 assert W['first_error'](f.run_folder,set(),lane_state=f.gate.value,pending_pauses={},now=0)['category']=='upstream_response_failed'
 assert SECRET not in p.log_path.read_text()

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_manager_does_not_repair_or_execute_failed_partial_submission(f,backend):
 p=f.provider;p.unrestricted=True;p.engineering_limits=dict(EFFICIENT,model_budget_multiplier=4)
 p.max_retries=1;p.request_limit=None;p.max_input_characters=None;p.max_output_tokens=None
 tool,artifacts,args,initial,prompt=inputs_for('experiment_manager');calls=[]
 p._transport=lambda payload:(calls.append(payload) or failed())
 root=f.run_folder/'workers'
 with pytest.raises(ProviderError) as exc:
  with p.role_budget('experiment_manager',max_requests=24,timeout_seconds=7200,unrestricted=True):
   DeepAgentsWorker(p,backend,explicit_submission=True).run('experiment_manager',prompt,root,required_artifacts=artifacts,initial_files=initial)
 assert exc.value.category=='upstream_response_failed' and len(calls)==1
 assert len(list(root.glob('session_*')))==1
 assert not list(root.glob('**/experiment.json'))
 assert len(ends(p))==1 and ends(p)[0]['completion']=='received'

def test_native_capability_failure_does_not_fallback_to_different_protocol(f):
 p=f.provider;calls=[];p._transport=lambda payload:(calls.append(payload) or failed())
 result=p._probe_backend('capability','auto',True)
 assert result['supported'] is False and result['category']=='upstream_response_failed'
 assert result['requests']==1 and len(calls)==1

def test_partial_stream_error_without_terminal_remains_unknown(f):
 p=f.provider;p.streaming=True;p.max_retries=1
 def transport(_):return read_response_stream(events({'type':'error','code':'server_error','message':SECRET}),p._transport_state.stats)
 p._transport=transport
 with pytest.raises(ProviderError) as exc:p.request('fixture')
 assert exc.value.category=='protocol' and ends(p)[0]['completion']=='unknown'
 assert p.request_count==1 and f.desired()['mode']=='run'
 assert W['first_error'](f.run_folder,set(),lane_state=f.gate.value,pending_pauses={},now=0)['category']=='protocol'

def test_failed_partial_tools_never_parse_as_completed():
 with pytest.raises(ProviderError,match='upstream_response_failed'):parse_response(failed())
 with pytest.raises(ProviderError,match='model_output'):parse_response({'status':'incomplete','output':[]})

def test_old_incident_only_proves_failed_response_not_specific_error_code():
 incident=json.loads((R/'evidence/observed-terminal-incident.json').read_text())
 parent=next(x for rid,x in incident['runs'].items() if rid.endswith('-parent'))
 end=parent['errors'][0];obs=end['diagnostic']['transport_observation']
 assert end['completion']=='received' and end['category']=='model_output'
 assert obs['terminal_response_status']=='failed' and obs['remote_api_error']['code']=='other'
 assert end['request_id']=='b7965d7cd9f84d78ac14e02af087e214'
 # Recorded evidence has no recoverable original public code. Never manufacture one.
 assert 'Specific upstream cause is unavailable' in incident['diagnosis']
