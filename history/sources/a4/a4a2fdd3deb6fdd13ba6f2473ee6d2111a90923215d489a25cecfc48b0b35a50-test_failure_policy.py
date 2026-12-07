"""Offline operational routing; no model requests or scientific executions."""
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
import json,runpy,sys,uuid,hashlib
import pytest
from bioalgo import copykat_campaign as campaign
from bioalgo.provider import ProviderError
from bioalgo.autonomy_seal import verify_events
from bioalgo.experiment_manager import CandidateArchive
from bioalgo.util import read_json
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R.parents[2]/'cna_wgd_agent/tests'))
from test_copykat_campaign_flow import framework
from test_denovo_campaign import denovo
P=runpy.run_path(str(R/'studio/failure_policy.py'))
CATEGORY='upstream_response_failed'

def failure():
 return ProviderError(CATEGORY,'Offline explicit failed response',diagnostic={'phase':'parse','remote_api_error':{'code':'invalid_prompt','type':'invalid_request_error','message_present':True}})

def check_block(root,result,measured):
 assert result['status']=='blocked' and result['category']==CATEGORY
 assert result['measured_candidate_count']==measured and not result['scientific_qualification']
 folder=root/'runs/policy'
 events=verify_events(folder)
 assert not any(e['event']=='automatic_submission_retry' for e in events)
 assert not list((folder/'stages').glob('*-submission-1'))
 assert not list(folder.glob('*delivery'))
 assert not list((folder/'stages').glob('round-003*'))
 return folder

@pytest.mark.parametrize('role',['experiment_manager','developer','code_reviewer','researcher'])
def test_parent_first_failure_stops_without_candidate(framework,monkeypatch,role):
 root,config,_,replays=framework;config['max_rounds']=5
 original=campaign.DeepAgentsWorker.run;calls=[]
 def run(self,current,*a,**kw):
  if current==role:calls.append(current);raise failure()
  return original(self,current,*a,**kw)
 monkeypatch.setattr(campaign.DeepAgentsWorker,'run',run)
 with P['install'](campaign):result=campaign.run_campaign(root,config,'policy')
 folder=check_block(root,result,0)
 assert len(calls)==1 and not replays
 assert not list((folder/'stages').glob('round-002*'))

@pytest.mark.parametrize('role',['literature_researcher','idea_generator','developer','code_reviewer'])
def test_denovo_first_failure_stops_without_candidate(denovo,monkeypatch,role):
 root,config,_,replays,_,_=denovo;config['max_rounds']=5
 original=campaign.DeepAgentsWorker.run;calls=[]
 def run(self,current,*a,**kw):
  if current==role:calls.append(current);raise failure()
  return original(self,current,*a,**kw)
 monkeypatch.setattr(campaign.DeepAgentsWorker,'run',run)
 with P['install'](campaign):result=campaign.run_campaign(root,config,'policy')
 folder=check_block(root,result,0)
 assert len(calls)==1 and not replays
 assert not list((folder/'stages').glob('round-002*'))
 assert not CandidateArchive(folder/'archive').records()

@pytest.mark.parametrize('route',['parent','denovo'])
@pytest.mark.parametrize('role',['experiment_manager','developer','performance_analyst'])
def test_later_failure_retains_measured_archive(request,monkeypatch,route,role):
 values=request.getfixturevalue('framework' if route=='parent' else 'denovo')
 root,config,_,replays=values[:4];config['max_rounds']=5
 original=campaign.DeepAgentsWorker.run;calls=[]
 target=1 if role=='performance_analyst' or (route=='denovo' and role=='experiment_manager') else 2
 def run(self,current,*a,**kw):
  if current==role:
   calls.append(current)
   if len(calls)==target:raise failure()
  return original(self,current,*a,**kw)
 monkeypatch.setattr(campaign.DeepAgentsWorker,'run',run)
 with P['install'](campaign):result=campaign.run_campaign(root,config,'policy')
 folder=check_block(root,result,1)
 assert len(calls)==target and not replays
 records=CandidateArchive(folder/'archive').records()
 assert {r['id'] for r in records}==({'seed','round-001'} if route=='parent' else {'round-001'})
 assert read_json(folder/'round-001-feedback.json')['measurement_identity']['candidate_id']=='round-001'
 assert not (folder/'round-002-feedback.json').exists()

def test_model_output_correction_still_uses_bounded_existing_retry(framework,monkeypatch):
 root,config,_,_=framework;config['max_rounds']=1
 original=campaign.DeepAgentsWorker.run;calls=[]
 def run(self,role,*a,**kw):
  if role=='experiment_manager':
   calls.append(role)
   if len(calls)==1:raise ProviderError('model_output','Offline invalid submission')
  return original(self,role,*a,**kw)
 monkeypatch.setattr(campaign.DeepAgentsWorker,'run',run)
 with P['install'](campaign):result=campaign.run_campaign(root,config,'policy')
 assert result['status']=='not_qualified' and result['measured_candidate_count']==1 and len(calls)==2
 assert sum(e['event']=='automatic_submission_retry' for e in verify_events(root/'runs/policy'))==1

def test_scoped_policy_restores_exact_object_on_nested_exception():
 old=campaign.OPERATIONAL_PROVIDER_FAILURES
 with pytest.raises(RuntimeError):
  with P['install'](campaign):
   outer=campaign.OPERATIONAL_PROVIDER_FAILURES
   assert outer==old|{CATEGORY}
   with P['install'](campaign):assert campaign.OPERATIONAL_PROVIDER_FAILURES==outer
   assert campaign.OPERATIONAL_PROVIDER_FAILURES is outer
   raise RuntimeError('fixture')
 assert campaign.OPERATIONAL_PROVIDER_FAILURES is old

@pytest.mark.parametrize('route',['parent','denovo'])
@pytest.mark.parametrize('fail',[False,True])
def test_actual_lane_enters_policy_and_seals_file(tmp_path,monkeypatch,route,fail):
 import bioalgo.autonomy_seal as seals
 lane=runpy.run_path(str(R/'studio/lane.py'));run=lane['run'];g=run.__globals__
 iid=str(uuid.uuid4());state=tmp_path/'state';folder=state/'invocations'/iid;folder.mkdir(parents=True)
 manifest={'invocation_id':iid,'options':{'route':'dual'},'model_config':{},'run_prefix':'offline','ownership_token':'fixture'}
 (folder/'manifest.json').write_text(json.dumps(manifest));(folder/'desired.json').write_text('{"mode":"run"}')
 (folder/(route+'.json')).write_text('{}')
 monkeypatch.setitem(g,'STATE',state);monkeypatch.setitem(g,'PROJECT',tmp_path)
 monkeypatch.setitem(g,'PATHS',{})
 # The real lane's scoped orchestration executes; provider/scientific operations are offline boundaries.
 dest=tmp_path/'owned-run';dest.mkdir();captures=[]
 class Seal:
  def __init__(self,folder):self.folder=folder
  def create(self,config,files):captures.extend(files);return config
 monkeypatch.setattr(seals,'CampaignSeal',Seal)
 provider=SimpleNamespace(log_path=dest/'model_requests.jsonl',transport_pause_handler=None,role_budget=lambda *a,**kw:nullcontext())
 monkeypatch.setattr(campaign,'provider_for',lambda *a:provider)
 old=campaign.OPERATIONAL_PROVIDER_FAILURES
 # Preserve globals replaced by the real lane even though its worker process normally exits.
 monkeypatch.setattr(campaign,'RoundDeadline',campaign.RoundDeadline)
 monkeypatch.setattr(campaign,'CampaignSeal',campaign.CampaignSeal)
 def work(project,config,prefix):
  assert CATEGORY in campaign.OPERATIONAL_PROVIDER_FAILURES
  campaign.provider_for(dest,config)
  campaign.CampaignSeal(dest).create({},[])
  assert R/'studio/failure_policy.py' in captures
  if fail:raise failure()
  return {'status':'not_qualified'}
 monkeypatch.setattr(campaign,'run_campaign',work)
 assert run(iid,route)==(1 if fail else 0)
 assert campaign.OPERATIONAL_PROVIDER_FAILURES is old
 assert (dest/'model_requests.jsonl').read_bytes()==b''
 assert R/'studio/lane.py' in captures

def test_exact_science_cache_default_and_watch_bindings_unchanged():
 old=R.parent/'cna-wgd-scratchcontract-20261116-r1'
 a=read_json(old/'studio/runtime-paths.json');b=read_json(R/'studio/runtime-paths.json')
 assert a['workflow_sources']==b['workflow_sources'] and a['transport_overrides']==b['transport_overrides']
 for f in ['dual.yaml','runtime_error_watch.py','studio/planning_guidance.py','studio_dispatch_v2.py']:
  assert (old/f).read_bytes()==(R/f).read_bytes()
 for p in (old/'studio').glob('*.py'):
  if p.name!='lane.py':assert p.read_bytes()==(R/'studio'/p.name).read_bytes()
