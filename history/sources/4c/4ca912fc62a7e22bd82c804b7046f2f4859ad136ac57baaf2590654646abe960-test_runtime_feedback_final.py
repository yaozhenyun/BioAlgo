from pathlib import Path
import hashlib,json,runpy,sys
import pytest
from bioalgo import copykat_campaign as campaign
from bioalgo.copykat_cohort import cohort_policy
from bioalgo.provider import Provider
from bioalgo.workers import DeepAgentsWorker
R=Path(__file__).resolve().parents[1]
G=runpy.run_path(str(R/'studio/planning_guidance.py'))
BRIEF=G['RUNTIME_FEASIBILITY_BRIEF']
sys.path.insert(0,str(R.parents[2]/'cna_wgd_agent/tests'))
sys.path.insert(0,str(R.parent/'cna-wgd-stepanalyst-20261114-r1/tests'))
from test_copykat_campaign_flow import framework
from test_denovo_campaign import denovo
from test_efficient_rounds import inputs_for,EFFICIENT
from test_analysis_submission import tool_response,text_response

def test_sources_exact_and_diagnostic_limitations_preserved():
 incident=json.loads((R/'evidence/runtime-incident.json').read_text())
 for item in incident['sources']:
  assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['sha256']
 shared=json.loads((R/'evidence/shared-runtime-incident.json').read_text())
 assert json.dumps(shared,separators=(',',':')) in BRIEF
 assert 'histories' not in BRIEF and '/workspace/candidate.py' not in BRIEF
 assert incident['observed_public_input']=={'spots':3712,'genes':19755,'bins':801,'counts_dtype':'int64','maximum_over_all_inputs':False}
 assert incident['diagnostic']['instrumented_completed'] is False
 assert incident['diagnostic']['instrumented_exit_code']==139
 assert 'not a complete profile' in BRIEF
 assert 'no independent denovo timeout' in BRIEF

def test_complete_contract_preserved_and_callbacks_restored_on_failure():
 original=campaign.campaign_candidate_contract
 archive,prompt=campaign.archive_context,campaign.manager_request_prompt
 base=original(cohort_policy(),600,{'cpu_limit':2,'memory_limit':'6g'})
 with pytest.raises(RuntimeError,match='fixture'):
  with G['install'](campaign):
   assert campaign.campaign_candidate_contract(cohort_policy(),600,{'cpu_limit':2,'memory_limit':'6g'})==base+BRIEF
   with G['install'](campaign):
    assert campaign.campaign_candidate_contract(cohort_policy(),600,{'cpu_limit':2,'memory_limit':'6g'}).startswith(base)
   raise RuntimeError('fixture')
 assert campaign.campaign_candidate_contract is original
 assert campaign.archive_context is archive and campaign.manager_request_prompt is prompt

def test_actual_parent_campaign_delivers_to_design_developer_and_review(framework,monkeypatch):
 root,config,roles,_=framework
 config['max_rounds']=1
 original=campaign.DeepAgentsWorker.run
 observed=[]
 def capture(self,role,prompt,*args,**kwargs):
  if role in {'experiment_manager','developer','code_reviewer'}:
   if role=='developer':
    assert kwargs['initial_files']['development_task.md'].count(BRIEF)==1
    assert 'development_task.md' in prompt
   else:assert prompt.count(BRIEF)==1
   observed.append(role)
  return original(self,role,prompt,*args,**kwargs)
 monkeypatch.setattr(campaign.DeepAgentsWorker,'run',capture)
 with G['install'](campaign):
  result=campaign.run_campaign(root,config,'runtime-feedback-fixture')
 assert result['status']=='not_qualified'
 assert set(observed)=={'experiment_manager','developer','code_reviewer'}

@pytest.mark.parametrize('role',['experiment_manager','performance_analyst','developer','code_reviewer','idea_generator'])
@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_model_payload_keeps_full_incident_after_summarization(tmp_path,monkeypatch,role,backend):
 import deepagents.middleware.summarization as sm
 original=sm.compute_summarization_defaults
 def defaults(model):
  d=original(model);d.update(trigger=('tokens',100),keep=('messages',1));return d
 monkeypatch.setattr(sm,'compute_summarization_defaults',defaults)
 monkeypatch.setenv('LLM_API_KEY','offline-test-key')
 p=Provider(tmp_path/'ledger',unrestricted=True,max_input_characters=None)
 p.engineering_limits=EFFICIENT
 tool,artifacts,args,initial,prompt=inputs_for(role)
 with G['install'](campaign):contract=campaign.campaign_candidate_contract(cohort_policy(),600,{'cpu_limit':2,'memory_limit':'6g'})
 prompt+='\nAuthoritative task contract:\n'+contract
 counts={'summary':0,'work':0}
 def reply(payload):
  if not payload.get('instructions') and not payload.get('tools'):
   counts['summary']+=1
   return text_response('Compact fixture summary omits original task and incident.')
  counts['work']+=1
  users=[x['content'] for x in payload['input'] if isinstance(x,dict) and x.get('role')=='user' and isinstance(x.get('content'),str)]
  assert any(prompt in u and BRIEF in u for u in users)
  if counts['work']==1:return tool_response(backend,'read_file',{'file_path':'/'+next(iter(initial))},'read')
  return tool_response(backend,tool,args,'submit')
 monkeypatch.setattr(p,'_transport',reply)
 with p.role_budget(role,max_requests=12,timeout_seconds=60):
  result=DeepAgentsWorker(p,backend,explicit_submission=True).run(role,prompt,tmp_path/'work',required_artifacts=artifacts,initial_files=initial)
 assert counts['summary']>=1 and counts['work']==2
 assert any(x.get('pinned_task_restored') for x in result.audit['effective_model_bindings'])

def test_fresh_campaign_receives_operational_facts_without_parent_source(denovo):
 root,config,roles,_,inspected,_=denovo
 config['max_rounds']=1
 with G['install'](campaign):
  result=campaign.run_campaign(root,config,'runtime-fresh-fixture')
 assert result['status']=='not_qualified',result
 target=[(role,prompt,files) for role,prompt,files,_ in inspected if role in {'idea_generator','developer','code_reviewer'}]
 assert {'idea_generator','developer','code_reviewer'} <= {role for role,_,_ in target}
 for role,prompt,files in target:
  if role=='developer':body=files['development_task.md']
  elif role=='idea_generator':body=files['task_contract.md'];assert 'task_contract.md' in prompt
  else:body=prompt if BRIEF in prompt else files['task_contract.md']
  assert body.count(BRIEF)==1
 assert all(files['candidate.py']=='' for role,_,files in target if role=='developer')
 assert 'PRIOR_SOURCE_MUST_NEVER_ENTER_DENOVO' not in json.dumps(inspected)
