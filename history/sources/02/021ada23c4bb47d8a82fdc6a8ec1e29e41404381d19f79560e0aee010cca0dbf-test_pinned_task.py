from pathlib import Path
import json,sys
import pytest,yaml
from bioalgo.provider import Provider
from bioalgo.workers import responses_chat_model,DeepAgentsWorker
from bioalgo.research_handoff import make_handoff,direct_handoff
from langchain_core.messages import HumanMessage,SystemMessage,ToolMessage
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R.parent/'cna-wgd-stepanalyst-20261114-r1/tests'))
from test_efficient_rounds import inputs_for,EFFICIENT
from test_analysis_submission import tool_response,text_response
POLICY=yaml.safe_load((R/'dual.yaml').read_text())['provider']['role_reasoning_efforts']

@pytest.mark.parametrize('role',['experiment_manager','performance_analyst','developer','code_reviewer','idea_generator'])
@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_summary_preserves_task_and_handoff_then_submits(tmp_path,monkeypatch,role,backend):
 import deepagents.middleware.summarization as sm
 original=sm.compute_summarization_defaults
 def defaults(model):
  d=original(model);d.update(trigger=('tokens',100),keep=('messages',1));return d
 monkeypatch.setattr(sm,'compute_summarization_defaults',defaults)
 monkeypatch.setenv('LLM_API_KEY','offline')
 p=Provider(tmp_path/'ledger',unrestricted=True,max_input_characters=None,reasoning_effort='low',role_reasoning_efforts=POLICY)
 p.engineering_limits=EFFICIENT
 tool,artifacts,args,initial,prompt=inputs_for(role)
 prompt+=' IMMUTABLE_ORIGINAL_TASK_6379 '+('Necessary original requirements. '*180)
 expected=[prompt];kwargs={}
 if role in {'experiment_manager','performance_analyst'}:
  handoff=make_handoff('Complete original research NOT a proved outcome. '*40,'Complete historical diagnosis with limitations. '*60)
  prompt,evidence=direct_handoff(prompt,handoff,task_limit=64000)
  kwargs={'research_handoff':handoff,'evidence':evidence,'research_task_limit':64000}
  expected=[prompt,evidence]
 counts={'summary':0,'work':0}
 def reply(payload):
  assert payload['reasoning']['effort']=='low'
  if not payload.get('instructions') and not payload.get('tools'):
   counts['summary']+=1
   return text_response('Compact history only. The exact original task has deliberately been omitted from this fixture summary.')
  counts['work']+=1
  users=[x['content'] for x in payload['input'] if isinstance(x,dict) and x.get('role')=='user' and isinstance(x.get('content'),str) and not x['content'].startswith('Tool result for ')]
  assert any(all(part in u for part in expected) for u in users)
  if counts['work']==1:return tool_response(backend,'read_file',{'file_path':'/'+next(iter(initial))},'read')
  return tool_response(backend,tool,args,'submit')
 monkeypatch.setattr(p,'_transport',reply)
 with p.role_budget(role,max_requests=12,timeout_seconds=60):
  result=DeepAgentsWorker(p,backend,explicit_submission=True).run(role,prompt,tmp_path/'work',required_artifacts=artifacts,initial_files=initial,**kwargs)
  assert p.role_budget_snapshot()['requests']==counts['work']+counts['summary']
 assert counts['summary']>=1 and counts['work']==2
 assert any(x.get('pinned_task_restored') for x in result.audit['effective_model_bindings'])
 assert all((Path(result.workspace)/name).exists() for name in artifacts)
 if kwargs:
  assert len(result.audit['research_handoff']['deliveries'])==2
  assert all(x['status']=='delivered_complete' for x in result.audit['research_handoff']['deliveries'])

@pytest.mark.parametrize('location',['human','system','tool'])
def test_only_complete_original_user_content_counts_as_pinned(tmp_path,monkeypatch,location):
 monkeypatch.setenv('LLM_API_KEY','offline')
 task='Original exact task: preserve complete evidence.'
 p=Provider(tmp_path/'ledger');calls=[];audit=[]
 def reply(payload):calls.append(payload);return text_response(json.dumps({'final':'done'}))
 monkeypatch.setattr(p,'_transport',reply)
 model=responses_chat_model(p,'json_action','developer',audit,pinned_task=task)
 message={'human':HumanMessage(content=task),'system':SystemMessage(content=task),'tool':ToolMessage(content=task,tool_call_id='past',name='read_file')}[location]
 model.invoke([message])
 users=[x['content'] for x in calls[0]['input'] if isinstance(x,dict) and x.get('role')=='user']
 assert users.count(task)==1
 assert bool(audit[-1].get('pinned_task_restored'))==(location!='human')

def test_low_policy_covers_all_roles():
 assert len(POLICY)==9 and set(POLICY.values())=={'low'}
