from pathlib import Path
import json,sys
import pytest,yaml
from bioalgo.provider import Provider,ProviderError
from bioalgo.workers import responses_chat_model,DeepAgentsWorker
from langchain_core.messages import HumanMessage
from deepagents.middleware.summarization import create_summarization_middleware
from deepagents.backends import StateBackend
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R.parent/'cna-wgd-stepanalyst-20261114-r1/tests'))
from test_efficient_rounds import inputs_for,EFFICIENT
from test_analysis_submission import tool_response,text_response
POLICY=yaml.safe_load((R/'dual.yaml').read_text())['provider']['role_reasoning_efforts']

@pytest.mark.parametrize('role',['developer','experiment_manager','code_reviewer','performance_analyst'])
def test_real_summarizer_accepts_plain_text_once(tmp_path,monkeypatch,role):
 monkeypatch.setenv('LLM_API_KEY','offline')
 p=Provider(tmp_path/'ledger',role_reasoning_efforts=POLICY);calls=[];audit=[]
 def reply(payload):
  calls.append(payload);assert payload['reasoning']['effort']=='high';assert not payload.get('tools')
  return text_response('Exact summary: candidate has not passed acceptance.')
 monkeypatch.setattr(p,'_transport',reply)
 model=responses_chat_model(p,'json_action',role,audit,summary_mode=True)
 with p.role_budget(role,max_requests=5,timeout_seconds=60):
  result=create_summarization_middleware(model,StateBackend())._create_summary([HumanMessage(content='Summarize original evidence')])
 assert result=='Exact summary: candidate has not passed acceptance.' and len(calls)==1
 assert audit[-1]['operation']=='context_summary'

def test_missing_developer_tool_fails_before_model_call(monkeypatch):
 p=Provider();calls=[];monkeypatch.setattr(p,'request',lambda *a,**k:calls.append(a))
 model=responses_chat_model(p,'json_action','developer',[],explicit_submission=True)
 with pytest.raises(ProviderError,match='requires submit_candidate'):model.invoke('No binding')
 assert not calls

@pytest.mark.parametrize('backend',['native','json_action'])
def test_graph_compacts_then_submits_candidate(tmp_path,monkeypatch,backend):
 import deepagents.middleware.summarization as sm
 original=sm.compute_summarization_defaults
 def defaults(model):
  d=original(model);d.update(trigger=('tokens',100),keep=('messages',1));return d
 monkeypatch.setattr(sm,'compute_summarization_defaults',defaults)
 monkeypatch.setenv('LLM_API_KEY','offline')
 p=Provider(tmp_path/'ledger',unrestricted=True,max_input_characters=None,role_reasoning_efforts=POLICY)
 p.engineering_limits=EFFICIENT
 tool,artifacts,args,initial,prompt=inputs_for('developer');counts={'summary':0,'work':0}
 def reply(payload):
  flat=json.dumps(payload['input'])
  if not payload.get('instructions') and not payload.get('tools'):
   counts['summary']+=1;return text_response('Read completed. Submit the approved change using submit_candidate. Original exact files remain in the workspace.')
  counts['work']+=1
  if counts['work']==1:return tool_response(backend,'read_file',{'file_path':'/candidate.py'},'read')
  return tool_response(backend,tool,args,'submit')
 monkeypatch.setattr(p,'_transport',reply)
 with p.role_budget('developer',max_requests=12,timeout_seconds=60):
  result=DeepAgentsWorker(p,backend,explicit_submission=True).run('developer',prompt+' Detail.'*150,tmp_path/'work',required_artifacts=artifacts,initial_files=initial)
 assert counts['summary']>=1 and counts['work']==2
 assert (Path(result.workspace)/'candidate.py').read_text()=='value = 1\n'
 assert (Path(result.workspace)/'design.md').exists()
