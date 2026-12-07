from pathlib import Path
import json,sys,runpy
import pytest,yaml
from bioalgo.provider import Provider
from bioalgo.autonomous import provider_for as campaign_provider
from bioalgo.engineering_limits import worker_scope
from bioalgo.workers import DeepAgentsWorker
ROOT=Path('/opt/bioalgo');R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'cna_wgd_agent/tests'))
from test_analysis_submission import tool_response
sys.path.insert(0,str(R.parent/'cna-wgd-stepanalyst-20261114-r1/tests'))
from test_efficient_rounds import inputs_for,EFFICIENT
POLICY=yaml.safe_load((R/'dual.yaml').read_text())['provider']['role_reasoning_efforts']

@pytest.mark.parametrize('bad',[[],True,{'unknown':'max'},{'developer':'typo'},{'developer':True}])
def test_reject_bad_role_policy(bad):
 with pytest.raises(ValueError,match='role reasoning'):Provider(role_reasoning_efforts=bad)

@pytest.mark.parametrize('role',list(POLICY))
def test_actual_request_and_ledger_use_role_policy(tmp_path,monkeypatch,role):
 monkeypatch.setenv('LLM_API_KEY','offline');p=Provider(tmp_path/'ledger',role_reasoning_efforts=POLICY,reasoning_effort='low')
 p.role_models={'primary':'gpt-6-astra','secondary':'gpt-6-astra'}
 def transport(payload):
  assert payload['model']=='gpt-6-astra' and payload['reasoning']=={'effort':POLICY[role]}
  return {'status':'completed','model':'gpt-6-astra','output':[{'type':'message','role':'assistant','content':[{'type':'output_text','text':'OK'}]}],'usage':{}}
 monkeypatch.setattr(p,'_transport',transport)
 p.request('offline fixture',role=role)
 starts=[json.loads(s) for s in (tmp_path/'ledger').read_text().splitlines() if json.loads(s)['event']=='request_start']
 assert starts[0]['reasoning_effort']==POLICY[role] and p.reasoning_effort=='low'

def test_legacy_default_and_policy_input_copy(tmp_path,monkeypatch):
 monkeypatch.setenv('LLM_API_KEY','offline')
 supplied={'developer':'max'};p=Provider(role_reasoning_efforts=supplied,reasoning_effort='medium')
 supplied['developer']='low';assert p.role_reasoning_efforts=={'developer':'max'}
 assert Provider(reasoning_effort='high').role_reasoning_efforts=={}

def test_server_model_defaults_and_science_config_preserved(tmp_path,monkeypatch):
 mod=runpy.run_path(str(R/'studio/model_config.py'))
 state=tmp_path/'state';(state/'credential-profiles').mkdir(parents=True)
 d={'base_url':'http://127.0.0.1:18765/v1','api_key':'offline'}
 for p in [state/'credentials.json',state/'credential-profiles/openai-relay.json']:
  p.write_text(json.dumps(d));p.chmod(0o600)
 monkeypatch.setitem(mod['credentials'].__globals__,'STATE',state)
 a=mod['credentials']();assert a['model']==a['secondary_model']=='gpt-6-astra'
 before=yaml.safe_load((R.parent/'cna-wgd-stepanalyst-20261114-r1/dual.yaml').read_text());after=yaml.safe_load((R/'dual.yaml').read_text())
 assert before['provider'].pop('prompt_cache') is True
 assert after['provider'].pop('prompt_cache') is False
 assert after['provider'].pop('role_reasoning_efforts')==POLICY
 assert before==after

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('role',['idea_generator','experiment_manager','code_reviewer','developer','performance_analyst'])
def test_efficient_worker_does_not_override_explicit_max(tmp_path,monkeypatch,backend,role):
 monkeypatch.setenv('LLM_API_KEY','offline')
 provider=Provider(tmp_path/'ledger.jsonl',unrestricted=True,max_input_characters=None,role_reasoning_efforts=POLICY,reasoning_effort='max')
 provider.role_models={'primary':'gpt-6-astra','secondary':'gpt-6-astra'}
 provider.engineering_limits=EFFICIENT
 tool,artifacts,args,initial,prompt=inputs_for(role);calls=[]
 def transport(payload):
  calls.append(payload)
  assert payload['model']=='gpt-6-astra' and payload['reasoning']['effort']=='max'
  return tool_response(backend,tool,args,'submit')
 monkeypatch.setattr(provider,'_transport',transport)
 result=DeepAgentsWorker(provider,backend,explicit_submission=True).run(role,prompt,tmp_path/'worker',required_artifacts=artifacts,initial_files=initial)
 assert len(calls)==1 and all(Path(result.workspace,n).exists() for n in artifacts)

def test_campaign_factory_binds_policy(tmp_path,monkeypatch):
 from bioalgo.engineering_limits import scope
 cfg=yaml.safe_load((R/'dual.yaml').read_text())
 monkeypatch.setenv('LLM_API_KEY','offline')
 with scope(cfg['engineering_limits']):
  p=campaign_provider(tmp_path,cfg)
 assert p.role_reasoning_efforts==POLICY and not p.prompt_cache_enabled
