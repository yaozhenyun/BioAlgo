import sys,json
from pathlib import Path
sys.path.insert(0,"/opt/bioalgo/cna_wgd_agent/tests")
import pytest
from bioalgo.workers import DeepAgentsWorker,_worker_request
from test_analysis_submission import provider_for,tool_response,bound_tools
from test_experiment_manager import proposal

@pytest.mark.parametrize('backend',['native','json_action'])
def test_manager_final_reserve_scoped_and_original_role_accounting(tmp_path,monkeypatch,backend):
 provider=provider_for(tmp_path,monkeypatch);provider.max_output_tokens=10000
 provider.manager_submission_max_output_tokens=65536;provider.manager_submission_timeout_seconds=1200
 timeout=provider.generation_timeout;calls=[]
 def transport(payload):
  calls.append(payload['max_output_tokens']);names=bound_tools(payload,backend)
  if len(calls)<=13:
   assert 'read_file' in names and payload['max_output_tokens']==10000 and provider.generation_timeout==timeout
   return tool_response(backend,'read_file',{'file_path':'/archive.json'},str(len(calls)))
  assert len(calls)==14 and names=={'submit_experiment'}
  assert payload['max_output_tokens']==65536 and provider.generation_timeout==1200
  return tool_response(backend,'submit_experiment',proposal(),'final')
 monkeypatch.setattr(provider,'_transport',transport)
 with provider.role_budget('experiment_manager',max_requests=16,timeout_seconds=1800):
  before=provider.role_budget_snapshot()
  result=DeepAgentsWorker(provider,backend,explicit_submission=True).run('experiment_manager','Choose one experiment.',tmp_path/'worker',required_artifacts=['experiment.json'],initial_files={'archive.json':json.dumps([{'id':'base','correctness':'passed'}])})
  after=provider.role_budget_snapshot()
  assert before['id']==after['id'] and after['requests']==14 and after['max_requests']==16 and after['remaining_seconds']<=before['remaining_seconds']
 assert json.loads(Path(result.workspace,'experiment.json').read_text())==proposal()
 assert calls==[10000]*13+[65536] and provider.max_output_tokens==10000 and provider.generation_timeout==timeout

@pytest.mark.parametrize('fails',[False,True])
def test_manager_budget_restored_without_role_or_default_side_effects(fails):
 class P:
  max_output_tokens=10000;generation_timeout=600
  manager_submission_max_output_tokens=65536;manager_submission_timeout_seconds=1200
  def request(self,inputs,**kwargs):
   if kwargs.get('role')=='experiment_manager':
    assert self.max_output_tokens==65536 and self.generation_timeout==1200
    if fails:raise RuntimeError('fixture')
   return self.max_output_tokens
 p=P()
 assert _worker_request(p,[],role='ordinary')==10000
 if fails:
  with pytest.raises(RuntimeError):_worker_request(p,[],manager_submission=True,role='experiment_manager')
 else:assert _worker_request(p,[],manager_submission=True,role='experiment_manager')==65536
 assert p.max_output_tokens==10000 and p.generation_timeout==600
