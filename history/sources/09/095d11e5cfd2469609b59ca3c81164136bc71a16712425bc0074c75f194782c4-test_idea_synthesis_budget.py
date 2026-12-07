import sys,json
from pathlib import Path
sys.path.insert(0,"/opt/bioalgo/cna_wgd_agent/tests")
import pytest
from bioalgo.workers import DeepAgentsWorker,_worker_request
from bioalgo import wgd_task
from bioalgo.design_submission import ARTIFACTS
from test_analysis_submission import provider_for,tool_response,bound_tools
from test_denovo_campaign import design

@pytest.mark.parametrize("allowance,timeout",[(20000,None),(65536,1200)])
@pytest.mark.parametrize("backend",["native","json_action"])
def test_six_reads_then_complete_design_with_original_role_budget(tmp_path,monkeypatch,backend,allowance,timeout):
 provider=provider_for(tmp_path,monkeypatch);provider.max_output_tokens=10000;provider.idea_submission_max_output_tokens=allowance
 original_timeout=provider.generation_timeout
 if timeout is not None:provider.idea_submission_timeout_seconds=timeout
 calls=[]
 def transport(payload):
  calls.append(payload["max_output_tokens"])
  names=bound_tools(payload,backend)
  if len(calls)<=6:
   assert "read_file" in names and payload["max_output_tokens"]==10000
   return tool_response(backend,"read_file",{"file_path":"/task_contract.md"},str(len(calls)))
  assert len(calls)==7 and names=={"submit_ideas"} and payload["max_output_tokens"]==allowance
  assert provider.generation_timeout==(timeout or original_timeout)
  return tool_response(backend,"submit_ideas",{"content":json.dumps(design())},"design")
 monkeypatch.setattr(provider,"_transport",transport)
 initial={"task_contract.md":wgd_task.CONTRACT,"sources/index.json":json.dumps({"sources":[{"source_id":x} for x in ["PMID:1","PMID:2","PMID:3"]]})}
 with provider.role_budget("idea_generator",max_requests=16,timeout_seconds=600):
  before=provider.role_budget_snapshot()
  result=DeepAgentsWorker(provider,backend,explicit_submission=True).run("idea_generator",wgd_task.worker_prompt("idea_generator","Create a concise test design."),tmp_path/"worker",initial_files=initial,required_artifacts=[ARTIFACTS["idea_generator"][1]])
  after=provider.role_budget_snapshot()
  assert after['id']==before['id'] and after['max_requests']==16 and after['requests']==7 and after['remaining_seconds']<=before['remaining_seconds']
 assert Path(result.workspace,ARTIFACTS["idea_generator"][1]).is_file()
 assert provider.max_output_tokens==10000 and calls==[10000]*6+[allowance]
 assert provider.generation_timeout==original_timeout


def test_submission_allowance_restored_after_failure():
 class P:
  max_output_tokens=10000
  idea_submission_max_output_tokens=20000
  calls=0
  def request(self,inputs,**kwargs):
   self.calls+=1;assert self.max_output_tokens==20000;raise RuntimeError('fixture failure')
 p=P()
 with pytest.raises(RuntimeError):_worker_request(p,[],idea_submission=True)
 assert p.max_output_tokens==10000 and p.calls==1


def test_no_implicit_output_budget_increase():
 class P:
  max_output_tokens=7000
  def request(self,inputs,**kwargs):return self.max_output_tokens
 assert _worker_request(P(),[],idea_submission=True)==7000
