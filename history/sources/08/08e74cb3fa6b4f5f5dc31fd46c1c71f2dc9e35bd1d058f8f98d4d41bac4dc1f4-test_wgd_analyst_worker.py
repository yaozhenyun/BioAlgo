import json,sys
from pathlib import Path
sys.path.insert(0,"/opt/bioalgo/cna_wgd_agent/tests")
import pytest
from bioalgo import wgd_task
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for,tool_response

@pytest.mark.parametrize("backend",["native","json_action"])
def test_joint_analyst_keeps_strict_readonly_file_contract(tmp_path,monkeypatch,backend):
 provider=provider_for(tmp_path,monkeypatch)
 def transport(payload):
  text=json.dumps(payload["input"])
  assert "JOINT CNA + WGD TASK" in text and "brier_max" in text
  return tool_response(backend,"submit_analysis",{"content":"Engineering fixture only: CNA and WGD are not scientifically qualified. No patient WGD truth."},"analysis")
 monkeypatch.setattr(provider,"_transport",transport)
 initial={"feedback.json":json.dumps({"wgd":{"passed":False},"gates":{"qualified":False}})}
 with provider.role_budget("performance_analyst",max_requests=3,timeout_seconds=120):
  result=DeepAgentsWorker(provider,backend,explicit_submission=True).run("performance_analyst",wgd_task.worker_prompt("performance_analyst","Interpret supplied feedback."),tmp_path/"worker",required_artifacts=["analysis.md"],initial_files=initial)
 assert Path(result.workspace,"analysis.md").is_file()
 assert not Path(result.workspace,"wgd_policy.json").exists()
 assert provider.request_count==1
