import json,sys
from pathlib import Path
import pytest
sys.path.insert(0,"/opt/bioalgo/cna_wgd_agent/tests")
from test_analysis_submission import provider_for,tool_response
from bioalgo.workers import DeepAgentsWorker
from bioalgo.provider import ProviderError
from bioalgo.design_review import validate_design_review_result
from dataclasses import asdict

@pytest.mark.parametrize("backend",["native","json_action"])
def test_actual_52269_character_design_review_reaches_provider_with_complete_input(tmp_path,monkeypatch,backend):
 r=Path(__file__).parents[1];f=json.loads((r/"evidence/failed-fresh-review-inputs.json").read_text())
 assert len(f["prompt"])==52269
 provider=provider_for(tmp_path,monkeypatch);calls=[]
 def transport(payload):
  calls.append(payload)
  assert any(f["prompt"] in m.get("content","") for m in payload["input"] if isinstance(m.get("content"),str))
  return tool_response(backend,"submit_review",{"document":{"blockers":[],"recommendations":[]}},"fixture-review")
 monkeypatch.setattr(provider,"_transport",transport)
 worker=DeepAgentsWorker(provider,backend,explicit_submission=True)
 args=dict(initial_files=f["files"],required_artifacts=["review.json"],review_scope="fresh_design",review_input_contract=f["input_contract"])
 with pytest.raises(ProviderError,match="40000"):
  worker.run("code_reviewer",f["prompt"],tmp_path/"old",**args)
 assert not calls
 result=worker.run("code_reviewer",f["prompt"],tmp_path/"new",review_task_limit=64000,**args)
 validate_design_review_result(asdict(result),f["input_contract"],f["files"])
 assert len(calls)==1
 with pytest.raises(ProviderError,match="64000"):
  worker.run("code_reviewer",f["prompt"]+"x"*64000,tmp_path/"over",review_task_limit=64000,**args)
 assert len(calls)==1
 with pytest.raises(ValueError,match="bound fresh-design"):
  worker.run("code_reviewer","small",tmp_path/"unbound",review_task_limit=64000,initial_files={},required_artifacts=["review.json"])
 assert len(calls)==1
