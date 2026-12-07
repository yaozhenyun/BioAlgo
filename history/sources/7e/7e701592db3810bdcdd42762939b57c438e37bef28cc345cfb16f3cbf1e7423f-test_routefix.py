import json
from pathlib import Path
import pytest
from bioalgo import research_handoff as h
from bioalgo.workers import _worker_request
from bioalgo.provider import ProviderError

def test_complete_large_handoff_delivered_and_tampering_rejected():
    handoff=h.make_handoff("r"*14000,"l"*20000)
    prompt="p"*39000
    with pytest.raises(ProviderError,match="context_budget"):
        h.direct_handoff(prompt,handoff)
    task,evidence=h.direct_handoff(prompt,handoff,task_limit=h.HANDOFF_TASK_LIMIT)
    assert 40000<len(task)<=64000 and len(evidence)<=24000
    ctx=h.ResearchHandoffContext(handoff,"experiment_manager",task,evidence)
    ctx.before_request([{"role":"user","content":task+evidence}])
    with pytest.raises(ProviderError,match="context_integrity"):
        ctx.before_request([{"role":"user","content":task+evidence[:-1]}])
    assert handoff["research"]=="r"*14000 and handoff["lessons"]=="l"*20000

@pytest.mark.parametrize("fail",[False,True])
def test_submission_time_output_scoped_and_restored(fail):
    class P:
        max_output_tokens=10000
        generation_timeout=600
        idea_submission_max_output_tokens=65536
        idea_submission_timeout_seconds=1200
        def request(self,inputs,**kw):
            assert self.max_output_tokens==65536 and self.generation_timeout==1200
            if fail: raise RuntimeError("test")
            return 1
    p=P()
    if fail:
        with pytest.raises(RuntimeError):_worker_request(p,[],idea_submission=True)
    else:assert _worker_request(p,[],idea_submission=True)==1
    assert p.max_output_tokens==10000 and p.generation_timeout==600

def test_scientific_configuration_unchanged():
    import yaml
    r=Path(__file__).parents[1]
    new=yaml.safe_load((r/"dual.yaml").read_text())
    old=yaml.safe_load((r.parent/"cna-wgd-frozen-20261108-r2/dual.yaml").read_text())
    assert new.pop("idea_submission_timeout_seconds")==1200
    assert new["idea_submission_max_output_tokens"]==65536
    new["idea_submission_max_output_tokens"]=old["idea_submission_max_output_tokens"]
    assert new["role_budgets"]["idea_generator"]["timeout_seconds"]==3000
    new["role_budgets"]["idea_generator"]["timeout_seconds"]=old["role_budgets"]["idea_generator"]["timeout_seconds"]
    assert new.pop("manager_submission_max_output_tokens")==65536
    assert new.pop("manager_submission_timeout_seconds")==1200
    assert new["role_budgets"]["experiment_manager"]=={"max_requests":16,"timeout_seconds":1800}
    new["role_budgets"]["experiment_manager"]["timeout_seconds"]=old["role_budgets"]["experiment_manager"]["timeout_seconds"]
    assert new==old


@pytest.mark.parametrize("backend",["native","json_action"])
def test_worker_extended_handoff_requires_explicit_budget(tmp_path,monkeypatch,backend):
    from bioalgo.workers import DeepAgentsWorker
    from test_analysis_submission import provider_for
    handoff=h.make_handoff("research","l"*15000)
    task,evidence=h.direct_handoff("p"*39000,handoff,task_limit=64000)
    provider=provider_for(tmp_path,monkeypatch)
    class Boundary(Exception):pass
    def transport(payload):
        assert handoff["lessons"] in json.dumps(payload)
        raise Boundary()
    monkeypatch.setattr(provider,"_transport",transport)
    worker=DeepAgentsWorker(provider,backend,explicit_submission=True)
    args=dict(evidence=evidence,initial_files={"archive.json":"[]"},required_artifacts=["experiment.json"],research_handoff=handoff)
    with pytest.raises(ProviderError,match="40000"):
        worker.run("experiment_manager",task,tmp_path/"old",**args)
    with pytest.raises(ProviderError,match="application") as caught:
        worker.run("experiment_manager",task,tmp_path/"new",research_task_limit=64000,**args)
    assert "Boundary" in caught.value.diagnostic["exception_classes"]
    with pytest.raises(ProviderError,match="64000"):
        worker.run("experiment_manager",task+"x"*64000,tmp_path/"over",research_task_limit=64000,**args)
