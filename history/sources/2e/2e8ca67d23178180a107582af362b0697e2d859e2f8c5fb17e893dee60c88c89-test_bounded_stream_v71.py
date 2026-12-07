from pathlib import Path
from types import SimpleNamespace
import runpy

import pytest
from bioalgo import workers


@pytest.mark.parametrize("role,submission,configured,expected_tokens,expected_timeout", [
    ("experiment_manager",False,None,24576,2400),
    ("code_reviewer",False,None,32768,4200),
    ("code_reviewer",True,None,32768,4200),
    ("developer",True,None,32768,2400),
    ("developer",False,12000,12000,2400),
    ("idea_generator",True,None,None,2400),
])
@pytest.mark.parametrize("fail",[False,True])
def test_role_limits_constrain_a_single_wire_request_and_restore_state(monkeypatch,role,submission,configured,
                                                                    expected_tokens,expected_timeout,fail):
    state=SimpleNamespace(max_output_tokens=configured,generation_timeout=123,reasoning_effort="medium")
    trace=[]
    def wire(inputs,**kwargs):
        assert inputs==["evidence"] and kwargs["role"]==role
        trace.append((state.max_output_tokens,state.generation_timeout,state.reasoning_effort))
        if fail:
            raise TimeoutError("observed deadline")
        return "original result"
    state.request=wire
    monkeypatch.setattr(workers,"current",lambda:{"efficient_rounds":True})
    if fail:
        with pytest.raises(TimeoutError):
            workers._worker_request(state,["evidence"],role=role,review_submission=submission)
    else:
        assert workers._worker_request(state,["evidence"],role=role,review_submission=submission)=="original result"
    assert trace==[(expected_tokens,expected_timeout,"high")]
    assert (state.max_output_tokens,state.generation_timeout,state.reasoning_effort)==(configured,123,"medium")


def test_verified_clone_partition_evidence_keeps_evaluation_labels_out_of_candidate_inputs():
    guide=runpy.run_path(str(Path(__file__).resolve().parents[1]/"studio/planning_guidance.py"))
    fact=guide["V70_WGD_PARTITION_GUIDANCE"]
    assert all(text in fact for text in ("511 of 561","13/72","8/72","evaluator diagnostics","out of candidate input"))
