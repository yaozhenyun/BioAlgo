from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest
from bioalgo import partition_specialist as ps
from bioalgo import workers

def test_traceback_points_into_the_actual_source():
    source=b'def partition(obs):\n    return obs[3]\n'
    lines=['Traceback (most recent call last):','  File "/work/partition_driver.py", line 22, in main',
           '  File "/work/partition_head.py", line 2, in partition','    attacker-chosen log text',
           'IndexError: bad axis']
    assert ps.candidate_error_frame(lines,source)==dict(line=2,function='partition',exception='IndexError',statement='return obs[3]')
    assert ps.candidate_error_frame(lines[:-1]+['network terminated'],source) is None
    assert ps.candidate_error_frame([s.replace('line 2,','line 22,') for s in lines],source) is None

@pytest.mark.parametrize('repair_budget,expected',[(True,4),(False,3)])
def test_last_fully_crashed_study_can_get_one_budgeted_model_repair(tmp_path,monkeypatch,repair_budget,expected):
    calls=[]
    def generate(provider,inputs,**kw):
        req=json.loads(inputs[0]['content'])
        n=len(calls)+1
        code=f'METHOD = {n}\ndef partition(obs):\n    return obs["labels"],obs["reference_mask"]\n'
        if n==4:
            assert req['previous_source']==calls[2]
            assert req['runtime_fault']['cases']==6
            assert 'previous_parent_membership' not in req
        calls.append(code)
        return SimpleNamespace(text=json.dumps({'method':f'model proposal {n}','source':code}),tool_calls=[],model='test-model',response_id=f'answer-{n}')
    monkeypatch.setattr(workers,'_worker_request',generate)
    def evaluate(head,*args,**kwargs):
        n=int(head['method'][-1]);fail=n==3
        keys=('supplied','inferred','no_cna_supplied','no_cna_inferred','transcriptional_supplied','transcriptional_inferred')
        qty=0 if fail else (2 if n==4 else 1)
        rows={k:dict(planned=1,scored=int(not fail),groups=3 if k in keys[:2] else 0,truth=3 if k in keys[:2] else 0,called=int(k in keys[:2] and not fail),matched=qty if k in keys[:2] else 0) for k in keys}
        return {'results':rows,'errors':{'IndexError: bad axis':6} if fail else {},'candidate_runtime_faults':[dict(line=2,function='partition',statement='...',exception='IndexError',cases=6)] if fail else []}
    monkeypatch.setattr(ps,'measure',evaluate)
    def stage(name,params,operation):
        folder=tmp_path/name;folder.mkdir();return operation(folder)
    def budget(name):
        return None if name.endswith('-10') and not repair_budget else {'max_requests':1,'timeout_seconds':20}
    provider=SimpleNamespace(model='test-model',role_budget=lambda *a,**k:nullcontext())
    result=ps.study('denovo','round-001',provider,stage,budget,{},{},'image',{},30,None)
    assert len(calls)==expected
    assert (tmp_path/'round-001-partition-module-10-source').exists()==repair_budget
    assert result['chosen']['head']['method']==('model proposal 4' if repair_budget else 'model proposal 1')

def test_a_scored_sibling_or_an_incomplete_trace_never_triggers_the_extra_request():
    bad={'score':{'results':{'supplied':{'planned':4,'scored':0}},'candidate_runtime_faults':[{'cases':4}]}}
    good={'score':{'results':{'supplied':{'planned':4,'scored':2}}}}
    assert ps.final_repair_source([bad,good]) is None
    bad['score']['candidate_runtime_faults'][0]['cases']=3
    assert ps.final_repair_source([bad]) is None
