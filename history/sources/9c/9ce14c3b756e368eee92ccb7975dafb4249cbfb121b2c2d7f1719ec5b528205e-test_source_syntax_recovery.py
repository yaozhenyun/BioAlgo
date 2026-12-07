import json
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from bioalgo import partition_specialist as ps, workers

REAL_SECOND = Path('/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261205T182315Z-46d260df-parent/stages/round-001-partition-module-2-source/attempt-000/model-response.txt')

def provider():
    return SimpleNamespace(model='fixture',role_budget=lambda *args,**kwargs:nullcontext())

def test_same_lane_gets_exact_unscored_syntax_draft_on_next_call(tmp_path,monkeypatch):
    # Replay the real archived request with the seed it actually received.
    # The selected production seed can change after subsequent development.
    archived = Path('/opt/bioalgo/runtime/releases/cna-wgd-region-revision-20261206-r2/workflow/partition_specialist.py')
    monkeypatch.setattr(ps, '__file__', str(archived))
    assert sha256(REAL_SECOND.read_bytes()).hexdigest()=='ba1d622e3a4e318568d79ed73414676444d3179962985b1311b06100e853fb95'
    observed=[]
    def reply(p,messages,**kwargs):
        observed.append(json.loads(messages[0]['content']))
        s = REAL_SECOND.read_text() if len(observed)==1 else '{}'
        return SimpleNamespace(text=s,model='archived-fixture',response_id='test',tool_calls=[])
    monkeypatch.setattr(workers,'_worker_request',reply)
    def stage(name,args,work):
        directory=tmp_path/name
        directory.mkdir()
        return work(directory)
    budgets=lambda n: {'max_requests':1} if n.endswith(('-1','-2')) else None
    result=ps.study('parent','round-001',provider(),stage,budgets,{}, {},'test',{},5,None)
    assert len(observed)==2 and result['chosen'] is None and not result['trials']
    prior=observed[0]['previous_parent_membership']['implementation'].encode()
    edited=ps.response_policy(REAL_SECOND.read_text(),base_source=prior)[1]
    assert observed[1]['previous_source']==edited
    assert observed[1]['syntax_error']['line']==460
    assert observed[1]['editable_base_sha256']==sha256(edited.encode()).hexdigest()
    assert 'previous_scores' not in observed[1]
    assert not list(tmp_path.rglob('partition_head.py'))

@pytest.mark.parametrize('attempts,expected',[(3,3),(4,4)])
def test_final_syntax_repair_obeys_available_budget(tmp_path,monkeypatch,attempts,expected):
    observed=[]
    raw='def partition(obs):\n    return (obs\n'
    def reply(p,messages,**kwargs):
        observed.append(json.loads(messages[0]['content']))
        s=json.dumps({'method':'fixture','source':raw}) if len(observed)==3 else '{}'
        return SimpleNamespace(text=s,model='fixture',response_id='test',tool_calls=[])
    monkeypatch.setattr(workers,'_worker_request',reply)
    def stage(name,args,work):
        directory=tmp_path/name
        directory.mkdir()
        return work(directory)
    def budget(name):
        return {} if attempts==4 or not name.endswith('-10') else None
    result=ps.study('denovo','round-001',provider(),stage,budget,{}, {},'test',{},5,None)
    assert len(observed)==expected and result['chosen'] is None
    if expected==4:
        assert observed[3]['previous_source']==raw and 'previous_parent_membership' not in observed[3]
        assert observed[3]['editable_base_sha256']==sha256(raw.encode()).hexdigest()

def test_syntax_error_never_becomes_measurable_until_repaired(tmp_path,monkeypatch):
    invalid='import numpy as np\ndef partition(obs):\n    return (np.arange(2), np.zeros(2, dtype=bool)\n'
    raw=json.dumps({'method':'fixture','source':invalid})
    monkeypatch.setattr(workers,'_worker_request',lambda *a,**k: SimpleNamespace(text=raw,model='fixture',response_id='test',tool_calls=[]))
    rejected=ps.author(provider(),tmp_path,'{}')
    assert rejected['status']=='invalid_source' and 'source_path' not in rejected
    data=Path(rejected['syntax_draft']['path']).read_bytes()
    edit=json.dumps({'method':'repair','base_sha256':sha256(data).hexdigest(),'edits':[{'old':'dtype=bool)\n','new':'dtype=bool))\n'}]})
    repaired=tmp_path/'repair'
    repaired.mkdir()
    monkeypatch.setattr(workers,'_worker_request',lambda *a,**k: SimpleNamespace(text=edit,model='fixture',response_id='test',tool_calls=[]))
    head=ps.author(provider(),repaired,json.dumps({'previous_source':invalid,'editable_base_sha256':sha256(data).hexdigest()}))
    assert head['status']=='authored'
    assert ps.load_source(head)==ps.replay_policy(head,edit)[1].encode()
