from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bioalgo import partition_specialist as specialist


def test_partition_module_is_bound_to_model_source_and_rejects_bad_abi(tmp_path):
    code='import numpy as np\ndef partition(obs):\n    ref=obs["reference_mask"]\n    return np.full(len(ref),-1), ref\n'
    result=specialist.authored_response(tmp_path,SimpleNamespace(text=json.dumps(dict(method='fixture',source=code)),response_id='test',model='fixture'))
    assert result['source_sha256']==sha256(code.encode()).hexdigest()
    assert specialist.load_source(result)==code.encode()
    (tmp_path/'partition_head.py').write_text('changed')
    with pytest.raises(ValueError,match='provenance'):specialist.load_source(result)
    path=tmp_path/'m.npz'
    np.savez(path,clone_labels=np.array([0,-1],dtype=np.int32),normal_reference_mask=np.array([False,True]))
    labels,normal=specialist.read_output(path,2)
    assert labels.tolist()==[0,-1] and normal.tolist()==[False,True]
    with pytest.raises(ValueError,match='axes'):specialist.read_output(path,3)
    np.savez(path,clone_labels=np.array([0,1]),normal_reference_mask=normal)
    with pytest.raises(ValueError,match='overlap'):specialist.read_output(path,2)


def test_truth_attribution_separates_missing_members_fragments_and_contamination():
    truth=dict(pure_mask=np.ones(16,bool),clone_labels=np.repeat([1,2,3,0],4))
    # Clone 1 has one assigned member. Clone 2 is split four ways. Clone 3
    # has all four members in group 4 with four normals and one member of clone 1.
    labels=np.array([4,-1,-1,-1,0,1,2,3,4,4,4,4,4,4,4,4])
    assert specialist.outcome_counts(truth,labels)=={
        'insufficient_assigned_members':1,'fragmented':1,'mixed_with_other_spots':1}


def test_model_owned_study_corrects_invalid_output_and_hands_off_exact_source(tmp_path,monkeypatch):
    calls=[]
    payloads=['not-json', json.dumps({'method':'toy only','source':'def partition(obs):\n    return None,None\n'})]
    def fake_request(provider, inputs, **kwargs):
        assert 'parent_prior_evidence' not in json.loads(inputs[0]['content'])
        calls.append((inputs,kwargs))
        return SimpleNamespace(text=payloads.pop(0),tool_calls=[],model='fake',response_id='test')
    from bioalgo import workers
    monkeypatch.setattr(workers,'_worker_request',fake_request)
    good={k:dict(planned=2,scored=2,matched=6,truth=6,groups=6,called=2) for k in ('supplied','inferred')}
    good.update({k:dict(planned=2,scored=2,matched=0,truth=0,groups=0,called=0)
                 for k in ('no_cna_supplied','no_cna_inferred','transcriptional_supplied','transcriptional_inferred')})
    monkeypatch.setattr(specialist,'measure',lambda head,*a,**kw:dict(results=good,source_sha256=head['source_sha256']))
    provider=SimpleNamespace(model='fake',role_budget=lambda *a,**kw:nullcontext())
    def stage(name, inputs, run):
        out=tmp_path/name;out.mkdir()
        return run(out)
    result=specialist.study('denovo','round-001',provider,stage,lambda _:dict(max_requests=1,timeout_seconds=10),{}, {}, 'fake',{},5,None)
    assert len(calls)==2 and 'source_submission_issue' in calls[1][0][0]['content']
    assert result['chosen']['head']['source_sha256']==result['trials'][0]['source_sha256']
    prompt, ff=specialist.role_context('developer','build',{},result)
    assert ff['partition_study_source.py']=='def partition(obs):\n    return None,None\n'
    assert result['chosen']['head']['source_sha256'] in prompt
    assert specialist.role_context('experiment_manager','plan',{},result)==('plan',{})
    good['transcriptional_inferred']['scored']=0
    assert specialist.score_study({'results':good}) is None


def test_journaled_module_study_uses_current_round_budget_and_has_no_private_truth_input():
    import ast
    from bioalgo import copykat_campaign
    tree=ast.parse(Path(copykat_campaign.__file__).read_text())
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='study']
    assert len(calls)==1 and any(isinstance(a,ast.Name) and a.id=='specialist_budget' for a in calls[0].args)
    assert 'truth' not in specialist.DRIVER
    assert 'partition(obs)' in specialist.DRIVER

def test_partition_transfer_ignores_label_names_but_detects_group_and_background_changes():
    assert specialist.same_memberships([-1,0,0,2],[-1,10,10,4])
    assert not specialist.same_memberships([-1,0,0,2],[-1,10,4,4])
    assert not specialist.same_memberships([-1,0,0,2],[2,10,10,4])
    assert specialist.same_memberships([-1,-1],[-1,-1])


def test_no_failed_grouping_is_selected_for_integration(monkeypatch,tmp_path):
    from bioalgo import workers
    from contextlib import nullcontext
    codes=[]
    def fake(provider,inputs,**kwargs):
        assert json.loads(inputs[0]['content'])['parent_prior_evidence']['summary']['supplied']['scaled/proposed']['matched']==58
        code='def partition(obs):\n    return '+str(len(codes))+', None\n'
        codes.append(code)
        return SimpleNamespace(text=json.dumps({'method':'isolated test','source':code}),tool_calls=[],model='fixture',response_id='test')
    monkeypatch.setattr(workers,'_worker_request',fake)
    rows={k:dict(planned=2,scored=2,matched=0,truth=6 if k in ('supplied','inferred') else 0,groups=2,called=2)
          for k in ('supplied','inferred','no_cna_supplied','no_cna_inferred','transcriptional_supplied','transcriptional_inferred')}
    monkeypatch.setattr(specialist,'measure',lambda *args,**kwargs:{'results':rows})
    def stage(name,inputs,run):
        d=tmp_path/name;d.mkdir();return run(d)
    provider=SimpleNamespace(model='mock',role_budget=lambda *a,**kw:nullcontext())
    result=specialist.study('parent','round-001',provider,stage,lambda n:{'max_requests':1,'timeout_seconds':10},{},{},'test',{},8,None)
    assert len(codes)==len(result['trials'])==3 and result['chosen'] is None
    _,files=specialist.role_context('developer','build',{},result)
    assert 'partition_study_source.py' not in files


def test_paired_reference_export_preserves_campaign_cache_and_prior_inputs(tmp_path):
    from hashlib import sha256
    import os
    import numpy as np
    import pytest
    from bioalgo.artifact_storage import deduplicate_artifact
    from bioalgo import partition_specialist as specialist
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'campaign-seal.json').write_text('{}')
    furnished, inferred = [run / name / 'input.npz' for name in ('supplied', 'inferred')]
    for f in (furnished, inferred):
        f.parent.mkdir()
    counts = np.arange(600000, dtype=np.int32).reshape(200,3000)
    marked = np.arange(len(counts)) % 3 == 0
    np.savez(furnished, counts=counts, reference_mask=marked)
    deduplicate_artifact(furnished)
    original = sha256(furnished.read_bytes()).hexdigest()
    cache = run / '.artifact-cache' / original[:2] / original
    os.link(furnished, inferred)
    assert os.path.samefile(cache, inferred)
    assert specialist.prepare_reference_input(furnished, 'no_cna_supplied') == int(marked.sum())
    assert specialist.prepare_reference_input(inferred, 'no_cna_inferred') == 0
    assert sha256(cache.read_bytes()).hexdigest() == sha256(furnished.read_bytes()).hexdigest() == original
    assert not os.path.samefile(furnished, inferred)
    assert list(inferred.parent.iterdir()) == [inferred]
    with np.load(inferred, allow_pickle=False) as data:
        assert np.array_equal(data['counts'], counts) and not data['reference_mask'].any()
    with pytest.raises(ValueError,match='markings'):
        specialist.prepare_reference_input(inferred, 'no_cna_supplied')


def test_intermediate_partitions_use_real_labels_without_changing_final_output(tmp_path, monkeypatch):
    import sys
    import types
    import numpy as np
    from bioalgo import partition_specialist as specialist
    module=types.ModuleType('partition_head')
    def partition(obs):
        module.report_membership('proposed',np.array([0,0,1,1]))
        module.report_membership('confirmed',np.array([0,0,-1,-1]))
        return np.full(4,-1,dtype=int),np.zeros(4,dtype=bool)
    module.partition=partition
    monkeypatch.setitem(sys.modules,'partition_head',module)
    inp=tmp_path/'input.npz';out=tmp_path/'labels.npz'
    np.savez(inp,spot_ids=np.arange(4))
    monkeypatch.setattr(sys,'argv',['driver','--input',str(inp),'--output',str(out)])
    exec(compile(specialist.DRIVER,'generated_driver','exec'),{'__name__':'__main__'})
    assert np.all(specialist.read_output(out,4)[0]==-1)
    assert specialist.stage_measurements(tmp_path,4,None)=={'proposed':{'groups':2},'confirmed':{'groups':1}}
    monkeypatch.setattr(specialist,'_partition_counts',lambda t,l,r:dict(truth=2,matched=len(set(l[l>=0]))))
    assert specialist.stage_measurements(tmp_path,4,{})['proposed']['matched']==2
