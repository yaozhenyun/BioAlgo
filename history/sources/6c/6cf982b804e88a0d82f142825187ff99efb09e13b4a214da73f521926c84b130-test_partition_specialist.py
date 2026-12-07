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
        assert 'previous_parent_membership' not in json.loads(inputs[0]['content'])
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


def test_declared_policy_preserves_model_bytes_and_is_selected_by_measurement(tmp_path, monkeypatch):
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace
    from pathlib import Path
    from bioalgo import partition_specialist as specialist, workers
    base="MEMBERSHIP_POLICY = 'first'\ndef partition(obs):\n    return MEMBERSHIP_POLICY, None\n"
    alt="MEMBERSHIP_POLICY = 'second'"
    raw=json.dumps(dict(method='primary',source=base,comparisons=[dict(method='different tissue rule',assignment=alt)]))
    calls=[]
    def reply(provider,inputs,**kwargs):
        calls.append(inputs)
        return SimpleNamespace(text=raw,tool_calls=[],response_id='bound',model='test')
    monkeypatch.setattr(workers,'_worker_request',reply)
    def assess(head,*args,**kwargs):
        good=head['policy_index']==1
        rows={m:dict(planned=2,scored=2,matched=6*int(good),truth=6,groups=6 if good else 1,called=2)
              for m in ('supplied','inferred')}
        rows.update({s+'_'+m:dict(planned=2,scored=2,matched=0,truth=0,groups=0,called=0) for s in ('no_cna','transcriptional') for m in ('supplied','inferred')})
        return dict(results=rows,source_sha256=head['source_sha256'])
    monkeypatch.setattr(specialist,'measure',assess)
    def stage(name,inputs,run):
        d=tmp_path/name;d.mkdir();return run(d)
    provider=SimpleNamespace(model='fake',role_budget=lambda *a,**kw:nullcontext())
    result=specialist.study('denovo','round-001',provider,stage,lambda n:{'max_requests':1},{},{},'image',{},10,None)
    head=result['chosen']['head']
    assert len(calls)==1 and head['policy_index']==1 and head['response_id']=='bound'
    assert len(result['trials'])==2 and head['source_sha256']!=head['primary_sha256']
    assert Path(head['source_path']).read_bytes()==(base+'\n'+alt+'\n').encode()
    assert Path(head['source_path']).with_name('model-response.txt').read_text()==raw
    assert specialist.role_context('developer','do it',{},result)[1]['partition_study_source.py']==base+'\n'+alt+'\n'

def test_declared_policy_rejects_nonliteral_or_unconsumed_comparisons():
    import json
    import pytest
    from bioalgo import partition_specialist as specialist
    src='def partition(obs):\n    return MEMBERSHIP_POLICY, None\n'
    def raw(src,assignment):return json.dumps(dict(method='main',source=src,comparisons=[dict(method='contrast',assignment=assignment)]))
    for bad in ('X = 2','MEMBERSHIP_POLICY = f()','MEMBERSHIP_POLICY = 0\nx = 1'):
        with pytest.raises(ValueError):specialist.response_policy(raw(src,bad),1)
    with pytest.raises(ValueError):specialist.response_policy(raw('def partition(obs): return None,None','MEMBERSHIP_POLICY=3'),1)

def test_confirmation_uses_only_whole_unseen_development_seeds():
    from bioalgo import partition_specialist as specialist
    positive=[];negative=[]
    for seed in range(1,4):
        for fam in ('A','B'):
            for mode in ('supplied','inferred'):
                positive.append(dict(id=str(seed)+fam+mode,stratum='distributional',reference_mode=mode,seed=seed,family=fam,scenario='mixed',wgd_regime='none'))
            for scen in ('no_cna','transcriptional'):
                negative.append(dict(seed=seed,family=fam,scenario=scen))
    w=dict(split='development',frozen_asset={'key':'development'},cases=positive);c=dict(split='development',cases=negative)
    held=specialist.reserved_cases(w,c)
    assert {row['seed'] for row,mode in held}=={2}
    assert len(held)==12 and len({mode for row,mode in held})==6


def test_evaluator_attributes_unknown_background_separately_from_reported_normal():
    import numpy as np
    from bioalgo import partition_specialist as specialist
    t=dict(pure_mask=np.array([1,1,1,1,1,1,1,0],bool),clone_labels=np.array([0,0,0,0,1,2,0,1]))
    y=np.array([0,0,0,0,0,-1,-1,1])
    normal=np.array([0,0,0,0,0,1,0,0],bool)
    result=specialist.background_counts(t,y,normal)
    assert result['groups_at_least_80_percent_normal']==1
    assert (result['pure_normal_in_clones'],result['pure_tumour_in_clones'])==(4,1)
    assert (result['pure_normal_in_reference'],result['pure_tumour_in_reference'])==(0,1)
    assert result['samples_without_reported_reference']==0
    assert specialist.background_counts(t,y,np.zeros_like(normal))['samples_without_reported_reference']==1

def test_selection_can_trade_small_supplied_f1_gain_for_inferred_coverage():
    def score(matched_supplied, matched_inferred, false_calls=0):
        rows={}
        for mode,num in [('supplied',matched_supplied),('inferred',matched_inferred)]:
            rows[mode]=dict(planned=4,scored=4,matched=num,truth=12,groups=12,called=4)
            for condition in ['no_cna','transcriptional']:
                rows[condition+'_'+mode]=dict(planned=4,scored=4,matched=0,truth=0,
                                              groups=false_calls,called=false_calls)
        return specialist.score_study({'results':rows})
    assert score(8,6)>score(9,0)
    assert score(9,6)>score(8,7)
    assert score(8,6)>score(8,6,false_calls=3)



def test_parent_specialist_receives_the_measured_model_source_only_on_parent_route(tmp_path,monkeypatch):
    prompts=[]
    def submit(provider,out,prompt):
        prompts.append(json.loads(prompt))
        return {'status':'invalid_source','error':'test complete'}
    monkeypatch.setattr(specialist,'author',submit)
    provider=SimpleNamespace(model='fixture',role_budget=lambda *a,**k:nullcontext())
    def stage(name,args,run):
        return run(tmp_path)
    def budget(name):
        return {'max_requests':1,'timeout_seconds':10} if name.endswith('-1') else None
    for lane in ('parent','denovo'):
        specialist.study(lane,'round-001',provider,stage,budget,{}, {}, 'fake',{},5,None)
    prior=prompts[0]['previous_parent_membership']
    assert sha256(prior['implementation'].encode()).hexdigest()==prior['source']
    assert len(prior['results'])==6 and prior['results']['supplied']['truth']>0
    assert 'previous_parent_membership' not in prompts[1]


def test_group_union_feedback_counts_a_witness_without_moving_individual_spots():
    # Three fragments per clone, each too small to pass the ordinary matcher alone.
    truth=dict(pure_mask=np.ones(15,dtype=bool),clone_labels=np.repeat([1,2,0],[6,6,3]),
               clone_ids=np.array([0,1,2]),wgd_clone=np.zeros(3,dtype=bool))
    fragments=np.repeat([9,3,8,2,5,7,6],[2,2,2,2,2,2,3])
    original=fragments.copy()
    assert specialist.achievable_by_joining_groups(truth,fragments,0)==2
    assert np.array_equal(fragments,original)
    mixed=np.tile([1,2,3],5)
    assert specialist.achievable_by_joining_groups(truth,mixed,0)==0
    assert specialist.achievable_by_joining_groups(truth,np.full(15,-1),0)==0


def test_section_linkage_feedback_scores_an_actual_split_and_keeps_private_clones():
    sections=np.array(['left']*4+['right']*4+['extra']*3)
    truth=dict(clone_ids=np.array([0,2,7]),wgd_clone=np.array([False,True,False]),
               clone_labels=np.array([2,2,7,7,2,2,0,0,2,2,0]),pure_mask=np.ones(11,bool))
    labels=np.array([12,12,42,42,12,12,-1,-1,12,12,-1])
    intact=labels.copy()
    out=specialist.section_linkage_counts(labels,sections,truth)
    assert out==dict(predicted_groups_spanning_sections=1,truth_clones_spanning_sections=1,
                     matches_if_group_ids_are_section_local=1)
    assert np.array_equal(labels,intact)
    assert specialist.section_linkage_counts(labels,sections)=={'predicted_groups_spanning_sections':1}
    empty=specialist.section_linkage_counts(np.full(11,-1),sections,truth)
    assert empty['predicted_groups_spanning_sections']==empty['matches_if_group_ids_are_section_local']==0


def test_fitted_baseline_trace_is_optional_and_separate_from_reported_reference(tmp_path,monkeypatch):
    import sys
    from types import ModuleType
    head=ModuleType('partition_head')
    internal=np.array([True,True,False,True])
    output=np.zeros(4,dtype=bool)
    def partition(obs):
        head.report_fitted_reference(internal)
        return np.full(4,-1),output
    head.partition=partition
    monkeypatch.setitem(sys.modules,'partition_head',head)
    inputs=tmp_path/'obs.npz'
    result=tmp_path/'result.npz'
    np.savez(inputs,spot_ids=np.arange(4))
    monkeypatch.setattr(sys,'argv',['driver','--input',str(inputs),'--output',str(result)])
    truth=dict(pure_mask=np.array([True,True,True,False]),clone_labels=np.array([0,2,2,0]))
    assert specialist.fitted_reference_counts(tmp_path,output,truth)=={'fitted_reference_traces':0}
    exec(compile(specialist.DRIVER,'partition_driver.py','exec'),{'__name__':'__main__'})
    labels,reported=specialist.read_output(result,4)
    assert np.array_equal(reported,output) and np.all(labels==-1)
    counts=specialist.fitted_reference_counts(tmp_path,reported,truth)
    assert counts==dict(fitted_reference_traces=1,empty_fitted_reference_traces=0,fitted_reference_spots=3,
                        fitted_reference_spots_not_reported=3,reported_reference_spots_outside_fit=0,
                        pure_normal_in_fitted_reference=1,pure_tumour_in_fitted_reference=1)
