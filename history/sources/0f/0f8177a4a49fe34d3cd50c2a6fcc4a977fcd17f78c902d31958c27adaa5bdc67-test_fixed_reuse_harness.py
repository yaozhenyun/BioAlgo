"""Cache + actual controller/worker routing tests. Numerical outputs are stubs."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,sys,threading,time
import pytest
sys.path.insert(0,str(Path(__file__).parent))
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from test_copykat_campaign_flow import framework
from test_copykat_multimodal_campaign import multimodal
from test_denovo_campaign import denovo
from test_efficient_rounds import efficient_provider,EFFICIENT,inputs_for
from test_analysis_submission import tool_response
from bioalgo import copykat_campaign as campaign
from bioalgo.autonomy_seal import CampaignSeal,verify_events
from bioalgo.autonomous_runtime import Journal
from bioalgo.util import read_json,write_json,sha256
from bioalgo.worker_documents import WorkerEvidence
from bioalgo.workers import DeepAgentsWorker
from bioalgo.campaign_limits import campaign_limits

R=Path(__file__).resolve().parents[1]

def execute(fixture,name):
    fixture.config.update(max_rounds=1,fixed_evaluation_cache=str(fixture.root/'cache'),
                          execution_error_harness=True)
    return campaign.run_campaign(fixture.root,fixture.config,name)

def test_second_parent_launch_reuses_seed_and_identical_candidate_without_any_candidate_execution(multimodal):
    f=multimodal
    first=execute(f,'cache-one')
    before=len(f.all_applications)
    assert before>0 and first['measured_candidate_count']==1
    second=execute(f,'cache-two')
    assert second['measured_candidate_count']==1
    assert len(f.all_applications)==before,'Fixed identical methods must not run again'
    for tag in ['seed','round-001']:
        p=f.root/'runs/cache-two'/('seed/feedback.json' if tag=='seed' else tag+'-feedback.json')
        d=read_json(p)
        assert d['measurement_reuse']['reused'] is True
        assert d['measurement_reuse']['new_candidate_executions']==0
        assert d['measurement_reuse']['source_run']=='cache-one'
        assert not (f.root/'runs/cache-two/stages'/(tag+'-development')).exists()
    assert len(list((f.root/'cache').glob('*.json')))==2
    before_fb=read_json(f.root/'runs/cache-one/round-001-feedback.json')
    after_fb=read_json(f.root/'runs/cache-two/round-001-feedback.json')
    for key in ['development','development_by_seed','gates','real_public_selection']:
        assert after_fb[key]==before_fb[key]
    assert any(e['event']=='fixed_evaluation_reused' for e in verify_events(f.root/'runs/cache-two'))

def test_denovo_saves_first_candidate_and_reuses_same_method_without_importing_a_seed(multimodal,denovo):
    f=multimodal
    first=execute(f,'denovo-cache-one')
    count=len(f.all_applications)
    assert first['algorithm_route']=='denovo' and first['measured_candidate_count']==1
    second=execute(f,'denovo-cache-two')
    assert second['algorithm_route']=='denovo' and len(f.all_applications)==count
    assert not (f.root/'runs/denovo-cache-two/seed').exists()
    assert read_json(f.root/'runs/denovo-cache-two/round-001-feedback.json')['measurement_reuse']['reused']
    assert len(list((f.root/'cache').glob('*.json')))==1

@pytest.mark.parametrize('mutation',['code','image','arguments','data','evaluator'])
def test_changed_method_data_execution_or_evaluator_never_hits_cache(tmp_path,mutation):
    from bioalgo.fixed_evaluation import FixedEvaluationStore,evaluation_identity
    code=tmp_path/'candidate.py';code.write_text('v=1\n')
    data=write_json(tmp_path/'panel.json',{'v':1})
    impl=tmp_path/'src/bioalgo/source.py';impl.parent.mkdir(parents=True);impl.write_text('value=1\n')
    config={'development_panel':'panel.json','candidate_image':'sha256:'+'a'*64}
    files={str(data):sha256(data),str(impl):sha256(impl)}
    candidate={'id':'one','code_artifact':str(code),'code_sha256':sha256(code),'origin':'runtime_api_generated',
               'arguments':[],'io_contract':'npz_multimodal_v2'}
    identity=evaluation_identity(tmp_path,config,files)
    original=FixedEvaluationStore(tmp_path/'cache',identity).key(candidate)[0]
    other=deepcopy(candidate);cfg=deepcopy(config)
    if mutation=='code':
        code.write_text('v=2\n');other['code_sha256']=sha256(code)
    if mutation=='image':cfg['candidate_image']='sha256:'+'b'*64
    if mutation=='arguments':other['arguments']=['--changed']
    if mutation=='data':
        write_json(data,{'v':2});files[str(data)]=sha256(data)
    if mutation=='evaluator':
        impl.write_text('value=2\n');files[str(impl)]=sha256(impl)
    changed=FixedEvaluationStore(tmp_path/'cache',evaluation_identity(tmp_path,cfg,files)).key(other)[0]
    assert changed!=original

def test_route_round_model_and_candidate_labels_do_not_change_fixed_method_identity(tmp_path):
    from bioalgo.fixed_evaluation import FixedEvaluationStore,evaluation_identity
    code=tmp_path/'a.py';code.write_text('v=1')
    other=tmp_path/'b.py';other.write_bytes(code.read_bytes())
    c={'id':'seed','code_artifact':str(code),'code_sha256':sha256(code),'origin':'runtime_api_generated',
       'arguments':[],'io_contract':'npz_multimodal_v2'}
    cfg={'development_panel':'panel.json','algorithm_route':'parent','max_rounds':5,'qualification_seed':111,'provider':{'model':'one'}}
    write_json(tmp_path/'panel.json',{});files={str(tmp_path/'panel.json'):sha256(tmp_path/'panel.json')}
    a=FixedEvaluationStore(tmp_path/'cache',evaluation_identity(tmp_path,cfg,files)).key(c)[0]
    cfg.update(algorithm_route='denovo',max_rounds=2,qualification_seed=222,provider={'model':'two'})
    b=FixedEvaluationStore(tmp_path/'cache',evaluation_identity(tmp_path,cfg,files)).key(
        dict(c,id='round-004',code_artifact=str(other)))[0]
    assert a==b
    store=FixedEvaluationStore(tmp_path/'cache',evaluation_identity(tmp_path,cfg,files))
    assert store.key(c,scope='fixed_wgd_qualification',extra={'seed':1})[0]!=store.key(c,scope='fixed_wgd_qualification',extra={'seed':2})[0]

def build_record(tmp_path):
    from bioalgo.fixed_evaluation import FixedEvaluationStore
    code=tmp_path/'candidate.py';code.write_text('v=1\n')
    candidate={'id':'seed','code_artifact':str(code),'code_sha256':sha256(code),
               'origin':'runtime_api_generated','arguments':[],'io_contract':'npz_multimodal_v2'}
    folder=tmp_path/'run';folder.mkdir()
    seal=CampaignSeal(folder);seal.create({},[code]);journal=Journal(folder/'stages')
    payload={'scores':{'MAE':0.125},'elapsed_seconds':91.25}
    name='seed-fixed-result';seal.append('stage_started',{'name':name})
    journal.stage(name,{},lambda out:payload)
    seal.append('stage_completed',{'name':name,'receipt_sha256':sha256(folder/'stages'/name/'complete.json')})
    store=FixedEvaluationStore(tmp_path/'cache',{'data':'frozen'});key,identity=store.key(candidate)
    with store.locked(key):
        record,binding=store.publish(key,identity,payload,folder,'seed',candidate,payload_stage=name)
    return store,key,record,binding

@pytest.mark.parametrize('target',['record','receipt','artifact','candidate'])
def test_tampered_or_missing_cache_evidence_fails_closed(tmp_path,target):
    store,key,record,binding=build_record(tmp_path)
    assert store.lookup(key)[0]['payload']['elapsed_seconds']==91.25
    if target=='record':
        p=Path(binding['path']);p.chmod(0o600);p.write_text(p.read_text()+' ')
    elif target=='receipt':
        p=Path(record['origin']['folder'])/'stages/seed-fixed-result/complete.json';p.write_text(p.read_text()+' ')
    elif target=='artifact':
        (Path(record['origin']['folder'])/'stages/seed-fixed-result/attempt-000/result.json').unlink()
    else:Path(record['origin']['candidate']['code_artifact']).write_text('v=2\n')
    with pytest.raises((ValueError,OSError)):store.lookup(key)

def test_concurrent_identical_methods_share_one_complete_record(tmp_path):
    from bioalgo.fixed_evaluation import FixedEvaluationStore
    store,key,record,binding=build_record(tmp_path)
    entered=[];active=[0]
    def inspect():
        with store.locked(key):
            active[0]+=1
            assert active[0]==1
            time.sleep(.02)
            entered.append(store.lookup(key)[1])
            active[0]-=1
    workers=[threading.Thread(target=inspect) for _ in range(3)]
    for t in workers:t.start()
    for t in workers:t.join()
    assert entered==[binding]*3

def test_real_numpy_failures_are_grouped_with_exact_source_and_no_raw_input_values():
    from bioalgo.execution_diagnostics import error_packet
    replay=read_json(R/'evidence/diagnostic-replay.json')
    raw_path=next(Path(p) for p in replay['sources'] if p.endswith('/round-001-semantics/attempt-000/result.json'))
    raw=read_json(raw_path)
    packet=error_packet({'semantics':raw},raw['candidate'])
    assert packet['failed_execution_count']==10 and packet['distinct_errors']==1
    group=packet['groups'][0]
    assert group['exception']['exception_class']=='_UFuncNoLoopError'
    assert group['source']['failure_line']==421
    assert any('np.min(spotids[members])' in x['text'] for x in group['source']['lines'])
    assert group['runtime_detail']['operation']=='minimum'
    assert group['runtime_detail']['input_dtypes']==['<U17','<U17']
    assert group['affected_case_count']==10
    assert '/storage/' not in json.dumps(packet) and 'Traceback (most recent call last)' not in json.dumps(packet)

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_worker_receives_exact_error_index_before_first_response_and_can_read_details(tmp_path,monkeypatch,backend):
    from bioalgo.execution_diagnostics import error_packet
    replay=read_json(R/'evidence/diagnostic-replay.json')
    raw=read_json(next(p for p in replay['sources'] if p.endswith('/round-001-semantics/attempt-000/result.json')))
    errors=error_packet({'semantics':raw},raw['candidate'])
    initial={'candidate.py':Path(raw['candidate']['code_artifact']).read_text(),
             'design.md':'Recorded candidate only, no new scientific claim.',
             'feedback.json':json.dumps({'big_table':list(range(15000)),'execution_errors':errors})}
    provider=efficient_provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload);wire=json.dumps(payload['input'])
        assert 'execution_error_index' in wire and '_UFuncNoLoopError' in wire and 'minimum' in wire
        assert 'failure_line' in wire and '421' in wire
        if len(calls)==1:
            return tool_response(backend,'read_batch',{'requests':[{'path':'feedback.json','pointer':'/execution_errors/groups/0'}]},'read')
        assert 'affected_case_count' in wire and 'input_dtypes' in wire
        return tool_response(backend,'submit_analysis',{'content':'Observed minimum ufunc on string dtype at candidate line 421. Numerical performance unmeasured.'},'submit')
    monkeypatch.setattr(provider,'_transport',transport)
    with provider.role_budget('performance_analyst',**campaign_limits({'engineering_limits':EFFICIENT})['role_budgets']['performance_analyst']):
        result=DeepAgentsWorker(provider,backend,explicit_submission=True).run('performance_analyst',
            'Diagnose the supplied failed input checks.',tmp_path/'work',required_artifacts=['analysis.md'],initial_files=initial)
    assert len(calls)==2 and Path(result.workspace,'analysis.md').exists()

def test_unknown_runtime_text_is_not_forwarded_as_error_detail():
    from bioalgo.execution_diagnostics import runtime_detail
    detail=runtime_detail('ValueError: PRIVATE_PATIENT sk-SECRET [987654321]',
                          {'exception_class':'ValueError','candidate_line':2})
    assert detail['message_status']=='raw_message_withheld'
    assert 'PRIVATE' not in json.dumps(detail) and '987654321' not in json.dumps(detail)

@pytest.mark.parametrize('fixed_wgd_passes',[False,True])
def test_fresh_twenty_only_after_all_fixed_gates_and_can_start_in_round_one(multimodal,monkeypatch,fixed_wgd_passes):
    f=multimodal;f.config['max_rounds']=1
    w=campaign.wgd_task
    f.config['wgd_task']={'version':w.VERSION}
    asset=write_json(f.root/'assets.json',{'fixture':True})
    f.config['wgd_assets']={'manifest':str(asset),'sha256':sha256(asset)}
    panel=lambda split:{'split':split,'cases':[],'frozen_asset':{'panel_manifest':str(asset)}}
    monkeypatch.setattr(w,'frozen_startup',lambda *a,**k:{'development':panel('development'),'qualification':panel('qualification')})
    monkeypatch.setattr(w,'record_frozen_panel',lambda panel,out:panel)
    monkeypatch.setattr(w,'real_summary',lambda real:{'fixture':True})
    monkeypatch.setattr(w,'render_report',lambda render,*a,**k:render(*a,**k))
    calls=[]
    def wgd_evaluate(panel,candidate,out,**kwargs):
        calls.append(('wgd',panel['split'],candidate['id']))
        return {'summary':{'passed':panel['split']=='development' or fixed_wgd_passes},'results':[]}
    monkeypatch.setattr(w,'evaluate_panel',wgd_evaluate)
    def gate(base,summary,real=None):
        out=deepcopy(base);out['checks']['fixed_wgd_fixture']=summary['passed']
        out['qualified'] &= summary['passed'];return out
    monkeypatch.setattr(w,'apply_gate',gate)
    monkeypatch.setattr(w,'verify_saved',lambda *a,**k:{'status':'verified'})
    monkeypatch.setattr(campaign,'search_merit',campaign.cna_search_merit)
    evaluate=campaign.evaluate_panel
    def passing(*a,**k):
        a=list(a)
        if a[2]['id']!='seed':a[2]=dict(a[2],id='round-002')
        return evaluate(*a,**k)
    monkeypatch.setattr(campaign,'evaluate_panel',passing)
    prepare=campaign.prepare_panel
    def fresh(*a,**k):
        calls.append(('fresh20',));return prepare(*a,**k)
    monkeypatch.setattr(campaign,'prepare_panel',fresh)
    result=campaign.run_campaign(f.root,f.config,'fixed-before-fresh')
    if fixed_wgd_passes:
        assert result['status']=='qualified' and result['rounds']==1,result
        assert calls.index(('wgd','qualification','round-001'))<calls.index(('fresh20',))
        assert calls.count(('fresh20',))==1
    else:
        assert result['status']=='not_qualified',result
        assert ('fresh20',) not in calls
        assert not list((f.root/'runs/fixed-before-fresh/stages').glob('round-[0-9][0-9][0-9]-qualification-panel'))


from test_copykat_release import saved
from test_copykat_multimodal_release import final_evidence_fixture

def test_fixed_wgd_panel_is_not_counted_as_another_fresh_cna_panel(saved):
    saved.persist()
    saved.stage('round-001-wgd-qualification-panel',{'fixed_wgd':True})
    result=saved.verify()
    assert result['status']=='verified' and result['panel_scope']['qualification_attempts']==1
    assert result['panel_scope']['qualification_worlds']==20

def test_final_verifier_uses_original_fixed_evidence_but_current_fresh_qualification(tmp_path,final_evidence_fixture,monkeypatch):
    from bioalgo import copykat_multimodal_release as release, fixed_evaluation, copykat_release_semantics
    folder,_,stages,calls=final_evidence_fixture
    original=tmp_path/'original-fixed'
    old_candidate={'id':'round-003','code_sha256':'a'*64}
    monkeypatch.setattr(fixed_evaluation,'fixed_origin',lambda *a,**k:(original,'round-003',old_candidate))
    current_stages=deepcopy(stages)
    for key,value in current_stages.items():
        if key not in {'round-001-qualification','round-001-qualification-panel','round-001-qualification-reference-free'}:
            stages[key.replace('round-001','round-003')]=value
            del stages[key]
    observed=[]
    old_saved=release.sealed_stage_receipt
    def read(source,name,events):
        observed.append((Path(source),name))
        assert Path(source)==(folder if name.startswith('round-001-') else original)
        return old_saved(source,name,events)
    monkeypatch.setattr(release,'sealed_stage_receipt',read)
    correctness=[]
    monkeypatch.setattr(copykat_release_semantics,'verify_correctness_evidence',
        lambda *a,**k:correctness.append(a[:3]) or {'status':'verified'})
    result=release.verify_multimodal_final_evidence(tmp_path,folder,'round-001',
        {'id':'round-001','code_sha256':'a'*64},tmp_path/'audit',image='fixture',limits={},timeout=10)
    assert result['status']=='verified'
    assert correctness==[(original,'round-003',old_candidate)]
    assert calls['real'][0][3]==old_candidate
    assert (folder,'round-001-qualification') in observed
    assert (original,'round-003-development') in observed
