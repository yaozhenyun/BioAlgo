"""Quota parity tests using synthetic saved evidence; no jobs or model calls."""
from copy import deepcopy
from pathlib import Path
import hashlib,json,sys
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from test_review_evidence import state,item,document,behavioral,validate,write_json,rewrite_receipt,SOURCE,PROBE,IMAGE,digest
from test_design_review_scope import FILES,review,run_fresh
from bioalgo.engineering_limits import scope
from bioalgo.review_evidence import validate_review_evidence,ReviewEvidenceError
from bioalgo.design_review import validate_design_review,design_review_schema
from bioalgo.review_schema import review_document_schema
from bioalgo.candidate_submission import make_candidate_repair,make_candidate_submission,make_review_submission
MODE={'mode':'unrestricted','context_target_characters':120000,'context_hard_characters':None}

@pytest.mark.parametrize('mode',[None,MODE])
def test_repair_accepts_all_exact_edits_only_in_unrestricted_mode(tmp_path,mode):
    original=''.join(f'v_{i:03d} = 0\n' for i in range(33))
    expected=original.replace(' = 0',' = 1')
    path=tmp_path/'candidate.py';path.write_text(original)
    edits=[{'old_string':f'v_{i:03d} = 0','new_string':f'v_{i:03d} = 1'} for i in range(33)]
    with scope(mode):
        result=json.loads(make_candidate_repair(tmp_path).invoke({'candidate_edits':edits}))
    assert result['accepted'] is (mode is not None)
    assert path.read_text()==(expected if mode else original)

@pytest.mark.parametrize('mode',[None,MODE])
@pytest.mark.parametrize('change',['claim','reason','limits','items','source_bytes','source_span'])
def test_source_review_quota_parity(state,mode,change):
    row=item();doc=document(row);source=SOURCE
    if change in ('claim','reason','limits'):row[change]='x'*(1201 if change=='limits' else 2401)
    if change=='items':doc['blockers']=[item(identifier=f'B{i}') for i in range(25)]
    if change=='source_bytes':source=SOURCE+'#'+('x'*256000)+'\n'
    if change=='source_span':
        source=SOURCE+('# comment\n'*120);row['source']['end']=121
    if change.startswith('source_'):row['source']['sha256']=digest(source)
    with scope(mode):
        if mode is None:
            with pytest.raises(ReviewEvidenceError):validate_review_evidence(doc,source_files={'parent.py':source},audit=[],worker_directory=state['directory'])
        else:
            result=validate_review_evidence(doc,source_files={'parent.py':source},audit=[],worker_directory=state['directory'])
            assert result['blockers']==doc['blockers']
            assert validate_review_evidence(result,source_files={'parent.py':source},audit=[],worker_directory=state['directory'])==result

@pytest.mark.parametrize('mode',[None,MODE])
@pytest.mark.parametrize('change',['third','fields','code','result','receipt','job'])
def test_probe_receipts_match_unrestricted_producer(state,mode,change):
    if change=='third':
        target=state['output'].with_name('probe-003');state['output'].rename(target);state['output']=target
        state['record'].update(probe_number=3,evidence_path=str(target/'evidence.json'))
    if change in ('fields','result'):
        n=25 if change=='fields' else 400
        result={'offset':1,'same':False,**{f'field_{i:03d}':i for i in range(n)}}
        result_sha=write_json(state['output']/'jobs/probe/output/probe_result.json',result)
        rewrite_receipt(state,expected_fields=list(result),scalars=result,result_sha256=result_sha)
    if change in ('code','job'):
        path=state['output']/'jobs/probe/job.json';job=json.loads(path.read_text())
        if change=='code':
            code=PROBE+'#'+('x'*12000)+'\n';(state['output']/'input/model_probe.py').write_text(code)
            job['spec']['source_files']['model_probe.py']=digest(code)
        else:job['spec']['fixture_padding']='x'*128000
        job['fingerprint']=digest(json.dumps(job['spec'],sort_keys=True));write_json(path,job)
        rewrite_receipt(state,job_fingerprint=job['fingerprint'],**({'probe_sha256':digest(code)} if change=='code' else {}))
    if change=='receipt':rewrite_receipt(state,limitations='x'*33000)
    row=behavioral(state)
    if change=='third':row['probe']['number']=3
    with scope(mode):
        if mode is None:
            with pytest.raises(ReviewEvidenceError):validate(state,document(row))
        else:
            result=validate(state,document(row))
            assert result['controller_evidence']['items']['B1']['observed_scalars']==row['probe']['scalars']
            assert validate(state,result)==result
            # Even unrestricted mode must reject tampered evidence.
            row['probe']['evidence_sha256']='0'*64
            with pytest.raises(ReviewEvidenceError):validate(state,document(row))

@pytest.mark.parametrize('mode',[None,MODE])
@pytest.mark.parametrize('change',['claim','reason','limits','items','citations','pointer'])
def test_design_review_quota_parity(mode,change):
    files=deepcopy(FILES);doc=review(files);row=doc['blockers'][0]
    if change in ('claim','reason','limits'):row[change]='x'*12001
    if change=='items':
        doc['blockers']=[dict(deepcopy(row),id=f'B{i}') for i in range(65)]
    if change=='citations':row['citations']*=17
    if change=='pointer':
        key='x'*2049;files['experiment.json']=json.dumps({key:1})
        row['citations']=[{'path':'experiment.json','sha256':digest(files['experiment.json']),'json_pointer':'/'+key}]
    with scope(mode):
        if mode is None:
            with pytest.raises(ValueError):validate_design_review(doc,files)
        else:assert validate_design_review(doc,files)==doc

@pytest.mark.parametrize('mode',[None,MODE])
def test_model_schema_matches_validator_limits(mode):
    with scope(mode):
        source=review_document_schema({'parent.py':SOURCE})
        design=design_review_schema()
    item_schema=source['properties']['blockers']['items']
    assert ('maxItems' in source['properties']['blockers']) is (mode is None)
    assert ('maximum' in item_schema['properties']['probe']['properties']['number']) is (mode is None)
    assert ('maxLength' in item_schema['properties']['claim']) is (mode is None)
    assert ('end-start <= 119' in item_schema['properties']['source']['properties']['end']['description']) is (mode is None)
    finding_schema=design['properties']['blockers']['items']
    assert ('maxItems' in design['properties']['blockers']) is (mode is None)
    assert ('maxLength' in finding_schema['properties']['claim']) is (mode is None)
    assert ('maxItems' in finding_schema['properties']['citations']) is (mode is None)
    assert ('maxLength' in finding_schema['properties']['citations']['items']['properties']['json_pointer']) is (mode is None)
    assert item_schema['properties']['id']['pattern']=='^[A-Za-z][A-Za-z0-9_-]{0,47}$'
    assert finding_schema['properties']['id']['maxLength']==128

@pytest.mark.parametrize('mode',[None,MODE])
def test_tool_instructions_match_active_quota_mode(tmp_path,mode):
    with scope(mode):
        tool=make_review_submission(tmp_path,[],review_context={'source_files':{'parent.py':SOURCE},'audit':[],'worker_directory':tmp_path})
        candidate=make_candidate_submission(tmp_path,[])
    assert ('at most 24' in tool.description) is (mode is None)
    assert ('at most 120' in tool.description) is (mode is None)
    assert ('at most 32' in candidate.description) is (mode is None)

@pytest.mark.parametrize('mode',[None,MODE])
@pytest.mark.parametrize('argument',['document','content'])
def test_large_review_is_saved_in_full_with_hash_and_bounded_audit_preview(tmp_path,mode,argument):
    doc={'blockers':[],'recommendations':[],'fixture_text':'x'*65000}
    audit=[{}];submitted=[]
    with scope(mode):
        result=make_review_submission(tmp_path,submitted,audit=audit).invoke({argument:doc if argument=='document' else json.dumps(doc)})
    if mode:
        assert submitted and json.loads((tmp_path/'review.json').read_text())==doc
        record=audit[-1]['review_submission_validation'][-1]
        assert record['accepted'] and record['submitted_content'] is None
        assert record['content_sha256']==digest(json.dumps(doc,ensure_ascii=False))
    else:
        assert json.loads(result)['accepted'] is False and not submitted
        assert not (tmp_path/'review.json').exists()

from test_reader_argument_recovery import provider
from test_analysis_submission import tool_response
from bioalgo.workers import DeepAgentsWorker
from bioalgo import source_probe

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_fresh_reviewer_submits_large_review_with_complete_delivery(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);doc=review();doc['blockers'][0]['claim']='Full design observation. '*3000
    monkeypatch.setattr(p,'_transport',lambda _:tool_response(backend,'submit_review',{'document':doc},'full-review'))
    with p.role_budget('code_reviewer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=run_fresh(p,backend,tmp_path/'workers')
    assert p.request_count==1
    assert json.loads((Path(result.workspace)/'review.json').read_text())==doc
    assert result.audit['design_review']['deliveries']
    from bioalgo.design_review import validate_design_review_result,design_review_packet
    from dataclasses import asdict
    with scope(MODE):
        assert validate_design_review_result(asdict(result),design_review_packet(FILES)[1],FILES)==doc

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_source_reviewer_retains_long_findings_and_corrects_false_sha(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);doc=document(item());doc['blockers'][0]['claim']='Source finding. '*5000
    calls=[]
    def transport(payload):
        calls.append(payload);proposed=deepcopy(doc)
        assert 'at most 24 items' not in payload.get('instructions','')
        if len(calls)==1:proposed['blockers'][0]['source']['sha256']='0'*64
        else:
            assert len(calls)==2 and 'SHA differs' in json.dumps(payload['input'])
            assert not list((tmp_path/'workers').rglob('review.json'))
        return tool_response(backend,'submit_review',{'document':proposed},'review-'+str(len(calls)))
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('code_reviewer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('code_reviewer','Submit all findings.',tmp_path/'workers',
            required_artifacts=['review.json'],initial_files={'parent.py':SOURCE},synthetic_probe_image=IMAGE)
    saved=json.loads((Path(result.workspace)/'review.json').read_text())
    assert saved['blockers']==doc['blockers'] and p.request_count==2
    with scope(MODE):
        assert validate_review_evidence(saved,source_files={'parent.py':SOURCE},audit=result.audit['effective_model_bindings'],
            worker_directory=result.workspace,image=IMAGE)==saved

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_developer_applies_33_exact_repairs_and_submits(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);calls=[]
    source=''.join(f'v_{i:03d} = 0\n' for i in range(33));edits=[{'old_string':f'v_{i:03d} = 0','new_string':f'v_{i:03d} = 1'} for i in range(33)]
    def transport(payload):
        calls.append(payload)
        if len(calls)==1:return tool_response(backend,'repair_candidate_files',{'candidate_edits':edits},'repair')
        assert len(calls)==2 and 'true' in json.dumps(payload['input']).lower()
        return tool_response(backend,'submit_candidate',{},'submit')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('developer','Apply the exact model repairs.',tmp_path/'workers',
            required_artifacts=['candidate.py','design.md'],initial_files={'candidate.py':source,'design.md':'Offline fixture.'})
    assert p.request_count==2 and (Path(result.workspace)/'candidate.py').read_text()==source.replace(' = 0',' = 1')

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_reviewer_cites_third_probe_with_complete_receipt(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);calls=[];receipts=[]
    def fake_run(source,code,fields,output,*,image):
        (output/'input').mkdir(parents=True)
        (output/'input/source.py').write_text(source);(output/'input/model_probe.py').write_text(code)
        result={'offset':1,'same':False}
        result_sha=write_json(output/'jobs/probe/output/probe_result.json',result)
        spec={'environment':{'kind':'docker','image':image},'source_files':{'source.py':digest(source),'model_probe.py':digest(code)}}
        fingerprint=digest(json.dumps(spec,sort_keys=True))
        write_json(output/'jobs/probe/job.json',{'status':'completed','exit_code':0,'fingerprint':fingerprint,'spec':spec})
        evidence={'status':'completed','job_status':'completed','exit_code':0,'source_sha256':digest(source),'probe_sha256':digest(code),
            'image':image,'job_fingerprint':fingerprint,'expected_fields':fields,'scalars':result,'result_sha256':result_sha,
            'limitations':'Synthetic fixture; no execution or performance claim.'}
        sha=write_json(output/'evidence.json',evidence);receipts.append(sha)
        return evidence
    monkeypatch.setattr(source_probe,'run_source_probe',fake_run)
    def transport(payload):
        calls.append(payload);step=len(calls)
        if step<=3:
            return tool_response(backend,'probe_source',{'source_name':'parent.py','source_sha256':digest(SOURCE),'probe_code':PROBE,
                'expected_fields':['offset','same']},'probe-'+str(step))
        assert step==4 and len(receipts)==3
        row=item('behavioral_counterexample');row['probe']={'number':3,'evidence_sha256':receipts[-1],'scalars':{'offset':1}}
        return tool_response(backend,'submit_review',{'document':document(row)},'review-third')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('code_reviewer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('code_reviewer','Probe and cite a finite observation.',tmp_path/'workers',
            required_artifacts=['review.json'],initial_files={'parent.py':SOURCE},synthetic_probe_image=IMAGE)
    saved=json.loads((Path(result.workspace)/'review.json').read_text())
    assert p.request_count==4 and saved['controller_evidence']['items']['B1']['probe_number']==3
    with scope(MODE):
        assert validate_review_evidence(saved,source_files={'parent.py':SOURCE},audit=result.audit['effective_model_bindings'],
            worker_directory=result.workspace,image=IMAGE)==saved
