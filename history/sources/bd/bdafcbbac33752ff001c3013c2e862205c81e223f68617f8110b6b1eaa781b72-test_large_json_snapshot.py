"""Lossless approved JSON snapshots match explicit unlimited artifact mode."""
import hashlib,json,sys
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from bioalgo.engineering_limits import scope
from bioalgo.worker_documents import JsonReferenceReader,DocumentReadError,MAX_RESULT_BYTES,MAX_DOCUMENT_BYTES
from bioalgo.planning_backend import planning_filesystem_backend
from test_reader_argument_recovery import provider
from test_analysis_submission import tool_response
from bioalgo.workers import DeepAgentsWorker
from test_design_review_scope import run_fresh,FILES
from bioalgo.design_review import design_review_packet,validate_design_review_result
from bioalgo import source_probe
MODE={'mode':'unrestricted','context_target_characters':120000,'context_hard_characters':None}
LARGE={'prefix':'start','payload':'A🧬中\\line\n'*18000,'tail':{'measurement':0.123456789012345,'accepted':False}}
def content():return json.dumps(LARGE,ensure_ascii=False,separators=(',',':'))
def digest(raw):return hashlib.sha256(raw).hexdigest()

@pytest.mark.parametrize('mode',[None,MODE])
@pytest.mark.parametrize('descriptor',[False,True])
def test_large_snapshot_mode_parity_and_bounded_exact_pagination(tmp_path,monkeypatch,mode,descriptor):
    import os
    if descriptor:monkeypatch.setattr(os,'supports_dir_fd',set(os.supports_dir_fd)|{os.open})
    else:monkeypatch.setattr(os,'supports_dir_fd',set())
    raw=content().encode();assert len(raw)>MAX_DOCUMENT_BYTES
    file=tmp_path/'feedback.json';file.write_bytes(raw)
    with scope(mode):
        if mode is None:
            with pytest.raises(DocumentReadError,match='256000'):JsonReferenceReader(tmp_path,['feedback.json'])
            return
        reader=JsonReferenceReader(tmp_path,['feedback.json'])
        # Subsequent file edits cannot alter the approved in-memory snapshot.
        file.write_text('{"different":"document"}')
        cursor=0;chunks=[]
        while True:
            text=reader.read('feedback.json','/payload',cursor=cursor,limit=8192)
            assert len(text.encode())<=MAX_RESULT_BYTES
            page=json.loads(text);assert page['ok'] and page['document_sha256']==digest(raw)
            chunks.append(page['text'])
            if page['next_cursor'] is None:break
            assert page['next_cursor']>cursor;cursor=page['next_cursor']
        assert ''.join(chunks)==LARGE['payload']
        tail=json.loads(reader.read('feedback.json','/tail/measurement'))
        assert tail['value']==LARGE['tail']['measurement'] and tail['complete']

@pytest.mark.parametrize('mode',[None,MODE])
def test_backend_navigation_large_snapshot_preserves_complete_read_access(tmp_path,mode):
    text=content();(tmp_path/'feedback.json').write_text(text)
    with scope(mode):
        if mode is None:
            with pytest.raises(DocumentReadError):planning_filesystem_backend(tmp_path,{'feedback.json':text})
            return
        backend=planning_filesystem_backend(tmp_path,{'feedback.json':text})
        result=backend.read('/feedback.json')
        assert result.error is None
        data=result.file_data['content']
        if isinstance(data,bytes):data=data.decode()
        nav=json.loads(data)
        assert nav['read_file_mode']=='structured_json_navigation' and nav['next_tool']=='read_json'
        assert len(data.encode())<=MAX_RESULT_BYTES+1024
        assert nav['snapshot']['document_sha256']==digest(text.encode())

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('role',['performance_analyst','code_reviewer','developer'])
def test_actual_worker_starts_reads_large_approved_json_and_finishes(tmp_path,monkeypatch,backend,role):
    p=provider(tmp_path,monkeypatch);calls=[];text=content()
    files={'feedback.json':text,'candidate.py':'value = 1\n','design.md':'Offline snapshot fixture.'}
    required={'performance_analyst':['analysis.md'],'code_reviewer':['review.json'],'developer':['candidate.py','design.md']}[role]
    def transport(payload):
        calls.append(payload);step=len(calls)
        if step==1:return tool_response(backend,'read_json',{'path':'/feedback.json','pointer':'/tail/measurement'},'tail')
        assert step==2
        assert str(LARGE['tail']['measurement']) in json.dumps(payload['input'])
        tool,args={'performance_analyst':('submit_analysis',{'content':'Fixture observation only; not science.'}),
            'code_reviewer':('submit_review',{'document':{'blockers':[],'recommendations':[]}}),
            'developer':('submit_candidate',{})}[role]
        return tool_response(backend,tool,args,'submit')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget(role,max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run(role,'Inspect exact tail evidence and submit.',tmp_path/'workers',
            required_artifacts=required,initial_files=files)
    assert p.request_count==2
    assert (Path(result.workspace)/'feedback.json').read_text()==text
    assert all((Path(result.workspace)/name).is_file() for name in required)

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_fresh_review_delivers_large_design_and_preserves_binding(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);files=dict(FILES,**{'experiment.json':content()});packet,contract=design_review_packet(files)
    def transport(payload):
        assert any(packet in row.get('content','') for row in payload['input'] if isinstance(row.get('content'),str))
        return tool_response(backend,'submit_review',{'document':{'blockers':[],'recommendations':[]}},'full-input-review')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('code_reviewer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=run_fresh(p,backend,tmp_path/'workers',files=files)
    assert p.request_count==1 and result.audit['design_review']['deliveries']
    from dataclasses import asdict
    with scope(MODE):assert validate_design_review_result(asdict(result),contract,files)=={'blockers':[],'recommendations':[]}

@pytest.mark.parametrize('defect',['symlink','duplicate','nonfinite','malformed'])
def test_unrestricted_snapshot_preserves_integrity_rejections(tmp_path,defect):
    path=tmp_path/'feedback.json'
    if defect=='symlink':
        target=tmp_path/'target.json';target.write_text(content());path.symlink_to(target)
    else:
        raw={'duplicate':'{"x":1,"x":2}','nonfinite':'{"x":1e309}','malformed':'{"x":'}[defect]
        path.write_text(raw)
    with scope(MODE):
        with pytest.raises(DocumentReadError):JsonReferenceReader(tmp_path,['feedback.json'])

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_worker_corrects_bad_read_arguments_then_reads_exact_values(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload);step=len(calls)
        if step==1:return tool_response(backend,'read_json',{'path':'feedback.json','cursor':'invalid'},'bad-argument')
        if step==2:return tool_response(backend,'read_json',{'path':'feedback.json','pointer':'/tail/measurement'},'corrected-read')
        assert step==3 and str(LARGE['tail']['measurement']) in json.dumps(payload['input'])
        return tool_response(backend,'submit_analysis',{'content':'Exact fixture observation, not qualified.'},'analysis')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('performance_analyst',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('performance_analyst','Read evidence and submit.',tmp_path/'workers',
            required_artifacts=['analysis.md'],initial_files={'feedback.json':json.dumps({'tail':LARGE['tail']})})
    assert p.request_count==3 and (Path(result.workspace)/'analysis.md').is_file()

@pytest.mark.parametrize('mode',[None,MODE])
def test_huge_integer_already_has_safe_runner_rejection_and_does_not_latch_tool(tmp_path,monkeypatch,mode):
    # Use the real run_source_probe result validator; only execution is scripted.
    numbers=[10**1000,1];jobs=[]
    class FakeRunner:
        def __init__(self,root,registry):self.root=Path(root)
        def submit_job(self,*args,**kwargs):
            output=self.root/'probe/output';output.mkdir(parents=True)
            (output/'probe_result.json').write_text(json.dumps({'offset':numbers[len(jobs)]}))
            jobs.append(output);return {'id':'probe'}
        def wait_until_terminal(self,*args,**kwargs):
            return {'status':'completed','exit_code':0,'fingerprint':'fixture','output_dir':str(self.root/'probe/output')}
    monkeypatch.setattr(source_probe,'JobRunner',FakeRunner)
    source='def transform(x):\n    return x+1\n';code='def probe(module):\n    return {"offset":module.transform(0)}\n'
    directory=tmp_path/'session';directory.mkdir();(directory/'parent.py').write_text(source)
    audit=[{}]
    with scope(mode):
        tool=source_probe.make_source_probe(directory,{'parent.py':source},'sha256:'+'a'*64,audit)
        args={'source_name':'parent.py','source_sha256':digest(source.encode()),'probe_code':code,'expected_fields':['offset']}
        failed=json.loads(tool.invoke(args));ok=json.loads(tool.invoke(args))
    assert failed['accepted'] is True and failed['status']=='failed' and failed['category']=='invalid_scalar_result'
    assert 'scalars' not in failed
    assert ok['status']=='completed' and ok['scalars']=={'offset':1} and ok['probe_number']==2
    assert len(audit[0]['source_probes'])==2

@pytest.mark.parametrize('backend',['native','json_action'])
def test_large_fresh_packet_survives_read_and_rejected_submission(tmp_path,monkeypatch,backend):
    from copy import deepcopy
    from dataclasses import asdict
    from test_design_review_scope import review
    p=provider(tmp_path,monkeypatch);files=dict(FILES,**{'experiment.json':content()})
    packet,contract=design_review_packet(files);calls=[]
    expected=review(files);expected['blockers'][0]['citations'][0]['json_pointer']='/tail'
    def transport(payload):
        calls.append(payload);step=len(calls)
        assert any(packet in row.get('content','') for row in payload['input'] if isinstance(row.get('content'),str))
        if step==1:return tool_response(backend,'read_json',{'path':'experiment.json','pointer':'/tail'},'tail')
        proposed=deepcopy(expected)
        if step==2:proposed['blockers'][0]['citations'][0]['sha256']='0'*64
        else:
            assert step==3 and 'SHA256 does not match' in json.dumps(payload['input'])
            assert not list((tmp_path/'workers').rglob('review.json'))
        return tool_response(backend,'submit_review',{'document':proposed},'submit-'+str(step))
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('code_reviewer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=run_fresh(p,backend,tmp_path/'workers',files=files)
    assert p.request_count==3 and len(result.audit['design_review']['deliveries'])==3
    with scope(MODE):assert validate_design_review_result(asdict(result),contract,files)==expected

@pytest.mark.parametrize('mode',[None,MODE])
def test_only_unrestricted_explicit_workers_disable_human_eviction(tmp_path,monkeypatch,mode):
    import deepagents
    from deepagents.middleware.filesystem import FilesystemMiddleware
    from test_analysis_submission import provider_for,bound_tools
    p=provider(tmp_path,monkeypatch) if mode else provider_for(tmp_path,monkeypatch)
    original=deepagents.create_deep_agent;seen=[]
    def create(*args,**kwargs):
        seen.extend(m for m in kwargs['middleware'] if type(m) is FilesystemMiddleware)
        return original(*args,**kwargs)
    monkeypatch.setattr(deepagents,'create_deep_agent',create)
    def transport(payload):
        assert not {'execute','task','write_file','edit_file','delete'} & bound_tools(payload,'native')
        return tool_response('native','submit_analysis',{'content':'Fixture report.'},'report')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('performance_analyst',max_requests=None if mode else 2,timeout_seconds=None if mode else 60,unrestricted=bool(mode)):
        DeepAgentsWorker(p,'native',explicit_submission=True).run('performance_analyst','Submit.',tmp_path/'workers',
            required_artifacts=['analysis.md'],initial_files={'feedback.json':'{}'})
    assert len(seen)==(1 if mode else 0)
    if seen:
        assert seen[0]._human_message_token_limit_before_evict is None
        assert seen[0]._tool_token_limit_before_evict==20000
