"""Actual filesystem-tool caller mistakes should remain correctable in one session."""
import json,sys
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
sys.path.insert(0,'/opt/bioalgo/runtime/releases/cna-wgd-hardening-20261110-r9/tests')
from test_reader_argument_recovery import provider
from test_analysis_submission import tool_response
from bioalgo.workers import DeepAgentsWorker
LONG='a'*5000
CASES=[
 ('read_missing','read_file',{'file_path':'/absent.py'}),
 ('read_traversal','read_file',{'file_path':'/../outside.py'}),
 ('read_nul','read_file',{'file_path':'/bad\x00name.py'}),
 ('read_long','read_file',{'file_path':'/'+LONG}),
 ('read_bad_offset','read_file',{'file_path':'/candidate.py','offset':'invalid'}),
 ('ls_missing','ls',{'path':'/absent'}),
 ('ls_traversal','ls',{'path':'/../'}),
 ('ls_nul','ls',{'path':'/bad\x00name'}),
 ('ls_long','ls',{'path':'/'+LONG}),
 ('glob_traversal','glob',{'pattern':'../*.py'}),
 ('glob_nul','glob',{'pattern':'bad\x00*'}),
 ('glob_long','glob',{'pattern':LONG}),
 ('grep_traversal','grep',{'pattern':'value','path':'/../'}),
 ('grep_nul','grep',{'pattern':'value','path':'/bad\x00'}),
 ('grep_long','grep',{'pattern':'value','path':'/'+LONG}),
 ('grep_nul_pattern','grep',{'pattern':'bad\x00value'}),
 ('grep_bad_glob','grep',{'pattern':'value','glob':'../*.py'}),
 ('write_traversal','write_file',{'file_path':'/../outside.py','content':'should not write'}),
 ('write_nul','write_file',{'file_path':'/bad\x00.py','content':'should not write'}),
 ('write_long','write_file',{'file_path':'/'+LONG,'content':'should not write'}),
 ('edit_traversal','edit_file',{'file_path':'/../outside.py','old_string':'x','new_string':'y'}),
 ('edit_nul','edit_file',{'file_path':'/bad\x00.py','old_string':'x','new_string':'y'}),
 ('edit_long','edit_file',{'file_path':'/'+LONG,'old_string':'x','new_string':'y'}),
 ('edit_nomatch','edit_file',{'file_path':'/candidate.py','old_string':'not present','new_string':'y'}),
 ('json_missing','read_json',{'path':'/absent.json'}),
 ('json_traversal','read_json',{'path':'../secret.json'}),
 ('json_nul','read_json',{'path':'bad\x00.json'}),
 ('json_long','read_json',{'path':LONG+'.json'}),
]
@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('label,tool,args',CASES,ids=[x[0] for x in CASES])
def test_filesystem_argument_is_correctable_in_actual_worker(tmp_path,monkeypatch,backend,label,tool,args):
    p=provider(tmp_path,monkeypatch);calls=[]
    outside=tmp_path/'outside.py';outside.write_text('x')
    initial={'candidate.py':'value = 1\n','design.md':'Fixture design.','feedback.json':'{"value":1}'}
    def transport(payload):
        calls.append(payload);step=len(calls)
        if step==1:return tool_response(backend,tool,args,'bad')
        if step==2:
            assert outside.read_text()=='x'
            return tool_response(backend,'read_file',{'file_path':'/candidate.py'},'read-source')
        assert step==3 and 'value = 1' in json.dumps(payload['input'])
        return tool_response(backend,'submit_candidate',{},'submit')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('developer','Inspect and submit existing valid files.',tmp_path/'workers',
            required_artifacts=['candidate.py','design.md'],initial_files=initial)
    assert p.request_count==3 and len(list((tmp_path/'workers').glob('session_*')))==1
    assert outside.read_text()=='x'
    assert all((Path(result.workspace)/name).read_text()==text for name,text in initial.items())

from types import SimpleNamespace
from bioalgo.workers import workspace_tool_middleware
from bioalgo.provider import ProviderError
from test_analysis_submission import provider_for
import errno

@pytest.mark.parametrize('name,args',[
 ('read_file',{'file_path':'/bad\x00'}),('write_file',{'file_path':'bad\x00','content':'x'}),
 ('edit_file',{'file_path':'bad\x00','old_string':'x','new_string':'y'}),('ls',{'path':'bad\x00'}),
 ('grep',{'pattern':'bad\x00'}),('grep',{'path':'bad\x00','pattern':'x'}),
 ('glob',{'pattern':'bad\x00*'})])
def test_nul_arguments_are_rejected_before_handler_with_exact_call_identity(name,args):
    def forbidden(request):raise AssertionError('Rejected argument must not reach handler')
    request=SimpleNamespace(tool_call={'name':name,'args':args,'id':'exact-id'})
    result=workspace_tool_middleware().wrap_tool_call(request,forbidden)
    body=json.loads(result.content)
    assert result.status=='error' and result.tool_call_id=='exact-id' and result.name==name
    assert body['executed'] is False and body['category']=='invalid_filesystem_argument'

@pytest.mark.parametrize('name,args',[
 ('write_file',{'file_path':'/draft.txt','content':'valid\x00data'}),
 ('edit_file',{'file_path':'/draft.txt','old_string':'bad\x00','new_string':''}),
 ('read_json',{'path':'/feedback.json','pointer':'/key\x00'}),
 ('submit_analysis',{'content':'Observation\x00marker'})])
def test_nul_in_non_filesystem_data_is_not_rewritten_or_rejected(name,args):
    request=SimpleNamespace(tool_call={'name':name,'args':args,'id':'data-id'})
    marker=object()
    def handler(received):
        assert received is request and received.tool_call['args']==args
        return marker
    assert workspace_tool_middleware().wrap_tool_call(request,handler) is marker

@pytest.mark.parametrize('name,error',[
 ('read_file',PermissionError(errno.EACCES,'permission fixture')),
 ('read_file',OSError(errno.EIO,'IO fixture')),
 ('read_file',OSError(errno.ENOSPC,'storage fixture')),
 ('read_file',ValueError('unexpected handler bug')),
 ('write_file',OSError(errno.ENAMETOOLONG,'writing fixture')),
 ('edit_file',OSError(errno.ENAMETOOLONG,'editing fixture')),
 ('submit_candidate',OSError(errno.ENAMETOOLONG,'submission fixture'))])
def test_real_failures_and_potential_partial_writes_are_not_swallowed(name,error):
    request=SimpleNamespace(tool_call={'name':name,'args':{'file_path':'/candidate.py'},'id':'io'})
    def handler(_):raise error
    with pytest.raises(type(error)) as caught:workspace_tool_middleware().wrap_tool_call(request,handler)
    assert caught.value is error

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('repeat',[False,True])
def test_reader_file_error_preserves_original_bounded_role_budget(tmp_path,monkeypatch,backend,repeat):
    p=provider_for(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload)
        if len(calls)>1:
            assert 'invalid_filesystem_argument' in json.dumps(payload['input'])
        if len(calls)==1 or repeat:
            return tool_response(backend,'read_file',{'file_path':'/bad\x00'},'bad-'+str(len(calls)))
        return tool_response(backend,'submit_analysis',{'content':'Fixture report.'},'report')
    monkeypatch.setattr(p,'_transport',transport)
    def run():
        return DeepAgentsWorker(p,backend,explicit_submission=True).run('performance_analyst','Read and report.',tmp_path/'workers',
            required_artifacts=['analysis.md'],initial_files={'candidate.py':'value = 1\n'})
    with p.role_budget('performance_analyst',max_requests=4,timeout_seconds=60):
        budget_id=p.role_budget_snapshot()['id']
        if repeat:
            with pytest.raises(ProviderError) as caught:run()
            assert caught.value.category=='role_request_limit' and p.request_count==4
            assert not list((tmp_path/'workers').rglob('analysis.md'))
        else:
            result=run();assert p.request_count==2
            assert (Path(result.workspace)/'analysis.md').read_text()=='Fixture report.'
        assert p.role_budget_snapshot()['id']==budget_id
