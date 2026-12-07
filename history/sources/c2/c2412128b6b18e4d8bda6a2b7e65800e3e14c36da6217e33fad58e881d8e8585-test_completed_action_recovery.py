"""Completed-response errors must be corrected without executing partial call groups."""
import json,sys
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from bioalgo.provider import parse_response,ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import tool_response
from test_unrestricted_engineering import provider

def native_bad(kind):
    args={'truncated':'{"file_path":','array':'[]','duplicate':'{"file_path":"/candidate.py","file_path":"/forbidden.txt"}',
          'nan':'{"limit":NaN}','overflow':'{"limit":1e999}','deep':'{"x":'+'['*2000+'0'+']'*2000} 
    call={'type':'function_call','name':'read_file','call_id':'BAD_CALL','arguments':args.get(kind,'{}')}
    if kind=='invalid_id':call['call_id']=['bad']
    if kind=='empty_id':call['call_id']=''
    if kind=='invalid_name':call['name']=['bad']
    if kind=='surrogate':call['arguments']='{"file_path":"' + chr(0xd800) + '"}'
    if kind=='unfinished_call':call['status']='in_progress'
    output=[call]
    if kind=='duplicate_id':output.append(dict(call))
    return {'status':'completed','id':'rejected-response','model':'fixture','output':output,'usage':{'total_tokens':7}}

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('kind',['truncated','array','duplicate','nan','overflow','deep','invalid_id','empty_id','invalid_name','duplicate_id','surrogate','unfinished_call'])
def test_native_completed_action_corrects_in_same_graph_without_replay(tmp_path,monkeypatch,kind,backend):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload);n=len(calls)
        if n==1:return tool_response(backend,'edit_file',{'file_path':'/candidate.py','old_string':'x = 1','new_string':'x = 2'},'edit-once')
        if n==2:
            bad=native_bad(kind)
            bad['output'].insert(0,tool_response(backend,'write_file',{'file_path':'/forbidden.txt','content':'NEVER_EXECUTE'},'VALID_BUT_REJECTED')['output'][0])
            return bad
        assert n in (3,4)
        history=json.dumps(payload['input'])
        assert 'not executed' in history and 'NEVER_EXECUTE' in history
        # Malformed protocol items are retained as diagnostic text, not active call items.
        assert not any(x.get('type') in ('function_call','function_call_output') and
                       x.get('call_id') in ('BAD_CALL','VALID_BUT_REJECTED') for x in payload['input'])
        work=next((tmp_path/'workers').glob('session_*'))
        assert (work/'candidate.py').read_text()=='x = 2\n'
        assert not (work/'forbidden.txt').exists()
        if n==3:return tool_response(backend,'read_file',{'file_path':'/candidate.py'},'read-after-correction')
        return tool_response(backend,'submit_candidate',{},'submit')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('developer','Edit and submit.',tmp_path/'workers',
            required_artifacts=['candidate.py','design.md'],initial_files={'candidate.py':'x = 1\n','design.md':'Offline fixture.'})
    assert result.audit['completion_basis']=='validated_candidate_submission' and p.request_count==4
    ends=[x for x in p.records if x['event']=='request_end']
    assert len(ends)==4 and ends[1]['completion']=='received' and ends[1]['category']=='model_output'
    assert ends[1]['usage']['total_tokens']==7
    assert not p.summary()['unknown_completion']
    corrections=[c for row in result.audit['effective_model_bindings'] for c in row.get('action_protocol_corrections',[])]
    assert len(corrections)==1 and corrections[0]['reason']=='invalid_native_action'
    assert corrections[0]['response_id']=='rejected-response'
    assert len(list((tmp_path/'workers').glob('session_*')))==1

@pytest.mark.parametrize('kind',['duplicate','nan','overflow','invalid_id','empty_id','invalid_name','duplicate_id','surrogate','unfinished_call'])
def test_parser_never_accepts_ambiguous_or_nonfinite_native_actions(kind):
    with pytest.raises(ProviderError):parse_response(native_bad(kind))

@pytest.mark.parametrize('status',['incomplete','failed','in_progress'])
def test_uncompleted_response_is_never_a_correctable_action(tmp_path,monkeypatch,status):
    p=provider(tmp_path,monkeypatch)
    def transport(payload):
        value=native_bad('truncated');value['status']=status;return value
    monkeypatch.setattr(p,'_transport',transport)
    with pytest.raises(ProviderError):
        with p.role_budget('developer',max_requests=None,timeout_seconds=None,unrestricted=True):
            DeepAgentsWorker(p,'native',explicit_submission=True).run('developer','Submit.',tmp_path/'workers',
                required_artifacts=['candidate.py','design.md'],initial_files={'candidate.py':'x = 1\n','design.md':'Offline fixture.'})
    assert p.request_count==1
    assert not list((tmp_path/'workers').rglob('worker_result.json'))

@pytest.mark.parametrize('raw',[
    '{"tool":"write_file","arguments":{"file_path":"/forbidden.txt","content":"one","content":"two"}}',
    '{"tool":"write_file","arguments":{"file_path":"/forbidden.txt","content":NaN}}',
    json.dumps({'tool':'knowledge_read','arguments':{'document_id':chr(0xd800)}}),
])
def test_json_action_rejects_duplicate_and_nonfinite_before_tool_execution(tmp_path,monkeypatch,raw):
    p=provider(tmp_path,monkeypatch);calls=[]
    def transport(payload):
        calls.append(payload)
        if len(calls)==1:
            return {'status':'completed','output':[{'type':'message','role':'assistant','content':[{'type':'output_text','text':raw}]}]}
        assert len(calls)==2 and 'not executed' in json.dumps(payload['input'])
        assert not list((tmp_path/'workers').rglob('forbidden.txt'))
        return tool_response('json_action','submit_candidate',{},'submit')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=DeepAgentsWorker(p,'json_action',explicit_submission=True).run('developer','Submit.',tmp_path/'workers',
            required_artifacts=['candidate.py','design.md'],initial_files={'candidate.py':'x = 1\n','design.md':'Offline fixture.'})
    assert result.audit['completion_basis']=='validated_candidate_submission'

@pytest.mark.parametrize('tamper',[False,True])
def test_native_correction_revalidates_exact_revision_inputs(tmp_path,monkeypatch,tamper):
    from test_design_revision_context import source_files,revision_task,revision_input_packet
    p=provider(tmp_path,monkeypatch);files=source_files();prompt=revision_task('Revise.',files)
    packet,contract=revision_input_packet(files);expected=json.loads(files['previous_design.json'])
    expected['specification']['objective']='Model-authored revised fixture, not a measured result.'
    calls=[]
    def transport(payload):
        calls.append(payload)
        assert any(x.get('role')=='user' and packet in str(x.get('content','')) for x in payload['input'])
        if len(calls)==1:
            if tamper:
                work=next((tmp_path/'workers').glob('session_*'))
                (work/'previous_design.json').write_text('{"changed":true}')
            return native_bad('truncated')
        assert len(calls)==2
        result=tool_response('native','submit_ideas',{'content':json.dumps(expected)},'valid')
        result['id']='valid-revision';return result
    monkeypatch.setattr(p,'_transport',transport)
    def run():
        with p.role_budget('idea_generator',max_requests=None,timeout_seconds=None,unrestricted=True):
            return DeepAgentsWorker(p,'native',explicit_submission=True).run('idea_generator',prompt,tmp_path/'workers',
                required_artifacts=['design-proposal.json'],initial_files=files)
    if tamper:
        with pytest.raises(ProviderError) as error:run()
        assert error.value.category=='context_integrity' and p.request_count==1
        assert not list((tmp_path/'workers').rglob('design-proposal.json'))
    else:
        result=run()
        assert json.loads((Path(result.workspace)/'design-proposal.json').read_text())==expected
        for name,text in files.items():assert (Path(result.workspace)/name).read_bytes()==text.encode('utf-8')
        deliveries=result.audit['design_revision_inputs']['deliveries']
        assert len(deliveries)==1 and deliveries[0]['provider_response_id']=='valid-revision'
        assert deliveries[0]['provider_request_count']==2 and deliveries[0]['understanding_verified'] is False
