"""Completed empty replies across actual role graphs; scripted provider only."""
import json,sys
from pathlib import Path
import pytest
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from bioalgo.provider import Provider,ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import text_response,tool_response,provider_for
from test_planner_submission import plan
from test_denovo_campaign import design,literature
from test_experiment_manager import proposal
from test_c17_visualization_correction import packet,narrative

ROLES=['planner','researcher','developer','code_reviewer','performance_analyst','experiment_manager','literature_researcher','idea_generator','visualization_agent']
REPORT='Fixture evidence remains uncertain. No measured scientific result was produced.'
def setup(role):
    initial={};kwargs={};artifact='';tool='';args={}
    if role=='planner':artifact='plan.json';tool='submit_plan';args=plan()
    elif role=='researcher':artifact='evidence.md';tool='submit_evidence';args={'content':REPORT};kwargs={'evidence':{'source':'Frozen fixture evidence; no measured results.'}}
    elif role=='developer':
        artifact='candidate.py';tool='submit_candidate';args={}
        initial={'candidate.py':'value = 1\n','design.md':'Offline fixture only.'}
    elif role=='code_reviewer':
        artifact='review.json';tool='submit_review';args={'document':{'blockers':[],'recommendations':['Uncertain fixture only.']}}
        initial={'candidate.py':'value = 1\n','design.md':'Offline fixture only.','experiment.json':'{"parent_id":"base"}'}
    elif role=='performance_analyst':
        artifact='analysis.md';tool='submit_analysis';args={'content':REPORT}
        initial={'candidate.py':'value = 1\n','design.md':'Offline fixture only.'}
    elif role=='experiment_manager':
        artifact='experiment.json';tool='submit_experiment';args=proposal()
        initial={'archive.json':'[{"id":"base","correctness":"passed"}]'}
    elif role in ['literature_researcher','idea_generator']:
        artifact='literature-review.json' if role=='literature_researcher' else 'design-proposal.json'
        tool='submit_literature' if role=='literature_researcher' else 'submit_ideas'
        args={'content':json.dumps(literature() if role=='literature_researcher' else design())}
        initial={'sources/index.json':json.dumps({'sources':['PMID:1','PMID:2','PMID:3']})}
        if role=='idea_generator':initial['literature-review.json']=json.dumps(literature())
    else:
        artifact='visualization.md';tool='submit_visualization'
        args={'content':narrative('[[case:case-7]]: {{evidence:/coverage_summary/real_cases}}')}
        initial={'report_context.json':packet()}
    required=[artifact] if role!='developer' else ['candidate.py','design.md']
    return initial,required,tool,args,kwargs

def provider(tmp_path,monkeypatch,unrestricted):
    monkeypatch.setenv('LLM_API_KEY','fixture-key')
    p=Provider(tmp_path/'requests.jsonl',max_retries=0,unrestricted=unrestricted)
    if unrestricted:p.engineering_limits={'mode':'unrestricted','context_target_characters':120000,'context_hard_characters':None}
    return p

def empty_response(kind):
    if kind=='empty_output':return {'status':'completed','id':'empty-completed-response','model':'fixture','output':[],'usage':{'total_tokens':5}}
    return text_response('' if kind=='empty_text' else ' \n\t ' if kind=='whitespace' else '{"final":""}')

@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('unrestricted',[False,True])
@pytest.mark.parametrize('kind',['empty_output','empty_text','whitespace','empty_final'])
def test_completed_empty_response_is_corrected_before_acceptance(tmp_path,monkeypatch,role,backend,unrestricted,kind):
    p=provider(tmp_path,monkeypatch,unrestricted);initial,required,tool,args,kwargs=setup(role);calls=[]
    def transport(payload):
        calls.append(payload)
        assert len(calls)<=2
        assert not list((tmp_path/'workers').rglob('worker_result.json'))
        if len(calls)==1:return empty_response(kind)
        return tool_response(backend,tool,args,'accepted')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget(role,max_requests=None if unrestricted else 8,timeout_seconds=None if unrestricted else 120,unrestricted=unrestricted):
        budget=p.role_budget_snapshot()['id']
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run(role,'Use frozen evidence and submit the required artifact.',tmp_path/'workers',
            required_artifacts=required,initial_files=initial,**kwargs)
        assert p.role_budget_snapshot()['id']==budget
    assert p.request_count==2
    assert not p.summary()['unknown_completion']
    for name in required:assert (Path(result.workspace)/name).read_text().strip()
    for name,text in initial.items():assert (Path(result.workspace)/name).read_text()==text
    assert len(list((tmp_path/'workers').glob('session_*')))==1


from bioalgo.provider import CompletedEmptyResponseError,parse_response

@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('backend',['native','json_action'])
def test_repeated_empty_output_exhausts_original_role_budget(tmp_path,monkeypatch,role,backend):
    p=provider(tmp_path,monkeypatch,False);initial,required,tool,args,kwargs=setup(role)
    monkeypatch.setattr(p,'_transport',lambda _:empty_response('empty_output'))
    with p.role_budget(role,max_requests=3,timeout_seconds=120):
        budget=p.role_budget_snapshot()['id']
        with pytest.raises(ProviderError) as caught:
            DeepAgentsWorker(p,backend,explicit_submission=True).run(role,'Submit from frozen evidence.',tmp_path/'workers',
                required_artifacts=required,initial_files=initial,**kwargs)
        assert caught.value.category=='role_request_limit'
        assert p.request_count==3 and p.role_budget_snapshot()['id']==budget
    assert not list((tmp_path/'workers').rglob('worker_result.json'))
    starts=[x for x in p.records if x['event']=='request_start']
    assert len(starts)==3 and all(x['role_budget']['id']==budget for x in starts)
    ends=[x for x in p.records if x['event']=='request_end']
    assert len(ends)==3 and all(x['completion']=='received' for x in ends)
    assert not p.summary()['unknown_completion']
    assert not [x for x in p.records if x['event']=='retry_scheduled']

@pytest.mark.parametrize('backend,kind',[
    ('native','empty_text'),('native','whitespace'),
    ('json_action','empty_text'),('json_action','whitespace'),('json_action','empty_final')])
def test_repeated_empty_research_uses_original_budget(tmp_path,monkeypatch,backend,kind):
    p=provider(tmp_path,monkeypatch,False);initial,required,tool,args,kwargs=setup('researcher')
    monkeypatch.setattr(p,'_transport',lambda _:empty_response(kind))
    with p.role_budget('researcher',max_requests=4,timeout_seconds=120):
        budget=p.role_budget_snapshot()['id']
        with pytest.raises(ProviderError) as caught:
            DeepAgentsWorker(p,backend,explicit_submission=True).run('researcher','Submit evidence.',tmp_path/'workers',
                required_artifacts=required,initial_files=initial,**kwargs)
        assert caught.value.category=='role_request_limit'
        assert p.request_count==4 and p.role_budget_snapshot()['id']==budget
    assert not list((tmp_path/'workers').rglob('evidence.md'))

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('explicit',[False,True])
def test_unscoped_empty_response_still_fails_without_retry(tmp_path,monkeypatch,backend,explicit):
    p=provider(tmp_path,monkeypatch,False)
    monkeypatch.setattr(p,'_transport',lambda _:empty_response('empty_output'))
    with pytest.raises(ProviderError) as caught:
        DeepAgentsWorker(p,backend,explicit_submission=explicit).run('planner','Submit the plan.',tmp_path/'workers',required_artifacts=['plan.json'])
    assert caught.value.category=='model_output' and isinstance(caught.value.original_exception,CompletedEmptyResponseError)
    assert p.request_count==1 and not list((tmp_path/'workers').rglob('plan.json'))

NONEMPTY_FAILURES=[
    {'status':'incomplete','output':[]},
    {'status':'failed','output':[]},
    {'status':'completed'},
    {'status':'completed','output':None},
    {'status':'completed','output':{}},
    {'status':'completed','output':[{'type':'unknown_output'}]},
    {'status':'completed','output':[{'type':'message','role':'assistant','content':[{'type':'refusal','refusal':'Refused fixture'}]}]},
    {'status':'completed','output':[{'type':'reasoning','summary':[]}]},
]

@pytest.mark.parametrize('data',NONEMPTY_FAILURES)
def test_typed_empty_signal_does_not_cover_other_envelopes(data):
    with pytest.raises(ValueError):CompletedEmptyResponseError(data)
    with pytest.raises(ProviderError) as caught:parse_response(data)
    assert not isinstance(caught.value,CompletedEmptyResponseError)

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('data',NONEMPTY_FAILURES)
def test_other_envelope_failures_are_not_retried_as_empty(tmp_path,monkeypatch,backend,data):
    p=provider(tmp_path,monkeypatch,False)
    monkeypatch.setattr(p,'_transport',lambda _:data)
    with p.role_budget('planner',max_requests=4,timeout_seconds=120):
        with pytest.raises(ProviderError) as caught:
            DeepAgentsWorker(p,backend,explicit_submission=True).run('planner','Submit.',tmp_path/'workers',required_artifacts=['plan.json'])
    assert p.request_count==1 and not isinstance(caught.value.original_exception,CompletedEmptyResponseError)
    assert not list((tmp_path/'workers').rglob('plan.json'))

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('category',['context_integrity','authentication','timeout','network'])
def test_transport_and_integrity_errors_do_not_enter_empty_recovery(tmp_path,monkeypatch,backend,category):
    p=provider(tmp_path,monkeypatch,False)
    def transport(payload):raise ProviderError(category,'Fixture transport or integrity failure')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('planner',max_requests=4,timeout_seconds=120):
        with pytest.raises(ProviderError) as caught:
            DeepAgentsWorker(p,backend,explicit_submission=True).run('planner','Submit.',tmp_path/'workers',required_artifacts=['plan.json'])
    assert caught.value.category==category and p.request_count==1
    assert not list((tmp_path/'workers').rglob('plan.json'))

@pytest.mark.parametrize('backend',['native','json_action'])
def test_completed_empty_identity_and_usage_retained_in_correction(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch,False);calls=[]
    def transport(payload):
        calls.append(payload)
        if len(calls)==1:return empty_response('empty_output')
        assert any(x.get('role')=='assistant' and x.get('content')=='Rejected completed response output:\n[]' for x in payload['input'])
        return tool_response(backend,'submit_plan',plan(),'final-plan')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('planner',max_requests=4,timeout_seconds=120):
        budget=p.role_budget_snapshot()['id']
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('planner','Submit.',tmp_path/'workers',required_artifacts=['plan.json'])
    corrections=[x for entry in result.audit['effective_model_bindings'] for x in entry.get('action_protocol_corrections',[])]
    assert len(corrections)==1
    item=corrections[0]
    assert item['reason']=='empty_completed_response' and item['response_id']=='empty-completed-response'
    assert item['role_budget_id']==budget and item['executed'] is False and item['accepted_artifact'] is False
    assert any(p.read_text()=='[]' for p in Path(result.workspace).glob('diagnostics/rejected-action/*.txt'))
    ends=[x for x in p.records if x['event']=='request_end']
    assert len(ends)==2 and all(x['completion']=='received' for x in ends)
    assert ends[0]['usage']['total_tokens']==5
    assert {x['request_id'] for x in ends}=={x['request_id'] for x in p.records if x['event']=='request_start'}
    assert len({x['logical_request_id'] for x in p.records if x['event']=='request_start'})==2

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('kind',['empty_output','empty_text','whitespace','empty_final'])
def test_history_enabled_research_recovers_empty_in_original_session(tmp_path,monkeypatch,backend,kind):
    p=provider(tmp_path,monkeypatch,False);initial,required,tool,args,kwargs=setup('researcher');calls=[]
    def transport(payload):
        calls.append(payload)
        return empty_response(kind) if len(calls)==1 else tool_response(backend,tool,args,'corrected')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('researcher',max_requests=6,timeout_seconds=120):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('researcher','Submit from frozen evidence.',tmp_path/'workers',
            required_artifacts=required,initial_files=initial,research_character_limit=1000,**kwargs)
    assert p.request_count==2 and (Path(result.workspace)/'evidence.md').read_text()==REPORT

from test_design_review_scope import run_fresh,review

@pytest.mark.parametrize('backend',['native','json_action'])
def test_fresh_review_context_survives_completed_empty_response(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch,True);calls=[]
    def transport(payload):
        calls.append(payload)
        return empty_response('empty_output') if len(calls)==1 else tool_response(backend,'submit_review',{'document':review()},'corrected')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('code_reviewer',max_requests=None,timeout_seconds=None,unrestricted=True):
        result=run_fresh(p,backend,tmp_path/'workers')
    assert p.request_count==2
    assert json.loads((Path(result.workspace)/'review.json').read_text())['blockers']==review()['blockers']

@pytest.mark.parametrize('backend',['native','json_action'])
def test_empty_after_developer_edit_does_not_replay_tool(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch,False);calls=[]
    def transport(payload):
        calls.append(payload);n=len(calls)
        if n==1:return tool_response(backend,'edit_file',{'file_path':'/candidate.py','old_string':'value = 1','new_string':'value = 2'},'edit-once')
        if n==2:return empty_response('empty_output')
        assert n==3 and 'value = 2' in json.dumps(payload)
        return tool_response(backend,'submit_candidate',{},'done')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',max_requests=8,timeout_seconds=120):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('developer','Edit and submit.',tmp_path/'workers',
            required_artifacts=['candidate.py','design.md'],initial_files={'candidate.py':'value = 1\n','design.md':'Offline fixture'})
    assert p.request_count==3 and (Path(result.workspace)/'candidate.py').read_text()=='value = 2\n'


@pytest.mark.parametrize('backend',['native','json_action'])
def test_rejected_action_full_raw_output_is_archived(tmp_path,monkeypatch,backend):
    p=provider_for(tmp_path,monkeypatch);calls=[];raw=[]
    def transport(payload):
        calls.append(payload)
        if len(calls)==1:
            response=tool_response(backend,'unknown_tool',{'content':'REJECTED_ACTION_ARCHIVE_MARKER'},'unknown')
            raw.append(json.dumps(response['output'],ensure_ascii=True) if backend=='native' else response['output'][0]['content'][0]['text'])
            return response
        return tool_response(backend,'submit_candidate',{},'valid')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',max_requests=5,timeout_seconds=120):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('developer','Submit the draft.',tmp_path/'workers',
            required_artifacts=['candidate.py','design.md'],initial_files={'candidate.py':'x = 1\n','design.md':'Fixture only.'})
    records=[x for entry in result.audit['effective_model_bindings'] for x in entry.get('action_protocol_corrections',[])]
    assert len(records)==1 and records[0]['rejected_response']['status']=='retained_complete'
    path=Path(result.workspace)/records[0]['rejected_response']['path']
    assert path.read_text()==raw[0]
    assert p.request_count==2 and records[0]['accepted_artifact'] is False


from bioalgo.submission_diagnostics import retain_rejected_submission

@pytest.mark.parametrize('kind',['sensitive','invalid_unicode'])
def test_action_diagnostics_preserve_existing_content_filters(tmp_path,monkeypatch,kind):
    content='diagnostic fixture' if kind=='sensitive' else chr(0xd800)
    if kind=='sensitive':
        import bioalgo.submission_diagnostics as module
        monkeypatch.setattr(module,'redact',lambda _: '[REDACTED]')
    record=retain_rejected_submission(tmp_path,content,group='rejected-action')
    assert record['status']==('not_saved_sensitive_content' if kind=='sensitive' else 'not_saved_invalid_utf8')
    assert record['accepted_artifact'] is False
    assert not list(tmp_path.rglob('*.txt'))

def test_action_diagnostic_identity_conflict_is_not_overwritten(tmp_path):
    record=retain_rejected_submission(tmp_path,'original',group='rejected-action')
    path=tmp_path/record['path'];assert path.read_text()=='original'
    assert retain_rejected_submission(tmp_path,'original',group='rejected-action')==record
    path.write_text('changed')
    with pytest.raises(ValueError,match='identity conflict'):retain_rejected_submission(tmp_path,'original',group='rejected-action')
    assert path.read_text()=='changed'
    with pytest.raises(ValueError,match='Unknown submission diagnostic group'):
        retain_rejected_submission(tmp_path,'original',group='unknown')
