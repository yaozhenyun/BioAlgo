"""Cache wire contracts and real worker graphs; model transport is scripted."""
import copy
import hashlib
import json
from pathlib import Path
import sys
from urllib.error import URLError

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, '/opt/bioalgo/cna_wgd_agent/tests')
from bioalgo.provider import Provider, ProviderError, PromptCacheSession, prompt_cache_usage
from bioalgo.workers import DeepAgentsWorker
from bioalgo.campaign_limits import campaign_limits
from test_analysis_submission import tool_response, text_response
from test_efficient_rounds import EFFICIENT, inputs_for


def provider(tmp_path, monkeypatch, **kwargs):
    monkeypatch.setenv('LLM_API_KEY', 'offline-key')
    monkeypatch.setenv('LLM_BASE_URL', 'https://api.openai.com/v1')
    monkeypatch.setenv('LLM_MODEL', 'gpt-6.1-sol')
    return Provider(tmp_path/'cache-requests.jsonl', prompt_cache=True, max_retries=0, **kwargs)


def returned(text='OK', idx=1):
    result = text_response(text)
    result['id'] = 'resp_fixture_' + str(idx)
    result['usage'] = {'input_tokens':100, 'input_tokens_details':{'cached_tokens':80, 'cache_write_tokens':20}}
    return result


def unmark(items):
    items = copy.deepcopy(items)
    for item in items:
        field = 'output' if item.get('type') == 'function_call_output' else 'content'
        value = item.get(field)
        if isinstance(value, list):
            for block in value:
                block.pop('prompt_cache_breakpoint', None)
            if len(value) == 1 and value[0].get('type') == 'input_text':
                item[field] = value[0]['text']
    return items


def header(payload):
    return payload['input'][0]['content'][0]['text']


def tail(payload):
    return payload['input'][-1]['content']


def permitted(payload):
    s = tail(payload)
    return set(json.JSONDecoder().raw_decode(s.split('available for this request: ',1)[1])[0])


def test_exact_history_preserved_and_previous_boundary_is_looked_up(tmp_path, monkeypatch):
    p = provider(tmp_path, monkeypatch)
    session = PromptCacheSession(p, 'developer')
    history = [{'role':'user','content':'TASK'}, {'type':'function_call','name':'read','call_id':'call_1','arguments':'{}'},
               {'type':'function_call_output','call_id':'call_1','output':'EVIDENCE'}]
    original = copy.deepcopy(history)
    payload = {'model':p.model, 'instructions':'FIXED', 'input':history, 'tools':[{'name':'read'}]}
    first, a = session.layout(payload, 'budget 5', role='developer')
    assert history == original and unmark(first['input'][1:-1]) == history
    assert first['input'][-1] == {'role':'developer','content':'budget 5'}
    session.observe(returned())
    history += [{'role':'assistant','content':'READ_NEXT'}, {'role':'user','content':'NEW_RESULT'}]
    second, b = session.layout(payload, 'budget 4', role='developer')
    assert b['previous_history_boundary_preserved']
    assert b['history_boundary_indices'] == [0,2,4] and b['breakpoints'] == 4
    assert second['input'][:4] == first['input'][:4]
    assert second['prompt_cache_options']['comparison_response_id'] == 'resp_fixture_1'
    assert unmark(second['input'][1:-1]) == history
    session.observe(returned(idx=2))
    payload['input'] = [{'role':'user','content':'ARCHIVED'}]
    _, c = session.layout(payload, 'budget 3', role='developer')
    assert not c['previous_history_boundary_preserved']
    assert c['breakpoints'] <= 4


@pytest.mark.parametrize('status', ['failed','incomplete',None])
def test_failed_responses_do_not_replace_comparison_baseline(tmp_path,monkeypatch,status):
    p=provider(tmp_path,monkeypatch);s=PromptCacheSession(p,'developer')
    payload={'model':p.model,'input':'task','instructions':'fixed'}
    s.layout(payload,'first',role='developer');s.observe(returned())
    s.layout({**payload,'input':'changed'},'next',role='developer')
    s.observe({'status':status,'id':'resp_dont_use'})
    assert s.previous_response_id=='resp_fixture_1'
    assert s.previous_boundary==(0,s.digest([{'role':'user','content':'task'}]))


def test_safe_diagnostics_never_record_remote_text(tmp_path,monkeypatch):
    p=provider(tmp_path,monkeypatch);s=PromptCacheSession(p,'developer')
    data=returned();data['prompt_cache_diagnostics']={
        'type':'cache_miss','reason':'tools_changed','comparison_reusable_tokens':123,
        'cache_missed_tokens':-1,'message':'SECRET_PROMPT'}
    assert s.observe(data)=={'type':'cache_miss','reason':'tools_changed','comparison_reusable_tokens':123}
    data['prompt_cache_diagnostics']={'type':'SECRET_PROMPT','reason':'SECRET_PROMPT'}
    assert s.observe(data)=={'type':'other','reason':'other'}


def test_callback_changes_only_tail_on_physical_retry_and_budget_is_charged(tmp_path,monkeypatch):
    p=provider(tmp_path,monkeypatch,request_limit=2);p.max_retries=1
    s=PromptCacheSession(p,'researcher');calls=[]
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        if len(calls)==1:raise URLError('offline disconnect')
        return returned()
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('researcher',max_requests=2,timeout_seconds=60):
        p.request([{'role':'user','content':'task'}],instructions='fixed',role='researcher',
                  prompt_cache_session=s,request_tail_instructions='controller',
                  request_instruction_prefix=lambda budget:'remaining='+str(2-budget['requests'])+'\n')
    assert p.request_count==len(calls)==2
    assert calls[0]['input'][:-1]==calls[1]['input'][:-1]
    assert tail(calls[0])=='remaining=2\ncontroller' and tail(calls[1])=='remaining=1\ncontroller'
    assert 'comparison_response_id' not in calls[1]['prompt_cache_options']


def test_cache_tail_is_counted_before_any_request_is_sent(tmp_path,monkeypatch):
    p=provider(tmp_path,monkeypatch,max_input_characters=32000)
    s=PromptCacheSession(p,'developer')
    monkeypatch.setattr(p,'_transport',lambda _:pytest.fail('must not send'))
    with pytest.raises(ProviderError) as e:
        p.request('small',instructions='fixed',role='developer',prompt_cache_session=s,
                  request_tail_instructions='x'*33000)
    assert e.value.category=='context_budget' and p.request_count==0


def test_session_cannot_cross_provider_or_role(tmp_path,monkeypatch):
    p=provider(tmp_path,monkeypatch);s=PromptCacheSession(p,'developer')
    monkeypatch.setattr(p,'_transport',lambda _:pytest.fail('must not send'))
    with pytest.raises(ValueError):
        p.request('task',role='researcher',prompt_cache_session=s)
    q=provider(tmp_path,monkeypatch)
    with pytest.raises(ValueError):
        q.request('task',role='developer',prompt_cache_session=s)
    assert p.request_count==q.request_count==0


def test_images_and_call_identity_are_preserved(tmp_path,monkeypatch):
    p=provider(tmp_path,monkeypatch);s=PromptCacheSession(p,'performance_analyst')
    items=[{'role':'user','content':[{'type':'input_text','text':'evidence'},
        {'type':'input_image','image_url':'data:image/png;base64,EXACT','detail':'high'}]},
        {'type':'function_call','call_id':'EXACT_ID','name':'read','arguments':'{"x":1}'},
        {'type':'function_call_output','call_id':'EXACT_ID','output':'EXACT_OUTPUT'}]
    before=copy.deepcopy(items)
    wire,_=s.layout({'model':p.model,'instructions':'fixed','input':items},'dynamic',role='performance_analyst')
    assert items==before
    assert wire['input'][1]['content'][1]==before[0]['content'][1]
    assert wire['input'][2]==before[1]
    assert wire['input'][3]['call_id']=='EXACT_ID'
    assert wire['input'][3]['output'][0]['text']=='EXACT_OUTPUT'


@pytest.mark.parametrize('backend',['native','json_action'])
def test_real_worker_keeps_header_and_schemas_when_discovery_is_disabled(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch,unrestricted=True,max_input_characters=None)
    p.engineering_limits=EFFICIENT;p.generation_timeout=None;p.max_output_tokens=None
    tool,artifacts,args,initial,prompt=inputs_for('experiment_manager');calls=[]
    def transport(payload):
        calls.append(copy.deepcopy(payload));n=len(calls)
        assert 'instructions' not in payload
        assert 'controller_initial_evidence_packet_v1' in json.dumps(payload['input'])
        if n>1:
            assert header(payload)==header(calls[0])
            assert payload.get('tools')==calls[0].get('tools')
            assert payload['prompt_cache_options']['comparison_response_id']=='resp_graph_'+str(n-1)
        if n<=2:
            action=('read_batch',{'requests':[{'path':'archive.json'}]})
        elif n==3:
            assert 'ls' not in permitted(payload)
            # Return a forbidden registered tool deliberately. It must not execute.
            action=('ls',{'path':'/'})
        else:
            assert n==4 and 'unavailable' in json.dumps(payload['input'])
            action=(tool,args)
        result=tool_response(backend,*action,str(n));result['id']='resp_graph_'+str(n)
        return result
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('experiment_manager',**campaign_limits({'engineering_limits':EFFICIENT})['role_budgets']['experiment_manager']):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run(
            'experiment_manager',prompt,tmp_path/'work',required_artifacts=artifacts,initial_files=initial)
    assert len(calls)==p.request_count==4
    assert (Path(result.workspace)/artifacts[0]).is_file()
    assert 'ls' in permitted(calls[0]) and 'ls' not in permitted(calls[-1])
    if backend=='native':
        assert 'ls' in {x['name'] for x in calls[-1]['tools']}
        assert 'ls' not in {x['name'] for x in calls[2]['tool_choice']['tools']}
        assert calls[-1]['tool_choice'] == {'type':'function','name':tool}
    bindings=result.audit['effective_model_bindings']
    corrections=[x for entry in bindings for x in entry.get('action_protocol_corrections',[])]
    assert any(x['reason']=='unavailable_tool' and x['executed'] is False for x in corrections)
    assert not any(x.get('name')=='ls' for entry in bindings for x in entry.get('tool_results',[]))


@pytest.mark.parametrize('backend',['native','json_action'])
def test_review_correction_and_submission_reserve_do_not_rewrite_header(tmp_path,monkeypatch,backend):
    p=provider(tmp_path,monkeypatch);calls=[];source='def f():\n    return 1\n'
    def transport(payload):
        calls.append(copy.deepcopy(payload));n=len(calls)
        if n>1:assert header(payload)==header(calls[0]) and payload.get('tools')==calls[0].get('tools')
        if n==1:action=('read_file',{'file_path':'/candidate.py'})
        else:
            assert permitted(payload)=={'submit_review'}
            if n==3:
                assert 'REVIEW CORRECTION REQUIRED' in tail(payload)
                assert 'REVIEW CORRECTION REQUIRED' not in header(payload)
            content={'blockers':[],'recommendations':[]}
            if n==2:content['verdict']='undeclared'
            action=('submit_review',{'content':json.dumps(content)})
        result=tool_response(backend,*action,str(n));result['id']='resp_review_'+str(n)
        return result
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('code_reviewer',max_requests=4,timeout_seconds=60):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run(
            'code_reviewer','Submit full review.',tmp_path/'work',required_artifacts=['review.json'],
            initial_files={'candidate.py':source},synthetic_probe_image='sha256:'+'a'*64)
    assert p.request_count==3 and (Path(result.workspace)/'review.json').is_file()
    assert (Path(result.workspace)/'candidate.py').read_text()==source


def test_usage_uses_returned_counts_and_distinguishes_missing(tmp_path,monkeypatch):
    rows=[{'event':'request_end','usage':returned()['usage']},
          {'event':'request_end','usage':None}]
    result=prompt_cache_usage(rows)
    assert result['token_hit_rate']==.8
    assert result['input_tokens']==100 and result['requests_without_usage']==1


def test_partial_usage_keeps_actual_input_and_cache_read_counts():
    rows=[{'event':'request_end','usage':{'input_tokens':100,'input_tokens_details':{'cached_tokens':80}}},
          {'event':'request_end','usage':{'input_tokens':50}},
          {'event':'request_end','usage':None}]
    result=prompt_cache_usage(rows)
    assert result['input_tokens']==150 and result['cached_tokens']==80
    assert result['cache_write_tokens'] is None
    assert result['token_hit_rate']==.8 and result['hit_rate_input_tokens']==100
    assert result['requests_without_usage']==1 and result['requests_with_usage']==2

@pytest.mark.parametrize('url',['https://example.invalid/v1','http://127.0.0.1:1/v1'])
def test_opt_in_does_not_send_openai_extensions_to_other_endpoints(tmp_path,monkeypatch,url):
    monkeypatch.setenv('LLM_BASE_URL',url)
    p=Provider(prompt_cache=True)
    assert not p.prompt_cache_enabled
    with pytest.raises(ValueError):PromptCacheSession(p,'developer')
