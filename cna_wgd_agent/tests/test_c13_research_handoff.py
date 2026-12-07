"""C13 complete research delivery under unchanged task/evidence/provider limits."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import socket
import pytest
from bioalgo.provider import ProviderError
from bioalgo.research_handoff import direct_handoff, make_handoff, ResearchHandoffContext, DIRECT_FRAMING
from bioalgo.research_handoff_segments import OPEN, CLOSE, NOTE, _packet
from bioalgo.worker_context import request_characters
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response
from test_planning_evidence import evidence, arguments

FIXTURE = Path(__file__).parent/'fixtures/research_handoff_c13'

@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def denied(*args, **kwargs): raise AssertionError('Offline test opened a network socket')
    monkeypatch.setattr(socket.socket, 'connect', denied)
    monkeypatch.setattr(socket, 'create_connection', denied)


def context():
    raw=(FIXTURE/'context.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==json.loads((FIXTURE/'manifest.json').read_text())['context_sha256']
    return json.loads(raw)


def unpack(text):
    pos=text.index(OPEN)+len(OPEN)
    data,n=json.JSONDecoder().raw_decode(text[pos:])
    assert text[pos+n:pos+n+len(CLOSE)]==CLOSE
    return data


def all_contents(prompt,evidence):
    rows=[item for value in (prompt,evidence) for item in unpack(value)['segments']]
    return {name:''.join(x['content'] for x in sorted(rows,key=lambda x:x['start']) if x['name']==name)
        for name in ('research_synthesis','frozen_diagnosis')}


def test_actual_c13_revision_preserves_every_character_and_has_room_for_feedback():
    f=context();brief=deepcopy(f['handoff'])
    assert len(f['revision_prompt'])==27116
    task,evidence=direct_handoff(f['revision_prompt'],brief)
    assert task.startswith(f['revision_prompt']) and len(task)<=40000 and len(evidence)<=24000
    assert all_contents(task,evidence)=={'research_synthesis':brief['research'],'frozen_diagnosis':brief['lessons']}
    assert brief==f['handoff']
    checker=ResearchHandoffContext(brief,'experiment_manager',task,evidence)
    assert checker.segment_manifest['format']=='bioalgo_research_segments_v1'
    assert checker.summary()['deliveries']==[]


@pytest.mark.parametrize('mutation',['content','hash','missing','duplicate','gap','overlap','boolean_offset','document_identity','framing','channel','extra_field'])
def test_segment_integrity_failure_precedes_model_request(mutation):
    f=context();task,evidence=direct_handoff(f['revision_prompt'],f['handoff'])
    data=unpack(evidence);item=data['segments'][0]
    if mutation=='content':item['content']='X'+item['content'][1:];item['sha256']=hashlib.sha256(item['content'].encode()).hexdigest()
    elif mutation=='hash':item['sha256']='0'*64
    elif mutation=='missing':data['segments'].pop(0)
    elif mutation=='duplicate':data['segments'].append(deepcopy(item))
    elif mutation in ('gap','overlap'):item['start']+=1 if mutation=='gap' else -1
    elif mutation=='boolean_offset':item['start']=True
    elif mutation=='document_identity':data['documents'][0]['sha256']='0'*64
    elif mutation=='framing':task=task.replace(NOTE,'',1)
    elif mutation=='channel':data['channel']='task'
    else:data['unexpected']=True
    evidence=OPEN+json.dumps(data,ensure_ascii=False,separators=(',',':'))+CLOSE
    with pytest.raises(ProviderError,match='differs'):
        ResearchHandoffContext(f['handoff'],'experiment_manager',task,evidence)


@pytest.mark.parametrize('change',['task','evidence','separate_messages','tool_substitute'])
def test_every_actual_request_must_keep_both_original_channels(change):
    f=context();task,evidence=direct_handoff(f['revision_prompt'],f['handoff'])
    checker=ResearchHandoffContext(f['handoff'],'experiment_manager',task,evidence)
    messages=[{'role':'user','content':task+'\n'+evidence}]
    if change=='task':messages[0]['content']=task[:-10]+evidence
    elif change=='evidence':messages[0]['content']=task+evidence[:-1]
    elif change=='separate_messages':messages=[{'role':'user','content':task},{'role':'user','content':evidence}]
    else:messages=[{'role':'user','content':task},{'role':'user','content':'Tool result for read_file: '+evidence}]
    with pytest.raises(ProviderError,match='absent'):checker.before_request(messages)


@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('role',['experiment_manager','performance_analyst'])
def test_complete_segments_reach_every_worker_request_without_budget_refill(tmp_path,monkeypatch,evidence,backend,role):
    f=context();task,brief=direct_handoff(f['revision_prompt'],f['handoff'])
    files,archive,registry=evidence
    initial={**files,'archive.json':json.dumps(archive)} if role=='experiment_manager' else {'feedback.json':'{}'}
    artifacts=['experiment.json','experiment-evidence.json'] if role=='experiment_manager' else ['analysis.md']
    provider=provider_for(tmp_path,monkeypatch,request_limit=None);provider.max_input_characters=180000;calls=[]
    def transport(payload):
        calls.append(deepcopy(payload))
        assert request_characters(payload['input'],payload['instructions'],payload.get('tools'))<=180000
        users=[x['content'] for x in payload['input'] if x.get('role')=='user' and isinstance(x.get('content'),str) and not x['content'].startswith('Tool result for ')]
        message=next(x for x in users if task in x and brief in x)
        assert message.count(OPEN)==2 and message.count(DIRECT_FRAMING)==1
        assert all_contents(task,brief)=={'research_synthesis':f['handoff']['research'],'frozen_diagnosis':f['handoff']['lessons']}
        if len(calls)==1:return tool_response(backend,'read_file',{'file_path':'/archive.json' if role=='experiment_manager' else '/feedback.json','offset':0,'limit':10},'read')
        assert len(calls)==2
        name,args=('submit_experiment',arguments(registry)) if role=='experiment_manager' else ('submit_analysis',{'content':'Mock transport test only.'})
        return tool_response(backend,name,args,'submitted')
    monkeypatch.setattr(provider,'_transport',transport)
    with provider.role_budget(role,max_requests=4,timeout_seconds=60):
        result=DeepAgentsWorker(provider,backend,explicit_submission=True).run(role,task,tmp_path/'workers',evidence=brief,initial_files=initial,required_artifacts=artifacts,research_handoff=f['handoff'])
    audit=result.audit['research_handoff'];assert len(calls)==len(audit['deliveries'])==2
    for delivery in audit['deliveries']:
        assert delivery['status']=='delivered_complete' and delivery['understanding_verified'] is False
        assert delivery['packets'] is None and delivery['segment_manifest']==audit['segment_manifest']
    starts=[r for r in provider.records if r['event']=='request_start']
    assert len({r['role_budget']['id'] for r in starts})==1 and all(r['role_budget']['max_requests']==4 for r in starts)


@pytest.mark.parametrize('text',['RNA\n\t"\\界🧬'*1000,'\x01'*1000+'Ω'*10000],ids=['unicode_escaping','control_escaping'])
def test_json_escaping_unicode_and_offsets_preserve_original_documents(text):
    brief=make_handoff(text,'diagnosis\n"界'*1300)
    task,evidence=direct_handoff('T'*26000,brief)
    assert len(task)<=40000 and len(evidence)<=24000
    checker=ResearchHandoffContext(brief,'experiment_manager',task,evidence)
    if checker.segment_manifest is not None:assert all_contents(task,evidence)=={'research_synthesis':text,'frozen_diagnosis':brief['lessons']}
    checker.before_request([{'role':'user','content':task+evidence}])


def test_genuine_combined_capacity_exhaustion_still_refuses():
    f=context()
    with pytest.raises(ProviderError) as error:direct_handoff('T'*39000,f['handoff'])
    assert error.value.category=='context_budget'


def test_whole_provider_guard_still_applies_before_transport(tmp_path,monkeypatch,evidence):
    f=context();task,brief=direct_handoff(f['revision_prompt'],f['handoff']);files,archive,_=evidence
    provider=provider_for(tmp_path,monkeypatch,request_limit=None);provider.max_input_characters=50000
    monkeypatch.setattr(provider,'_transport',lambda _:pytest.fail('oversized request sent'))
    with pytest.raises(ProviderError) as error:
        DeepAgentsWorker(provider,'json_action',explicit_submission=True).run('experiment_manager',task,tmp_path/'workers',evidence=brief,initial_files={**files,'archive.json':json.dumps(archive)},required_artifacts=['experiment.json','experiment-evidence.json'],research_handoff=f['handoff'])
    assert error.value.category=='context_budget' and provider.request_count==0


from test_copykat_campaign_flow import framework

def test_controller_repackages_outer_retry_with_same_budget_and_complete_c13_documents(framework, monkeypatch):
    from contextlib import contextmanager
    from bioalgo import copykat_campaign as campaign
    f = context()
    root, config, roles, _ = framework
    Path(root, 'lessons.md').write_text(f['handoff']['lessons'])
    config.update(lessons_file='lessons.md', max_rounds=1, research_synthesis_character_limit=14000)
    monkeypatch.setattr(campaign, 'manager_request_prompt', lambda *a, **k: f['revision_prompt'])
    original_factory = campaign.provider_for
    active, budgets, calls = [], [], []
    @contextmanager
    def role_budget(role, **limits):
        marker = object()
        budgets.append((role, limits, marker))
        active.append(marker)
        try:
            yield
        finally:
            assert active.pop() is marker
    def factory(*args):
        provider = original_factory(*args)
        provider.role_budget = role_budget
        return provider
    monkeypatch.setattr(campaign, 'provider_for', factory)
    original = campaign.DeepAgentsWorker.run
    def scripted(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        if role == 'experiment_manager':
            evidence = kwargs['evidence']
            checker = ResearchHandoffContext(kwargs['research_handoff'], role, prompt, evidence)
            assert checker.segment_manifest is not None
            assert len(prompt) <= 40000 and len(evidence) <= 24000
            assert all_contents(prompt, evidence) == {
                'research_synthesis': f['handoff']['research'], 'frozen_diagnosis': f['handoff']['lessons']}
            calls.append((prompt, evidence, active[-1]))
            if len(calls) == 1:
                raise ProviderError('model_output', 'Rejected fixture draft. ' + 'x' * 3100)
            raise ProviderError('role_request_limit', 'Fixture terminal stop after observing the bounded retry')
        result = original(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
        if role == 'researcher':
            path = Path(result.workspace, 'evidence.md')
            path.write_text(f['handoff']['research'])
            result.artifacts[0]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', scripted)
    result = campaign.run_campaign(root, config, 'c13-context-outer-retry')
    # A manager role limit consumes the existing round and returns unqualified.
    assert result['status'] == 'not_qualified' and result['attempted_rounds'] == 1, result
    assert len(calls) == 2 and calls[0][2] is calls[1][2]
    assert calls[0][1] != calls[1][1]  # The complete channels were repartitioned.
    assert 'Previous submission was rejected:' in calls[1][0]
    assert len(calls[0][0]) + 3000 > 40000  # Appending to the first layout would fail.
    assert len([b for b in budgets if b[0] == 'experiment_manager']) == 1
