
"""Replay real failed materials through bound workers; no model or scientific run."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, '/opt/bioalgo/cna_wgd_agent/tests')
from test_efficient_rounds import efficient_provider, EFFICIENT
from test_analysis_submission import tool_response, bound_tools
from bioalgo.workers import DeepAgentsWorker
from bioalgo.campaign_limits import campaign_limits
from bioalgo.engineering_limits import scope
from bioalgo.design_submission import make_design_submission
from bioalgo.research_workflow import validate_combined

FIXTURE = Path(__file__).parents[1] / 'evidence/handoff-replay.json'

def fixture():
    return json.loads(FIXTURE.read_text())

def repaired(document):
    result = copy.deepcopy(document)
    reviewed = {s['source_id'] for s in result['literature_review']['sources']}
    # Offline scripted edit only, never a deployed algorithm or claimed source fact.
    for row in result['alternatives']:
        row['source_ids'] = sorted(reviewed)[:1]
    return result

@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('round_id', ['round-001', 'round-002'])
def test_real_parent_long_plan_survives_eviction_and_third_read(tmp_path, monkeypatch, backend, round_id):
    data = fixture()['parent'][round_id]
    initial = data['initial']
    plan = initial['experiment.json']
    change = json.loads(plan)['change']
    provider = efficient_provider(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        names = bound_tools(payload, backend)
        # Parse required pinned packet from the actual provider request.
        task = next(m['content'] for m in payload['input']
                    if isinstance(m.get('content'), str) and '<controller_required_experiment>' in m['content'])
        packet = json.loads(task.split('<controller_required_experiment>\n', 1)[1].split('\n</controller_required_experiment>', 1)[0])
        assert packet['content'] == plan and packet['sha256'] == hashlib.sha256(plan.encode()).hexdigest()
        if len(calls) <= 3:
            assert {'read_batch', 'read_json', 'read_file'} <= names
            if len(calls) == 3:
                assert not {'ls', 'glob', 'grep', 'knowledge_search', 'probe_source'} & names
                assert '_bioalgo_history_reference' in json.dumps(payload['input'])
            return tool_response(backend, 'read_batch', {'requests': [
                {'path': 'experiment.json', 'pointer': '/change', 'cursor': (len(calls)-1)*8192, 'limit': 8192}
            ]}, 'read-' + str(len(calls)))
        # Actual last read result must contain the tail (not merely a cached file).
        serialized = json.dumps(payload['input'], ensure_ascii=False)
        assert change[16384:16464] in serialized.replace('\\n', '\n').replace('\\"', '"')
        return tool_response(backend, 'submit_candidate', {
            'candidate_edits': [{'old_string': initial['candidate.py'],
                                 'new_string': initial['candidate.py'] + '\n# offline replay only\n'}],
            'design_content': 'Offline transport replay; does not implement or measure this scientific proposal.'
        }, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('developer', **campaign_limits({'engineering_limits': EFFICIENT})['role_budgets']['developer']):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'developer', 'Replay exact input delivery and bounded recovery.', tmp_path/'work',
            required_artifacts=['candidate.py', 'design.md'], initial_files=initial)
    assert provider.request_count == 4
    assert any(x.get('routed_tool_results', 0) for a in result.audit['effective_model_bindings'] for x in a.get('context_transport', []))
    assert (Path(result.workspace)/'candidate.py').is_file()

@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_real_combined_rejection_corrects_in_same_worker_without_losing_synthesis(tmp_path, monkeypatch, backend):
    data = fixture()['denovo']
    original = data['first']
    corrected = repaired(original)
    contract = data['contract']
    provider = efficient_provider(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            args = {'document': original} if backend == 'json_action' else {'content': json.dumps(original)}
            return tool_response(backend, 'submit_ideas', args, 'bad')
        assert 'Design alternatives cite sources absent from their integrated review' in json.dumps(payload['input'])
        assert not list((tmp_path/'work').rglob('design-proposal.json'))
        if backend == 'json_action':
            draft = next((tmp_path/'work').rglob('rejected-design/*.json'))
            args = {'base_sha256': draft.stem, 'edits': [
                {'path': '/alternatives/'+str(i)+'/source_ids', 'value': row['source_ids']}
                for i, row in enumerate(corrected['alternatives'])]}
        else:
            args = {'content': json.dumps(corrected)}
        return tool_response(backend, 'submit_ideas', args, 'fixed')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('idea_generator', **campaign_limits({'engineering_limits': EFFICIENT})['role_budgets']['idea_generator']):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'idea_generator', 'Correct the complete combined design using exact frozen sources.', tmp_path/'work',
            required_artifacts=['design-proposal.json'], initial_files=data['initial'], design_validation=contract)
    saved = json.loads((Path(result.workspace)/'design-proposal.json').read_text())
    assert saved == corrected
    assert saved['literature_review'] == original['literature_review']
    assert saved['specification'] == original['specification']
    validate_combined(saved, set(contract['source_ids']))
    assert len(list((tmp_path/'work').glob('session_*'))) == 1
    assert provider.request_count == 2

def test_real_failures_remain_rejected_by_unchanged_scientific_validator():
    data = fixture()['denovo']
    with pytest.raises(ValueError, match='absent from their integrated review'):
        validate_combined(data['first'], set(data['contract']['source_ids']))
    with pytest.raises(ValueError, match='synthesis'):
        validate_combined(data['second'], set(data['contract']['source_ids']))

def make_checked(tmp_path, data):
    audit = [{}]
    tool = make_design_submission('idea_generator', tmp_path, [], audit,
        structured_document=True, validation_contract=data['contract'])
    return tool, audit

@pytest.mark.parametrize('defect', ['blank_synthesis', 'unknown_source', 'wrong_hash', 'overlap', 'tampered_base'])
def test_bad_repair_cannot_save_or_erase_the_registered_base(tmp_path, defect):
    data = fixture()['denovo']
    with scope(EFFICIENT):
        tool, audit = make_checked(tmp_path, data)
        rejection = json.loads(tool.invoke({'document': data['first']}))
        assert rejection['accepted'] is False
        digest = rejection['repair_base_sha256']
        path = tmp_path/rejection['rejected_draft_path']
        before = path.read_bytes()
        edits = [{'path': '/literature_review/synthesis', 'value': ''}]
        if defect == 'unknown_source':
            edits = [{'path':'/alternatives/0/source_ids', 'value':['NOT_FROZEN']}]
        elif defect == 'overlap':
            edits = [{'path':'/alternatives/0', 'value':data['first']['alternatives'][0]},
                     {'path':'/alternatives/0/source_ids', 'value':['NOT_FROZEN']}]
        elif defect == 'wrong_hash':
            digest = '0'*64
        elif defect == 'tampered_base':
            path.write_text('{}')
            with pytest.raises(RuntimeError, match='integrity'):
                tool.invoke({'base_sha256': digest, 'edits': edits})
            assert not (tmp_path/'design-proposal.json').exists()
            return
        answer = json.loads(tool.invoke({'base_sha256': digest, 'edits': edits}))
        assert answer['accepted'] is False
        assert not (tmp_path/'design-proposal.json').exists()
        assert path.read_bytes() == before
        # Recover against the original exact base after the rejected repair.
        corrected = repaired(data['first'])
        result = tool.invoke({'base_sha256': rejection['repair_base_sha256'], 'edits':[
            {'path':'/alternatives/'+str(i)+'/source_ids','value':row['source_ids']}
            for i,row in enumerate(corrected['alternatives'])]})
        assert (tmp_path/'design-proposal.json').exists()
        assert json.loads((tmp_path/'design-proposal.json').read_text()) == corrected

def test_combined_schema_exposes_required_literature_and_synthesis(tmp_path):
    data = fixture()['denovo']
    with scope(EFFICIENT):
        tool, _ = make_checked(tmp_path, data)
        schema = tool.args_schema.model_json_schema()
        document = schema['$defs']['CombinedIdeaDocument']
        assert 'literature_review' in document['required']
        literature = schema['$defs']['LiteratureDocument']
        assert {'sources','synthesis'} <= set(literature['required'])
        bad = repaired(data['first'])
        bad['literature_review']['synthesis'] = ''
        response = json.loads(tool.invoke({'document': bad}))
        assert response['accepted'] is False
        assert not (tmp_path/'design-proposal.json').exists()


from test_copykat_campaign_flow import framework

@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_actual_denovo_campaign_retains_failed_draft_then_reaches_fixture_measurement(framework, monkeypatch, backend):
    from bioalgo import copykat_campaign as campaign, literature_catalog
    from bioalgo.model_selection import API_DESTINATIONS
    from bioalgo.autonomy_seal import verify_events
    from test_efficient_rounds import packet_files
    root, config, _, replays = framework
    data = fixture()['denovo']
    config.update(algorithm_route='denovo', agent_workflow='four-role-v1',
                  max_rounds=1, engineering_limits=EFFICIENT, literature_catalog='catalog.json')
    catalog=root/'catalog.json';catalog.write_text('{"fixture":true}')
    context = {'sources':[{'source_id':s} for s in data['contract']['source_ids']],
               'file_bindings':[{'path':str(catalog),'sha256':hashlib.sha256(catalog.read_bytes()).hexdigest()}]}
    monkeypatch.setattr(literature_catalog, 'load_literature_catalog', lambda p:(context,data['initial']))
    provider=efficient_provider(root,monkeypatch)
    provider.model='fixture';provider.base_url=API_DESTINATIONS['tsinghua']
    provider.capability_check=lambda:{'supported':True,'backend':backend}
    monkeypatch.setattr(campaign,'provider_for',lambda *_:provider)
    monkeypatch.setattr(campaign,'DeepAgentsWorker',DeepAgentsWorker)
    evaluate=campaign.evaluate_panel
    def no_gain(*args,**kwargs):
        result=evaluate(*args,**kwargs)
        for row in result['rows']:row['candidate']=dict(row['CopyKAT'])
        return result
    monkeypatch.setattr(campaign,'evaluate_panel',no_gain)
    counts={}
    def transport(payload):
        role=provider.role_budget_snapshot()['role']
        counts[role]=counts.get(role,0)+1
        if role=='idea_generator':
            if counts[role]==1:
                args={'document':data['first']} if backend=='json_action' else {'content':json.dumps(data['first'])}
            else:
                assert counts[role]==2
                assert 'absent from their integrated review' in json.dumps(payload['input'])
                good=repaired(data['first'])
                args={'document':good} if backend=='json_action' else {'content':json.dumps(good)}
            return tool_response(backend,'submit_ideas',args,'ideas-'+str(counts[role]))
        if role=='code_reviewer':
            return tool_response(backend,'submit_review',{'document':{'blockers':[],'recommendations':[]}},'review-'+str(counts[role]))
        if role=='developer':
            if counts[role]==1:
                return tool_response(backend,'write_file',{'file_path':'/candidate.py','content':'revision=1\n'},'code')
            return tool_response(backend,'submit_candidate',{'design_content':'Offline fixture only; no scientific claims.'},'candidate')
        assert role=='performance_analyst'
        return tool_response(backend,'submit_analysis',{'content':'Fixture evaluation has no measured improvement; unqualified.'},'analysis')
    monkeypatch.setattr(provider,'_transport',transport)
    result=campaign.run_campaign(root,config,'handoff-denovo')
    assert result['measured_candidate_count']==1 and result['status']=='not_qualified',result
    assert counts=={'idea_generator':2,'code_reviewer':2,'developer':2,'performance_analyst':1}
    stages=root/'runs/handoff-denovo/stages'
    assert not list(stages.glob('denovo-ideas-0-submission-1'))
    assert len(list(stages.glob('denovo-ideas-0-submission-0/attempt-000/workers/session_*')))==1
    events=verify_events(root/'runs/handoff-denovo')
    assert not any(e['event']=='automatic_submission_retry' for e in events)
    assert events[-1]['event']=='terminal_not_qualified'
