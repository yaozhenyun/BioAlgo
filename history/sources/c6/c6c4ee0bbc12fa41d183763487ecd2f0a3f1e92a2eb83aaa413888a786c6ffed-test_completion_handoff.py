
"""Real v30 failure inputs and complete worker/campaign control-flow replays, offline only."""
from dataclasses import asdict
from pathlib import Path
import copy, hashlib, json, sys
import pytest
sys.path.insert(0,str(Path(__file__).parent))
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from test_efficient_rounds import efficient_provider, EFFICIENT, packet_files
from test_analysis_submission import tool_response
from test_copykat_campaign_flow import framework
from test_experiment_manager import proposal
from bioalgo.engineering_limits import scope
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from bioalgo.campaign_limits import campaign_limits
from bioalgo.review_history import (ReviewHistoryContext, attach_review_history, snapshot_review,
                                    validate_review_history_result, FALLBACK_MARKER)
from bioalgo.design_review import design_review_packet, validate_design_review_result
from bioalgo.development_blocker import verified_clarification
from bioalgo.autonomous_release import bound_file
from bioalgo.autonomy_seal import verify_events

FIXTURE=Path(__file__).parents[1]/'evidence/completion-replay.json'
def fixture():return json.loads(FIXTURE.read_text())
def digest(t):return hashlib.sha256(t.encode()).hexdigest()
def history_inputs(tmp_path):
    f=fixture()['denovo/denovo-design-review-1-submission-0']
    identity=json.loads(f['review_history_identity.json'])
    for name in ('previous_review_proposal.json','previous_review.json'):
        (tmp_path/name).write_text(f[name])
    previous=identity['previous']
    snap=snapshot_review(bound_file(tmp_path/'previous_review_proposal.json'),
        bound_file(tmp_path/'previous_review.json'),route=previous['route'],
        attempted_candidate_id=previous['attempted_candidate_id'],revision=previous['revision'],
        parent_identity=previous['parent_identity'],contract=f['task_contract.md'])
    files={k:v for k,v in f.items() if not k.startswith('previous_review') and k!='review_history_identity.json'}
    return attach_review_history(files,snap,contract=f['task_contract.md'],current_identity=identity['current'])

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_52816_character_revision_reaches_provider_with_full_bound_history(tmp_path,monkeypatch,backend):
    files,binding=history_inputs(tmp_path)
    assert len(files['experiment.json'])==52816
    packet,contract=design_review_packet(files)
    provider=efficient_provider(tmp_path,monkeypatch)
    calls=[]
    def transport(payload):
        calls.append(payload)
        task=next(m['content'] for m in payload['input'] if isinstance(m.get('content'),str) and FALLBACK_MARKER in m['content'])
        assert packet in task and len(task)>70000
        return tool_response(backend,'submit_review',{'document':{'blockers':[],'recommendations':[]}},'review')
    monkeypatch.setattr(provider,'_transport',transport)
    with provider.role_budget('code_reviewer',**campaign_limits({'engineering_limits':EFFICIENT})['role_budgets']['code_reviewer']):
        result=DeepAgentsWorker(provider,backend,explicit_submission=True).run('code_reviewer',
            'Review complete current design and prior pair.'+packet,tmp_path/'work',
            required_artifacts=['review.json'],initial_files=files,review_scope='fresh_design',
            review_input_contract=contract,review_task_limit=64000,review_history_contract=binding)
    assert len(calls)==provider.request_count==1
    validate_design_review_result(asdict(result),contract,files)
    summary=validate_review_history_result(asdict(result),binding,files)
    assert summary['direct_delivery'] is False
    for name,text in files.items():assert (Path(result.workspace)/name).read_text()==text

def test_legacy_review_limit_and_history_integrity_remain_enforced(tmp_path):
    files,binding=history_inputs(tmp_path);packet,_=design_review_packet(files)
    with scope(None),pytest.raises(ProviderError,match='context_budget'):
        ReviewHistoryContext(files,binding).task(packet)
    files['previous_review.json'] += ' '
    with scope(EFFICIENT),pytest.raises(ProviderError,match='context_integrity'):
        ReviewHistoryContext(files,binding)

@pytest.mark.parametrize('round_id',['round-001','round-002'])
def test_actual_development_claim_is_bound_to_exact_approved_source(tmp_path,round_id):
    files=fixture()['parent/'+round_id+'-develop-submission-0']
    claim=json.loads(files['development_blocker.json'])
    exc=ProviderError('development_clarification','fixture',diagnostic={'development_blocker':claim})
    packet=verified_clarification(exc,files)
    assert packet['source']['content']==files[claim['source_file']]
    assert packet['claim']==claim and packet['controller_decided_scientific_definition'] is False
    broken=dict(files);broken[claim['source_file']]+=' '
    with pytest.raises(ProviderError,match='context_integrity'):verified_clarification(exc,broken)

def campaign_setup(framework,monkeypatch,backend,run):
    from bioalgo import copykat_campaign as campaign
    from bioalgo.model_selection import API_DESTINATIONS
    root,config,_,_=framework
    config.update(max_rounds=1,engineering_limits=EFFICIENT)
    provider=efficient_provider(root,monkeypatch);provider.model='fixture';provider.base_url=API_DESTINATIONS['tsinghua']
    provider.capability_check=lambda:{'supported':True,'backend':backend}
    monkeypatch.setattr(campaign,'provider_for',lambda *_:provider)
    monkeypatch.setattr(campaign,'DeepAgentsWorker',DeepAgentsWorker)
    evaluate=campaign.evaluate_panel
    def no_gain(*a,**k):
        result=evaluate(*a,**k)
        for row in result['rows']:row['candidate']=dict(row['CopyKAT'])
        return result
    monkeypatch.setattr(campaign,'evaluate_panel',no_gain)
    return root,config,provider,campaign

def manager_response(payload,backend,revision):
    files=packet_files(payload)
    selected=json.loads(files['archive.json'])[0]['id']
    task=next(m['content'] for m in payload['input']
              if isinstance(m.get('content'),str) and '<controller_planning_navigation>\n' in m['content'])
    nav=json.loads(task.split('<controller_planning_navigation>\n',1)[1].split('\n</controller_planning_navigation>',1)[0])
    source=next(s for s in nav['candidates'] if s['candidate_id']==selected)
    targets=source['failed_or_unknown_targets'];target=targets[0] if targets else {'pointer':'/qualified','value':True}
    ref={'scope':'selected_parent','candidate_id':selected,'code_sha256':source['code_sha256'],
         'pointer':target['pointer'],'claimed_value':target['value']}
    args={**proposal(selected),'evidence_refs':[ref],'target_checks':[ref] if targets else []}
    args['change']='Fixture selected-operation definition with unresolved coefficient.' if revision==1 else 'Fixture resolved coefficient equals one under the same experiment.'
    if revision>1:
        claim=json.loads(files['development_clarification.json'])
        assert claim['measurement_status']=='unimplemented_unscored' and json.loads(claim['source']['content'])==json.loads(files['previous_experiment.json'])
    return tool_response(backend,'submit_experiment',args,'plan-'+str(revision))

def clarification(payload,backend,ident):
    files=packet_files(payload)
    text=files.get('experiment.json')
    if text is None:
        message=next(m['content'] for m in payload['input']
                     if isinstance(m.get('content'),str) and '<controller_required_experiment>\n' in m['content'])
        text=json.loads(message.split('<controller_required_experiment>\n',1)[1].split('\n</controller_required_experiment>',1)[0])['content']
    return tool_response(backend,'request_plan_clarification',{'source_file':'experiment.json','exact_quote':text[:100],
        'implementation_conflict':'Fixture only: two permissible coefficients change the output and require a planner decision.',
        'required_planner_decision':'Fixture only: define the output-determining coefficient explicitly in the plan.'},ident)

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('persistent',[False,True])
def test_parent_clarification_replans_and_reaudits_same_round_with_one_bounded_recovery(framework,monkeypatch,backend,persistent):
    root,config,provider,campaign=campaign_setup(framework,monkeypatch,backend,'parent')
    counts={}
    def transport(payload):
        role=provider.role_budget_snapshot()['role'];counts[role]=counts.get(role,0)+1
        if role=='researcher':return tool_response(backend,'submit_evidence',{'content':'Offline fixture evidence only.'},'research')
        if role=='experiment_manager':return manager_response(payload,backend,counts[role])
        if role=='code_reviewer':
            return tool_response(backend,'submit_review',{'document':{'blockers':[],'recommendations':[]}},'review-'+str(counts[role]))
        if role=='developer':
            if counts[role]==1 or persistent:return clarification(payload,backend,'clarify-'+str(counts[role]))
            assert 'Fixture resolved coefficient' in json.dumps(payload)
            files=packet_files(payload)
            return tool_response(backend,'submit_candidate',{'candidate_edits':[{'old_string':files['candidate.py'].strip(),'new_string':'revision=1'}],
                'design_content':'Offline fixture only.'},'code')
        assert role=='performance_analyst'
        return tool_response(backend,'submit_analysis',{'content':'Fixture measurements remain unqualified.'},'analysis')
    monkeypatch.setattr(provider,'_transport',transport)
    result=campaign.run_campaign(root,config,'completion-parent')
    assert result['attempted_rounds']==1 and result['measured_candidate_count']==(0 if persistent else 1),result
    assert counts['experiment_manager']==counts['developer']==2
    assert counts['code_reviewer']==(2 if persistent else 3)
    folder=root/'runs/completion-parent'
    usage=json.loads((folder/'round-001-model-usage.json').read_text())
    assert usage['by_role']['experiment_manager']==usage['by_role']['developer']==2
    assert usage['physical_requests']==(6 if persistent else 8)
    events=verify_events(folder)
    assert sum(e['event']=='development_clarification_revision' for e in events)==1
    assert not any(e['event']=='automatic_submission_retry' for e in events)

@pytest.mark.parametrize('backend',['native','json_action'])
def test_denovo_real_long_revision_then_development_clarification_reaches_measurement(framework,monkeypatch,backend):
    from bioalgo import literature_catalog
    root,config,provider,campaign=campaign_setup(framework,monkeypatch,backend,'denovo')
    data=fixture()
    first=json.loads(data['denovo/denovo-ideas-0-submission-0']['design-proposal.json'])
    revised=json.loads(data['denovo/denovo-ideas-1-submission-0']['design-proposal.json'])
    old_review=json.loads(data['denovo/denovo-design-review-0-submission-0']['review.json'])
    ids={s['source_id'] for s in first['literature_review']['sources']}|{s['source_id'] for s in revised['literature_review']['sources']}
    ids|={s for a in [*first['alternatives'],*revised['alternatives']] for s in a['source_ids']}
    catalog=root/'catalog.json';catalog.write_text('{"fixture":true}')
    context={'sources':[{'source_id':s} for s in sorted(ids)],'file_bindings':[bound_file(catalog)]}
    source_files={'sources/index.json':json.dumps({'sources':context['sources']}),
                  'sources/reading-packet.md':'Offline replay of bound v30 designs; no source claim.'}
    monkeypatch.setattr(literature_catalog,'load_literature_catalog',lambda p:(context,source_files))
    config.update(algorithm_route='denovo',agent_workflow='four-role-v1',literature_catalog='catalog.json')
    counts={}
    def transport(payload):
        role=provider.role_budget_snapshot()['role'];counts[role]=counts.get(role,0)+1
        if role=='idea_generator':
            doc=first if counts[role]==1 else revised
            if counts[role]==3:assert 'development_clarification.json' in json.dumps(payload)
            args={'document':doc} if backend=='json_action' else {'content':json.dumps(doc,ensure_ascii=False)}
            return tool_response(backend,'submit_ideas',args,'ideas-'+str(counts[role]))
        if role=='code_reviewer':
            doc={'blockers':[],'recommendations':[]}
            if counts[role]==1:
                # Preserve actual findings; bind to this replay's current source bytes.
                doc=copy.deepcopy(old_review)
                task=next(m['content'] for m in payload['input'] if isinstance(m.get('content'),str) and '<controller_fresh_design_inputs>\n' in m['content'])
                packet=json.loads(task.split('<controller_fresh_design_inputs>\n',1)[1].split('\n</controller_fresh_design_inputs>',1)[0])
                for group in ('blockers','recommendations'):
                    for finding in doc[group]:
                        for cite in finding['citations']:
                            source=next(f for f in packet['files'] if f['path']==cite['path'])
                            cite['sha256']=source['sha256']
                            if cite['path']=='task_contract.md':
                                # This fixture campaign has its own shorter contract; use a real valid line range.
                                cite.pop('json_pointer',None);cite['line_start']=cite['line_end']=1
            if counts[role] in (2,3):assert FALLBACK_MARKER in json.dumps(payload)
            return tool_response(backend,'submit_review',{'document':doc},'review-'+str(counts[role]))
        if role=='developer':
            if counts[role]==1:return clarification(payload,backend,'fresh-clarify')
            if counts[role]==2:return tool_response(backend,'write_file',{'file_path':'/candidate.py','content':'revision=1\n'},'code')
            return tool_response(backend,'submit_candidate',{'design_content':'Offline fixture only.'},'candidate')
        assert role=='performance_analyst'
        return tool_response(backend,'submit_analysis',{'content':'Fixture remains unqualified.'},'analysis')
    monkeypatch.setattr(provider,'_transport',transport)
    result=campaign.run_campaign(root,config,'completion-denovo')
    assert result['attempted_rounds']==result['measured_candidate_count']==1,result
    assert counts=={'idea_generator':3,'code_reviewer':4,'developer':3,'performance_analyst':1},counts
    usage=json.loads((root/'runs/completion-denovo/round-001-model-usage.json').read_text())
    assert usage['physical_requests']==11
