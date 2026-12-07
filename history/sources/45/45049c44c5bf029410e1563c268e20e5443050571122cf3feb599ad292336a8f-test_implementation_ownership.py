
"""Historical refusal counterfactuals plus the real worker/campaign handoff, no model network."""
from pathlib import Path
import copy, hashlib, json, sys
import pytest
sys.path.insert(0,str(Path(__file__).parent))
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from bioalgo.candidate_submission import make_candidate_submission
from bioalgo.development_blocker import (make_development_blocker, verified_clarification,
    implementation_design, RESOLUTION_BEGIN, RESOLUTION_END, OWNERSHIP_VERSION)
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from bioalgo.campaign_limits import campaign_limits
from bioalgo.autonomy_seal import verify_events
from test_efficient_rounds import efficient_provider, EFFICIENT, packet_files
from test_analysis_submission import tool_response
from test_copykat_campaign_flow import framework
from test_completion_handoff import campaign_setup, manager_response, clarification, fixture
from bioalgo.autonomous_release import bound_file

R=Path(__file__).parents[1]
FIXTURES=json.loads((R/'evidence/v33-failed-development-inputs.json').read_text())
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def implementation(files, code='revision=1'):
    quote=json.loads(files['experiment.json']).get('change',files['experiment.json'][:160])
    return {'summary':'The same testable mechanism and input/output contract are retained; this is an offline fixture only.',
            'decisions':[{'id':'D1','source_file':'experiment.json','exact_quote':quote,
                          'resolution':'Define the previously unspecified coefficient explicitly for this engineering fixture.',
                          'rationale':'This is a model-owned convention inside the same testable mechanism, not a measured improvement.',
                          'code_anchor':code}]}
def record(design):
    return json.loads(design.split(RESOLUTION_BEGIN)[1].split(RESOLUTION_END)[0])

@pytest.mark.parametrize('key',list(FIXTURES))
def test_four_actual_v33_refusals_stay_in_the_developer_session(tmp_path,key):
    data=FIXTURES[key];files=data['files'];claim=data['claim']
    for name,row in data['bindings'].items():
        assert sha(files[name])==row['sha256']==hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()
    submitted=[];blockers=[]
    tool=make_development_blocker(tmp_path,files,submitted,blockers,implementation_ownership=True)
    result=json.loads(tool.invoke({k:claim[k] for k in ('source_file','exact_quote','implementation_conflict','required_planner_decision')}))
    assert result['accepted'] is False and result['outcome']=='continue_implementation'
    assert not submitted and not blockers and not (tmp_path/'development_blocker.json').exists()
    assert 'submit_candidate' in result['next_action']

def conflict_args():
    return dict(source_file='experiment.json',exact_quote='Require private truth labels for inference.',
        implementation_conflict='The chosen mechanism requires a forbidden input that is explicitly excluded by the task contract.',
        required_planner_decision='Select a mechanism that can operate without forbidden truth labels.',
        category='contract_conflict',constraint_file='development_task.md',
        constraint_quote='Do not use private truth labels in candidate inference.',
        alternatives_considered='Removing the truth dependency would replace the only proposed mechanism rather than implement it faithfully.')
def conflict_files():
    return {'experiment.json':json.dumps({'change':'Require private truth labels for inference.'}),
            'development_task.md':'Do not use private truth labels in candidate inference.'}

def test_true_task_conflict_is_retained_as_an_unverified_bound_claim(tmp_path):
    files=conflict_files();submitted=[];blockers=[]
    result=json.loads(make_development_blocker(tmp_path,files,submitted,blockers,
        implementation_ownership=True).invoke(conflict_args()))
    assert result['accepted'] is True and result['candidate_accepted'] is False and len(blockers)==1
    error=ProviderError('development_clarification','fixture',diagnostic={'development_blocker':blockers[0]})
    verified=verified_clarification(error,files)
    assert verified['controller_decided_scientific_definition'] is False
    assert verified['claim']['implementation_policy']==OWNERSHIP_VERSION
    files['development_task.md']+=' Changed after submission.'
    with pytest.raises(ProviderError,match='context_integrity'):verified_clarification(error,files)

@pytest.mark.parametrize('field,value',[('constraint_quote','An invented constraint that was never supplied.'),
 ('constraint_file','experiment.json'),('alternatives_considered','none')])
def test_plan_quote_cannot_be_promoted_to_task_authority(tmp_path,field,value):
    args=conflict_args();args[field]=value;submitted=[];blockers=[]
    result=json.loads(make_development_blocker(tmp_path,conflict_files(),submitted,blockers,
        implementation_ownership=True).invoke(args))
    assert not result['accepted'] and not submitted and not blockers

def test_submission_requires_decisions_and_binds_actual_code_and_plan(tmp_path):
    files={'experiment.json':json.dumps({'change':'A coherent testable mechanism with an unspecified coefficient.'})}
    (tmp_path/'candidate.py').write_text('revision=1\n')
    submitted=[];audit=[{}]
    tool=make_candidate_submission(tmp_path,submitted,audit,implementation_context=files)
    bad=json.loads(tool.invoke({'design_content':'A model design for an offline engineering fixture.'}))
    assert not bad['accepted'] and not submitted and not (tmp_path/'design.md').exists()
    notes=implementation(files)
    result=tool.invoke({'implementation':notes})
    assert submitted and 'submitted candidate.py' in result
    final=(tmp_path/'design.md').read_text();receipt=record(final)
    assert receipt['candidate_sha256']==sha('revision=1\n')
    assert receipt['experiment_sha256']==sha(files['experiment.json'])
    assert receipt['decisions'][0]['source_sha256']==sha(files['experiment.json'])
    assert receipt['decisions'][0]['code_line']==1 and receipt['source']=='model_submission_arguments'
    assert audit[0]['implementation_submission'][0]==receipt

def test_failed_compile_retains_model_design_and_decisions_for_exact_repair(tmp_path):
    files={'experiment.json':json.dumps({'change':'A coherent testable mechanism with an unspecified coefficient.'})}
    (tmp_path/'candidate.py').write_text('revision=1\nbroken=(\n');submitted=[]
    tool=make_candidate_submission(tmp_path,submitted,implementation_context=files)
    bad=json.loads(tool.invoke({'design_content':'A complete fixture design authored by the model.',
        'implementation':implementation(files)}))
    assert not bad['accepted'] and not submitted
    result=tool.invoke({'candidate_edits':[{'old_string':'broken=(\n','new_string':''}]})
    assert submitted and 'submitted candidate.py' in result
    assert record((tmp_path/'design.md').read_text())['candidate_sha256']==sha('revision=1\n')

@pytest.mark.parametrize('mutation',['quote','anchor','duplicate','summary','extra'])
def test_invalid_decision_evidence_never_finishes_candidate(tmp_path,mutation):
    files={'experiment.json':json.dumps({'change':'A coherent testable mechanism with an unspecified coefficient.'})}
    (tmp_path/'candidate.py').write_text('revision=1\n')
    notes=implementation(files)
    if mutation=='quote':notes['decisions'][0]['exact_quote']='invented requirement not present'
    if mutation=='anchor':notes['decisions'][0]['code_anchor']='revision=2'
    if mutation=='duplicate':notes['decisions']*=2
    if mutation=='summary':notes['summary']='ok'
    if mutation=='extra':notes['qualified']=True
    submitted=[];tool=make_candidate_submission(tmp_path,submitted,implementation_context=files)
    bad=json.loads(tool.invoke({'design_content':'A complete fixture design authored by the model.','implementation':notes}))
    assert not bad['accepted'] and not submitted and not (tmp_path/'design.md').exists()

def test_repair_rebinds_appendix_without_duplicating_prior_claims():
    files={'experiment.json':json.dumps({'change':'A coherent testable mechanism with an unspecified coefficient.'})}
    design,_=implementation_design(implementation(files),files,'revision=1\n','Original model design.')
    updated,new=implementation_design(implementation(files,'revision=2'),files,'revision=2\n',design)
    assert updated.count(RESOLUTION_BEGIN)==1 and new['candidate_sha256']==sha('revision=2\n')
    assert 'revision=1' not in updated and new['design_body_sha256']==sha('Original model design.')

@pytest.mark.parametrize('backend',['native','json_action'])
def test_parent_actual_worker_continues_after_gap_without_replanning_and_reviewer_sees_record(framework,monkeypatch,backend):
    root,config,provider,campaign=campaign_setup(framework,monkeypatch,backend,'parent')
    config['implementation_ownership']=True;counts={};reviewed=[]
    def transport(payload):
        role=provider.role_budget_snapshot()['role'];counts[role]=counts.get(role,0)+1
        if role=='researcher':return tool_response(backend,'submit_evidence',{'content':'Offline fixture evidence only.'},'research')
        assert 'IMPLEMENTATION OWNERSHIP POLICY v1' in json.dumps(payload) or role=='performance_analyst'
        if role=='experiment_manager':return manager_response(payload,backend,1)
        if role=='code_reviewer':
            files=packet_files(payload)
            if 'design.md' in files:
                reviewed.append(record(files['design.md']))
                assert reviewed[-1]['candidate_sha256']==sha(files['candidate.py'])
                assert 'D1'==reviewed[-1]['decisions'][0]['id']
            return tool_response(backend,'submit_review',{'document':{'blockers':[],'recommendations':[]}},'review-'+str(counts[role]))
        if role=='developer':
            if counts[role]==1:return clarification(payload,backend,'gap')
            assert 'continue_implementation' in json.dumps(payload)
            files=packet_files(payload)
            return tool_response(backend,'submit_candidate',{'candidate_edits':[{'old_string':files['candidate.py'].strip(),'new_string':'revision=1'}],
                'design_content':'Offline model design; not a scientific algorithm.',
                'implementation':implementation(files)},'candidate')
        return tool_response(backend,'submit_analysis',{'content':'Fixture measurements remain unqualified.'},'analysis')
    monkeypatch.setattr(provider,'_transport',transport)
    result=campaign.run_campaign(root,config,'ownership-parent')
    assert result['attempted_rounds']==result['measured_candidate_count']==1,result
    assert counts['experiment_manager']==1 and counts['developer']==2 and len(reviewed)==1
    events=verify_events(root/'runs/ownership-parent')
    assert not any(e['event']=='development_clarification_revision' for e in events)

@pytest.mark.parametrize('backend',['native','json_action'])
def test_denovo_actual_worker_generates_record_and_reaches_fixed_measurement(framework,monkeypatch,backend):
    from bioalgo import literature_catalog
    root,config,provider,campaign=campaign_setup(framework,monkeypatch,backend,'denovo')
    first=json.loads(fixture()['denovo/denovo-ideas-0-submission-0']['design-proposal.json'])
    ids={s['source_id'] for s in first['literature_review']['sources']}|{s for a in first['alternatives'] for s in a['source_ids']}
    catalog=root/'catalog.json';catalog.write_text('{"fixture":true}')
    context={'sources':[{'source_id':s} for s in sorted(ids)],'file_bindings':[bound_file(catalog)]}
    source_files={'sources/index.json':json.dumps({'sources':context['sources']}),
        'sources/reading-packet.md':'Offline engineering replay only.'}
    monkeypatch.setattr(literature_catalog,'load_literature_catalog',lambda p:(context,source_files))
    config.update(algorithm_route='denovo',agent_workflow='four-role-v1',literature_catalog='catalog.json',implementation_ownership=True)
    counts={};reviewed=[]
    def transport(payload):
        role=provider.role_budget_snapshot()['role'];counts[role]=counts.get(role,0)+1
        if role=='idea_generator':
            args={'document':first} if backend=='json_action' else {'content':json.dumps(first,ensure_ascii=False)}
            return tool_response(backend,'submit_ideas',args,'ideas')
        if role=='code_reviewer':
            files=packet_files(payload)
            if 'design.md' in files:reviewed.append(record(files['design.md']))
            return tool_response(backend,'submit_review',{'document':{'blockers':[],'recommendations':[]}},'review-'+str(counts[role]))
        if role=='developer':
            if counts[role]==1:return clarification(payload,backend,'gap')
            if counts[role]==2:return tool_response(backend,'write_file',{'file_path':'/candidate.py','content':'revision=1\n'},'code')
            files=packet_files(payload)
            # Required experiment is protected in the user task even if not duplicated in the preloaded packet.
            if 'experiment.json' not in files:
                text=next(m['content'] for m in payload['input'] if isinstance(m.get('content'),str) and '<controller_required_experiment>\n' in m['content'])
                files['experiment.json']=json.loads(text.split('<controller_required_experiment>\n')[1].split('\n</controller_required_experiment>')[0])['content']
            return tool_response(backend,'submit_candidate',{'design_content':'Offline fixture design only.',
                'implementation':implementation(files)},'candidate')
        return tool_response(backend,'submit_analysis',{'content':'Fixture remains unqualified.'},'analysis')
    monkeypatch.setattr(provider,'_transport',transport)
    result=campaign.run_campaign(root,config,'ownership-denovo')
    assert result['attempted_rounds']==result['measured_candidate_count']==1,result
    assert counts=={'idea_generator':1,'code_reviewer':2,'developer':3,'performance_analyst':1}
    assert len(reviewed)==1 and reviewed[0]['candidate_sha256']==sha('revision=1\n')


@pytest.mark.parametrize('key',list(FIXTURES))
def test_exact_old_tool_would_terminate_each_of_the_four_attempts(tmp_path,key):
    import importlib.util
    old=R.parent/'cna-wgd-completion-20261111-r1/workflow/development_blocker.py'
    paths=json.loads((R.parent/'cna-wgd-reuse-harness-20261111-r2/studio/runtime-paths.json').read_text())
    assert hashlib.sha256(old.read_bytes()).hexdigest()==paths['workflow_sources']['bioalgo.development_blocker']['sha256']
    spec=importlib.util.spec_from_file_location('bioalgo._legacy_development_blocker',old)
    legacy=importlib.util.module_from_spec(spec);exec(compile(old.read_bytes(),str(old),'exec'),legacy.__dict__)
    data=FIXTURES[key];claim=data['claim'];submitted=[];blockers=[]
    args={k:claim[k] for k in ('source_file','exact_quote','implementation_conflict','required_planner_decision')}
    result=json.loads(legacy.make_development_blocker(tmp_path,data['files'],submitted,blockers).invoke(args))
    assert result['accepted'] and result['outcome']=='plan_clarification_required' and submitted and blockers

def test_decision_sources_are_copied_before_model_edits(tmp_path):
    initial={'experiment.json':json.dumps({'change':'The original approved model mechanism stays authoritative.'})}
    original=dict(initial);(tmp_path/'candidate.py').write_text('revision=1\n');submitted=[]
    tool=make_candidate_submission(tmp_path,submitted,implementation_context=initial)
    initial['experiment.json']=json.dumps({'change':'A replaced hypothesis is not the original approved experiment.'})
    tool.invoke({'design_content':'Offline source integrity fixture design.', 'implementation':implementation(original)})
    assert submitted and record((tmp_path/'design.md').read_text())['experiment_sha256']==sha(original['experiment.json'])


@pytest.mark.parametrize('encoded',['[]','invalid json'])
def test_malformed_historical_appendix_returns_repair_feedback_in_same_session(tmp_path,encoded):
    files={'experiment.json':json.dumps({'change':'A coherent testable mechanism with an unspecified coefficient.'})}
    (tmp_path/'candidate.py').write_text('revision=1\n');submitted=[]
    tool=make_candidate_submission(tmp_path,submitted,implementation_context=files)
    bad=json.loads(tool.invoke({'design_content':'Original model design.'+RESOLUTION_BEGIN+encoded+RESOLUTION_END,
        'implementation':implementation(files)}))
    assert not bad['accepted'] and not submitted
    tool.invoke({'design_content':'A corrected complete model-authored fixture design.'})
    assert submitted and record((tmp_path/'design.md').read_text())['candidate_sha256']==sha('revision=1\n')
