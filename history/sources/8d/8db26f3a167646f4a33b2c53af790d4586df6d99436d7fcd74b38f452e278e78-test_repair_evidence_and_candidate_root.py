"""Exact v34 failures and the real worker/campaign, using offline model transports."""
from pathlib import Path
import copy, hashlib, importlib.util, json, sys
import pytest
sys.path.insert(0,str(Path(__file__).parent))
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from bioalgo.candidate_submission import make_candidate_submission
from bioalgo.development_blocker import (implementation_design, validate_review_resolutions, repair_packet,
    RESOLUTION_BEGIN, RESOLUTION_END)
from bioalgo.workers import DeepAgentsWorker
from bioalgo.campaign_limits import campaign_limits
from test_efficient_rounds import efficient_provider, EFFICIENT, packet_files
from test_analysis_submission import tool_response
from test_copykat_campaign_flow import framework
from test_completion_handoff import campaign_setup, manager_response

R=Path(__file__).parents[1]
PARENT=json.loads((R/'evidence/v34-documentation-only-repair.json').read_text())
DENOVO=json.loads((R/'evidence/v34-denovo-empty-root.json').read_text())
def sha(text):return hashlib.sha256(text.encode()).hexdigest()
def notes():
    return {'summary':'Offline engineering fixture only; preserve supplied task and defer all scientific judgments to independent review.', 'decisions':[]}
def receipt(design):
    return json.loads(design.split(RESOLUTION_BEGIN)[1].split(RESOLUTION_END)[0])
def original():
    data=dict(PARENT['round-001-review-submission-0']['files'])
    data['development_task.md']=PARENT['round-001-review-repair-1-submission-0']['files']['development_task.md']
    return data
def resolution(ident='B1',action='code_change',before='revision=1',after='revision=2'):
    return {'finding_id':ident,'action':action,'before_anchor':before,'after_anchor':after,
        'reason':'Offline fixture response bound to actual source; independent reviewer still determines whether this resolves the finding.'}
def simple():
    return {'candidate.py':'revision=1\n','design.md':'Original documented coefficient one.',
        'experiment.json':'{"change":"Preserve the same offline testable mechanism."}',
        'review.json':json.dumps({'blockers':[{'id':'B1','kind':'source_violation',
            'source':{'name':'candidate.py','sha256':sha('revision=1\n'),'start':1,'end':1},
            'claim':'Fixture requires corrected bookkeeping.'}],'recommendations':[]})}
def write_files(path,files):
    for name,text in files.items():
        dest=path/name;dest.parent.mkdir(exist_ok=True,parents=True);dest.write_text(text)

def test_actual_parent_only_documentation_submission_is_now_rejected(tmp_path):
    files=original();write_files(tmp_path,files)
    repaired=PARENT['round-001-review-repair-1-submission-0']['files']
    before=sha(files['candidate.py'])
    assert sha(repaired['candidate.py'])==before
    current=receipt(repaired['design.md'])
    model_notes={k:current[k] for k in ('summary','decisions')}
    model_notes['decisions']=[{k:v for k,v in d.items() if k not in ('source_sha256','code_line')} for d in model_notes['decisions']]
    submitted=[];audit=[{}]
    result=json.loads(make_candidate_submission(tmp_path,submitted,audit,implementation_context=files).invoke({
        'design_content':repaired['design.md'],'implementation':model_notes}))
    assert not result['accepted'] and not submitted
    assert 'review_resolutions is required' in json.dumps(result['errors'])
    assert result['repair_state']['code_changed'] is False
    assert (tmp_path/'design.md').read_text()==files['design.md']
    assert sha((tmp_path/'candidate.py').read_text())==before
    packet=repair_packet(files)
    for finding in json.loads(files['review.json'])['blockers']:
        assert finding['id'] in packet
        a,b=finding['source']['start'],finding['source']['end']
        assert json.dumps('\n'.join(files['candidate.py'].splitlines()[a-1:b]))[1:-1] in packet

def test_actual_parent_same_submission_was_accepted_by_v34(tmp_path):
    files=original();write_files(tmp_path,files)
    previous=R.parent/'cna-wgd-implementation-20261111-r1'
    spec=importlib.util.spec_from_file_location('bioalgo._v34_submit',previous/'workflow/candidate_submission.py')
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    # v34 helper is loaded with its own implementation policy, then restored.
    import bioalgo.development_blocker as blocker
    prior_spec=importlib.util.spec_from_file_location('bioalgo._v34_blocker',previous/'workflow/development_blocker.py')
    prior=importlib.util.module_from_spec(prior_spec);prior_spec.loader.exec_module(prior)
    old=blocker.implementation_design
    try:
        blocker.implementation_design=prior.implementation_design
        repaired=PARENT['round-001-review-repair-1-submission-0']['files']['design.md']
        current=receipt(repaired);model_notes={k:current[k] for k in ('summary','decisions')}
        model_notes['decisions']=[{k:v for k,v in d.items() if k not in ('source_sha256','code_line')} for d in model_notes['decisions']]
        submitted=[];legacy.make_candidate_submission(tmp_path,submitted,implementation_context=files).invoke({
            'design_content':repaired,'implementation':model_notes})
        assert submitted and sha((tmp_path/'candidate.py').read_text())==sha(files['candidate.py'])
    finally:blocker.implementation_design=old

@pytest.mark.parametrize('mutation',['missing','duplicate','unknown','no_change','documentation','untouched_fragments','fabricated_anchor'])
def test_repair_claims_cannot_substitute_for_actual_changed_spans(mutation):
    files=simple();code='revision=2\n';responses=[resolution()]
    if mutation=='missing':responses=[]
    if mutation=='duplicate':responses*=2
    if mutation=='unknown':responses[0]['finding_id']='invented'
    if mutation=='no_change':code=files['candidate.py'];responses[0]['after_anchor']='revision=1'
    if mutation=='documentation':responses[0]=resolution(action='documentation_change',before='Original documented coefficient one.',after='Updated documented coefficient two.')
    if mutation=='untouched_fragments':
        files['candidate.py']='revision=1\nother=4\n';code=files['candidate.py']+'extra=3\n'
        responses[0]['after_anchor']='other=4'
    if mutation=='fabricated_anchor':responses[0]['before_anchor']='invented=1'
    with pytest.raises(ValueError):
        validate_review_resolutions(responses,files,code,'Updated documented coefficient two.')

def test_changed_code_receipt_is_hash_bound_and_retains_failed_submission_draft(tmp_path):
    files=simple();write_files(tmp_path,files);submitted=[];audit=[{}]
    tool=make_candidate_submission(tmp_path,submitted,audit,implementation_context=files)
    first=json.loads(tool.invoke({'implementation':notes(),'review_resolutions':[resolution()]}))
    assert not first['accepted'] and not submitted
    tool.invoke({'candidate_edits':[{'old_string':'revision=1','new_string':'revision=2'}]})
    assert submitted
    r=receipt((tmp_path/'design.md').read_text())['review_repair']
    assert r['code_changed'] and r['initial_candidate_sha256']==sha(files['candidate.py'])
    assert r['final_candidate_sha256']==sha('revision=2\n')
    assert r['resolutions'][0]['after_line']==1
    assert 'independent review' in r['scope']

def test_false_positive_can_be_disputed_without_fabricating_a_code_change():
    files=simple()
    result=validate_review_resolutions([resolution(action='disputed',after='revision=1')],files,files['candidate.py'],files['design.md'])
    assert result['code_changed'] is False and result['resolutions'][0]['action']=='disputed'

def test_documentation_only_finding_keeps_legitimate_documentation_repair():
    files=simple();review=json.loads(files['review.json'])
    review['blockers'][0].update(kind='contract_mismatch',source={'name':'design.md'})
    files['review.json']=json.dumps(review)
    result=validate_review_resolutions([resolution(action='documentation_change',
        before=files['design.md'],after='Corrected documented coefficient one.')],files,files['candidate.py'],'Corrected documented coefficient one.')
    assert result['code_changed'] is False and result['resolutions'][0]['target_file']=='design.md'

def test_exact_denovo_empty_root_and_wrong_path_are_exposed_then_recover_in_one_call(tmp_path):
    files=DENOVO['files']
    for name,binding in DENOVO['bindings'].items():
        assert sha(files[name])==binding['sha256']==hashlib.sha256(Path(binding['path']).read_bytes()).hexdigest()
    initial={k:files[k] for k in ('candidate.py','experiment.json','development_task.md')}
    write_files(tmp_path,{**initial,'workspace/candidate.py':files['workspace/candidate.py']})
    submitted=[];audit=[{}];tool=make_candidate_submission(tmp_path,submitted,audit,implementation_context=initial)
    bad=json.loads(tool.invoke({'design_content':'Offline historical draft recovery only.','implementation':notes()}))
    assert not submitted and bad['artifact_state']['bytes']==0
    assert bad['artifact_state']['unsubmitted_alternative']['bytes']==21946
    assert (tmp_path/'candidate.py').read_text()==''
    tool.invoke({'candidate_content':files['workspace/candidate.py']})
    assert submitted and (tmp_path/'candidate.py').read_text()==files['workspace/candidate.py']
    assert audit[0]['candidate_submission_content'][0]['source']=='model_tool_arguments'
    assert receipt((tmp_path/'design.md').read_text())['candidate_sha256']==sha(files['workspace/candidate.py'])

@pytest.mark.parametrize('state',['missing','empty','nonempty'])
def test_complete_model_content_reaches_root_without_a_separate_write(tmp_path,state):
    if state!='missing':(tmp_path/'candidate.py').write_text('' if state=='empty' else 'revision=0\n')
    submitted=[];tool=make_candidate_submission(tmp_path,submitted)
    tool.invoke({'candidate_content':'revision=1\n','design_content':'Offline complete artifact.'})
    assert submitted and (tmp_path/'candidate.py').read_text()=='revision=1\n'

@pytest.mark.parametrize('failure',['both','empty','whitespace','surrogate','symlink','directory','syntax'])
def test_inline_content_rejects_invalid_input_and_never_executes(tmp_path,failure):
    outside=tmp_path/'outside.py';outside.write_text('untouched=1\n')
    path=tmp_path/'candidate.py';path.write_text('revision=0\n')
    args={'candidate_content':'revision=1\n','design_content':'Offline complete artifact.'}
    if failure=='both':args['candidate_edits']=[{'old_string':'revision=0','new_string':'revision=2'}]
    if failure=='empty':args['candidate_content']=''
    if failure=='whitespace':args['candidate_content']='   \n'
    if failure=='surrogate':args['candidate_content']='\ud800'
    if failure=='symlink':path.unlink();path.symlink_to(outside)
    if failure=='directory':path.unlink();path.mkdir()
    if failure=='syntax':args['candidate_content']='broken=(\n'
    submitted=[];result=json.loads(make_candidate_submission(tmp_path,submitted).invoke(args))
    assert not result['accepted'] and not submitted and not (tmp_path/'design.md').exists()
    assert outside.read_text()=='untouched=1\n'
    if failure not in ('symlink','directory','syntax'):assert path.read_text()=='revision=0\n'

@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_worker_single_final_request_can_create_empty_candidate(tmp_path,monkeypatch,backend):
    p=efficient_provider(tmp_path,monkeypatch);calls=[]
    files={'candidate.py':'','experiment.json':'{"change":"Offline mechanism only."}'}
    def transport(payload):
        calls.append(payload);assert 'SUBMISSION FILE LOCATIONS' in json.dumps(payload)
        return tool_response(backend,'submit_candidate',{'candidate_content':'revision=1\n',
            'design_content':'Offline final-request draft.','implementation':notes()},'final')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',max_requests=1,timeout_seconds=60):
        result=DeepAgentsWorker(p,backend,explicit_submission=True).run('developer','Write and submit.',
            tmp_path/'workers',initial_files=files,required_artifacts=['candidate.py','design.md'],implementation_ownership=True)
    assert len(calls)==1 and (Path(result.workspace)/'candidate.py').read_text()=='revision=1\n'

def test_actual_eight_request_denovo_failure_can_recover_on_last_request(tmp_path,monkeypatch):
    p=efficient_provider(tmp_path,monkeypatch);calls=[];f=DENOVO['files']
    initial={k:f[k] for k in ('candidate.py','experiment.json','development_task.md')}
    def transport(payload):
        calls.append(payload);step=len(calls)
        if step==1:return tool_response('json_action','read_batch',{'requests':[{'path':'experiment.json','kind':'text'}]},'read1')
        if step==2:return tool_response('json_action','read_file',{'file_path':'/development_task.md'},'read2')
        if step==3:return tool_response('json_action','write_file',{'file_path':'/workspace/candidate.py','content':f['workspace/candidate.py']},'wrong-path')
        if step==4:return tool_response('json_action','submit_candidate',{'design_content':'Offline historical failed path fixture.','implementation':notes()},'precheck')
        if step==5:
            assert 'unsubmitted_alternative' in json.dumps(payload)
            return tool_response('json_action','read_file',{'file_path':'/candidate.py'},'root')
        if step==6:return tool_response('json_action','submit_candidate',{},'empty-precheck')
        if step==7:
            response=tool_response('json_action','submit_candidate',{},'invalid')
            response['output'][0]['content'][0]['text']=f['rejected_response.txt']
            return response
        assert step==8 and 'candidate_content' in json.dumps(payload)
        return tool_response('json_action','submit_candidate',{'candidate_content':f['workspace/candidate.py']},'last')
    monkeypatch.setattr(p,'_transport',transport)
    with p.role_budget('developer',**campaign_limits({'engineering_limits':EFFICIENT})['role_budgets']['developer']):
        result=DeepAgentsWorker(p,'json_action',explicit_submission=True).run('developer','Recover the complete model-authored draft.',
            tmp_path/'workers',initial_files=initial,required_artifacts=['candidate.py','design.md'],implementation_ownership=True)
    assert len(calls)==8 and len(list((tmp_path/'workers').glob('session_*')))==1
    assert (Path(result.workspace)/'candidate.py').read_text()==f['workspace/candidate.py']

@pytest.mark.parametrize('backend',['native','json_action'])
@pytest.mark.parametrize('action',['code_change','disputed'])
@pytest.mark.parametrize('final_accept',[True,False])
def test_real_campaign_repair_keeps_independent_review_and_measures_only_after_it(framework,monkeypatch,backend,action,final_accept):
    root,config,p,campaign=campaign_setup(framework,monkeypatch,backend,'repair')
    config['implementation_ownership']=True;counts={};code_reviews=[];repair_calls=0
    from bioalgo import review_input_domain
    monkeypatch.setattr(review_input_domain,'implementation_input_domain_files',lambda contract:{'fixture-domain-policy.txt':'The complete public exporter policy is available to the repair developer.'})
    def transport(payload):
        nonlocal repair_calls
        role=p.role_budget_snapshot()['role'];counts[role]=counts.get(role,0)+1
        if role=='researcher':return tool_response(backend,'submit_evidence',{'content':'Offline evidence.'},'research')
        if role=='experiment_manager':return manager_response(payload,backend,1)
        if role=='developer':
            text=json.dumps(payload);files=packet_files(payload)
            if 'controller_repair_inputs' not in text:
                return tool_response(backend,'submit_candidate',{'candidate_content':'revision=1\n','design_content':'Offline initial design.','implementation':notes()},'first')
            repair_calls+=1
            assert 'B1' in text and 'No repair has already been applied' in text
            assert 'fixture-domain-policy.txt' in text
            if repair_calls==1:
                return tool_response(backend,'submit_candidate',{'design_content':'Model claims a fix; code is still unchanged.','implementation':notes()},'doc-only')
            assert 'review_resolutions is required' in text
            args={'implementation':notes(),'review_resolutions':[resolution(action=action,after='revision=2' if action=='code_change' else 'revision=1')]}
            if action=='code_change':args['candidate_edits']=[{'old_string':'revision=1','new_string':'revision=2'}]
            return tool_response(backend,'submit_candidate',args,'actual-response')
        if role=='code_reviewer':
            files=packet_files(payload);doc={'blockers':[],'recommendations':[]}
            if 'design.md' in files:
                code_reviews.append(files)
                if len(code_reviews)==1 or not final_accept:
                    doc['blockers']=[{'id':'B1','kind':'source_violation','claim':'Offline test finding against candidate bookkeeping.',
                        'source':{'name':'candidate.py','sha256':sha(files['candidate.py']),'start':1,'end':1},
                        'reason':'Offline test finding; candidate source needs a model-owned change or an evidence-grounded rebuttal.',
                        'limits':'No numerical claim or evidence of scientific performance is made by this fixture.'}]
                else:
                    proof=receipt(files['design.md'])['review_repair']
                    assert proof['code_changed']==(action=='code_change')
                    assert proof['resolutions'][0]['action']==action
            return tool_response(backend,'submit_review',{'document':doc},'review-'+str(counts[role]))
        return tool_response(backend,'submit_analysis',{'content':'Offline fixture remains unqualified.'},'analysis')
    monkeypatch.setattr(p,'_transport',transport)
    result=campaign.run_campaign(root,config,'repair-'+backend+'-'+action+str(final_accept))
    assert result['attempted_rounds']==1 and result['measured_candidate_count']==int(final_accept),result
    assert repair_calls==2 and len(code_reviews)==2
    assert code_reviews[-1]['candidate.py']==('revision=2\n' if action=='code_change' else 'revision=1\n')
