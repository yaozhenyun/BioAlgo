from pathlib import Path
import hashlib,json,runpy,sys
import pytest
from bioalgo import copykat_campaign as campaign
from bioalgo.copykat_cohort import cohort_policy
from bioalgo.engineering_limits import scope
from bioalgo.provider import Provider
from bioalgo.workers import DeepAgentsWorker
R=Path(__file__).resolve().parents[1]
G=runpy.run_path(str(R/'studio/planning_guidance.py'))
BRIEF=G['RUNTIME_FEASIBILITY_BRIEF']
LEGACY_BRIEF=BRIEF.removesuffix(G['NUMPY_COMPATIBILITY_BRIEF']).removesuffix(G['V62_REFERENCE_SCREEN_BRIEF'])
sys.path.insert(0,str(R.parents[2]/'cna_wgd_agent/tests'))
sys.path.insert(0,str(R.parent/'cna-wgd-stepanalyst-20261114-r1/tests'))
from test_copykat_campaign_flow import framework
from test_denovo_campaign import denovo
from test_efficient_rounds import inputs_for,EFFICIENT
from test_analysis_submission import tool_response,text_response

def test_failure_and_partial_measurements_are_bound_as_development_only():
 evidence=json.loads((R/'evidence/output-incident.json').read_text())
 for source in evidence['sources']:
  assert hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()==source['sha256']
 facts=evidence['model_facts']
 assert json.dumps(facts,separators=(',',':'),allow_nan=False) in G['OUTPUT_FEASIBILITY_BRIEF']
 assert facts['parent_execution']['before_exit']==2 and facts['parent_execution']['after_exit']==0
 assert facts['parent_execution']['same_input_and_sandbox']
 assert facts['denovo_evaluation']['wgd_cases_completed']==72
 assert facts['denovo_evaluation']['wgd_cases_no_predicted_clones']==29
 assert facts['denovo_evaluation']['wgd_cases_with_predicted_clones']==43
 assert facts['denovo_evaluation']['wgd_cases_with_an_evaluator_clone_match']==0
 assert facts['denovo_evaluation']['wgd_clones_scored']==0
 assert facts['denovo_evaluation']['wgd_auroc'] is None
 assert facts['denovo_evaluation']['wgd_checks']['output_contract'] is True
 assert facts['denovo_evaluation']['wgd_checks']['clone_recovery'] is False
 assert facts['denovo_evaluation']['reference_free_checks']['positive_accuracy'] is False
 assert facts['denovo_evaluation']['reference_free_checks']['negative_controls'] is False
 prior=runpy.run_path(str(R.parent/'cna-wgd-sol62-dual-20261124-r1/studio/planning_guidance.py'))
 assert G['RUNTIME_FEASIBILITY_BRIEF']==prior['RUNTIME_FEASIBILITY_BRIEF']+G['OUTPUT_FEASIBILITY_BRIEF']+G['FIRST_ROUND_DIAGNOSTIC_BRIEF']+G['V60_CNA_DEVELOPMENT_BRIEF']+G['V62_REFERENCE_SCREEN_BRIEF']+G['NUMPY_COMPATIBILITY_BRIEF']
 assert 'candidate.py' not in G['OUTPUT_FEASIBILITY_BRIEF']

def test_round_one_diagnostics_are_bound_and_keep_prior_contract():
 evidence=json.loads((R/'evidence/round-incident.json').read_text())
 for source in evidence['sources']:
  assert hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()==source['sha256']
 facts=evidence['model_facts']
 assert json.dumps(facts,separators=(',',':'),allow_nan=False) in G['FIRST_ROUND_DIAGNOSTIC_BRIEF']
 probe=facts['paired_history_probe']
 assert probe['reported_omitted_energy_first_clone']==0
 assert probe['actual_fit_omitted_energy_first_clone']>0.5
 assert abs(probe['reference_attenuation_on_same_fit_first_clone']-0.5)<abs(probe['candidate_score_first_clone']-0.5)
 controls=facts['paired_no_cna_controls']
 assert controls['cases']==6 and not controls['negative_controls_passed_inferred']
 assert all(row['inferred']>row['supplied']>0.10 for row in controls['altered_fraction_mean'].values())
 prior=runpy.run_path(str(R.parent/'cna-wgd-output-evidence-20261124-r1/studio/planning_guidance.py'))
 assert G['RUNTIME_FEASIBILITY_BRIEF']==prior['RUNTIME_FEASIBILITY_BRIEF']+G['FIRST_ROUND_DIAGNOSTIC_BRIEF'] + G['V60_CNA_DEVELOPMENT_BRIEF']+G['V62_REFERENCE_SCREEN_BRIEF']+G['NUMPY_COMPATIBILITY_BRIEF']
 assert 'candidate.py' not in G['FIRST_ROUND_DIAGNOSTIC_BRIEF']
 wgd=facts['wgd_development_partition_diagnostic']
 assert wgd['scored_clones']==0 and wgd['planned_clones']==144
 assert wgd['supplied']['cases_largest_group_mixes_all_three_truth_lineages']==21
 assert wgd['supplied']['pure_tumour_assignment_fraction']>0.8
 assert wgd['supplied']['max_iou']<wgd['clone_match_minimum_iou']
 assert wgd['inferred']['max_iou']<wgd['clone_match_minimum_iou']
 assert facts['real_development_transfer_diagnostic']['supplemental_noninferiority'] is False



def test_complete_contract_preserved_and_callbacks_restored_on_failure():
 original=campaign.campaign_candidate_contract
 archive,prompt=campaign.archive_context,campaign.manager_request_prompt
 base=original(cohort_policy(),600,{'cpu_limit':2,'memory_limit':'6g'})
 with pytest.raises(RuntimeError,match='fixture'):
  with G['install'](campaign):
   assert campaign.campaign_candidate_contract(cohort_policy(),600,{'cpu_limit':2,'memory_limit':'6g'})==base+LEGACY_BRIEF
   with scope(EFFICIENT):
    contract=campaign.campaign_candidate_contract(cohort_policy(),600,{'cpu_limit':2,'memory_limit':'6g'})
    assert contract.startswith(base+BRIEF+G['ZERO_DEPTH_DIAGNOSTIC_GUIDANCE'])
    assert 'The collector retains up to 16 distinct valid diagnostic records' in contract
   with G['install'](campaign):
    assert campaign.campaign_candidate_contract(cohort_policy(),600,{'cpu_limit':2,'memory_limit':'6g'}).startswith(base)
   raise RuntimeError('fixture')
 assert campaign.campaign_candidate_contract is original
 assert campaign.archive_context is archive and campaign.manager_request_prompt is prompt

def test_actual_parent_campaign_delivers_to_design_developer_and_review(framework,monkeypatch):
 root,config,roles,_=framework
 config['max_rounds']=1
 original=campaign.DeepAgentsWorker.run
 observed=[]
 def capture(self,role,prompt,*args,**kwargs):
  if role in {'experiment_manager','developer','code_reviewer'}:
   if role=='developer':
    assert kwargs['initial_files']['development_task.md'].count(LEGACY_BRIEF)==1
    assert 'development_task.md' in prompt
   else:assert prompt.count(LEGACY_BRIEF)==1
   observed.append(role)
  return original(self,role,prompt,*args,**kwargs)
 monkeypatch.setattr(campaign.DeepAgentsWorker,'run',capture)
 with G['install'](campaign):
  result=campaign.run_campaign(root,config,'runtime-feedback-fixture')
 assert result['status']=='not_qualified'
 assert set(observed)=={'experiment_manager','developer','code_reviewer'}

@pytest.mark.parametrize('role',['experiment_manager','performance_analyst','developer','code_reviewer','idea_generator'])
@pytest.mark.parametrize('backend',['native','json_action'])
def test_actual_model_payload_keeps_full_incident_after_summarization(tmp_path,monkeypatch,role,backend):
 import deepagents.middleware.summarization as sm
 original=sm.compute_summarization_defaults
 def defaults(model):
  d=original(model);d.update(trigger=('tokens',100),keep=('messages',1));return d
 monkeypatch.setattr(sm,'compute_summarization_defaults',defaults)
 monkeypatch.setenv('LLM_API_KEY','offline-test-key')
 p=Provider(tmp_path/'ledger',unrestricted=True,max_input_characters=None)
 p.engineering_limits=EFFICIENT
 tool,artifacts,args,initial,prompt=inputs_for(role)
 with scope(EFFICIENT), G['install'](campaign):contract=campaign.campaign_candidate_contract(cohort_policy(),600,{'cpu_limit':2,'memory_limit':'6g'})
 prompt+='\nAuthoritative task contract:\n'+contract
 counts={'summary':0,'work':0}
 def reply(payload):
  if not payload.get('instructions') and not payload.get('tools'):
   counts['summary']+=1
   return text_response('Compact fixture summary omits original task and incident.')
  counts['work']+=1
  users=[x['content'] for x in payload['input'] if isinstance(x,dict) and x.get('role')=='user' and isinstance(x.get('content'),str)]
  assert any(prompt in u and BRIEF in u for u in users)
  if counts['work']==1:return tool_response(backend,'read_file',{'file_path':'/'+next(iter(initial))},'read')
  return tool_response(backend,tool,args,'submit')
 monkeypatch.setattr(p,'_transport',reply)
 with p.role_budget(role,max_requests=12,timeout_seconds=60):
  result=DeepAgentsWorker(p,backend,explicit_submission=True).run(role,prompt,tmp_path/'work',required_artifacts=artifacts,initial_files=initial)
 assert counts['summary']>=1 and counts['work']==2
 assert any(x.get('pinned_task_restored') for x in result.audit['effective_model_bindings'])

def test_fresh_campaign_receives_operational_facts_without_parent_source(denovo):
 root,config,roles,_,inspected,_=denovo
 config['max_rounds']=1
 with G['install'](campaign):
  result=campaign.run_campaign(root,config,'runtime-fresh-fixture')
 assert result['status']=='not_qualified',result
 target=[(role,prompt,files) for role,prompt,files,_ in inspected if role in {'idea_generator','developer','code_reviewer'}]
 assert {'idea_generator','developer','code_reviewer'} <= {role for role,_,_ in target}
 for role,prompt,files in target:
  if role=='developer':body=files['development_task.md']
  elif role=='idea_generator':body=files['task_contract.md'];assert 'task_contract.md' in prompt
  else:body=prompt if LEGACY_BRIEF in prompt else files['task_contract.md']
  assert body.count(LEGACY_BRIEF)==1
 assert all(files['candidate.py']=='' for role,_,files in target if role=='developer')
 assert 'PRIOR_SOURCE_MUST_NEVER_ENTER_DENOVO' not in json.dumps(inspected)


def test_runtime_numpy_failure_and_public_parser_are_exactly_bound():
 evidence=json.loads((R/'evidence/numpy-api-incident.json').read_text())
 for source in evidence['sources']:
  assert hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()==source['sha256']
 facts=evidence['model_facts']
 assert facts['numpy_version']=='2.5.3'
 assert facts['removed_private_api']=='numpy.lib.format._read_array_header'
 assert facts['original_exit']==facts['forensic_replay_exit']==1
 assert facts['public_header_probe_exit']==0 and facts['public_npy_headers_parsed']==20
 assert facts['observed_npy_versions']=={'(1, 0)':20}
 assert json.dumps(facts,separators=(',',':'),allow_nan=False) in G['NUMPY_COMPATIBILITY_BRIEF']
 prior=runpy.run_path(str(R.parent/'cna-wgd-round-evidence-20261124-r3/studio/planning_guidance.py'))
 assert G['RUNTIME_FEASIBILITY_BRIEF']==prior['RUNTIME_FEASIBILITY_BRIEF']+G['V60_CNA_DEVELOPMENT_BRIEF']+G['V62_REFERENCE_SCREEN_BRIEF']+G['NUMPY_COMPATIBILITY_BRIEF']
