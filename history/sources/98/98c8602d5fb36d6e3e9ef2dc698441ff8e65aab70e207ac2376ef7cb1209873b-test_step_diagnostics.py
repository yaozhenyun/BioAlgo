from pathlib import Path
import json,sys,hashlib,copy
import numpy as np
import pytest
from PIL import Image
from bioalgo import step_diagnostics as sd,analyst_vision as av
from bioalgo.feedback_paging import feedback_initial_files,restore_feedback
ROOT=Path('/opt/bioalgo');R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'cna_wgd_agent/tests'))
from test_analysis_submission import provider_for,tool_response,bound_tools,ALLOWED_TOOLS
from bioalgo.workers import DeepAgentsWorker
from test_copykat_campaign_flow import framework
from test_copykat_multimodal_campaign import multimodal
from bioalgo import copykat_campaign as campaign

def truth():
 return {'clone_ids':np.arange(3),'clone_labels':np.array([0,0,1,1,2,2,1]),'pure_mask':np.array([1,1,1,1,1,1,0],bool)}

def test_reference_quality_and_removed_contamination():
 f=np.array([[1,0],[.8,.2],[.6,.4],[0,1]])
 r=sd.reference_diagnostics(f,np.array([1,1,0,0],bool),np.array([1,0,1,0],bool),np.array([0,0,1,1]))
 assert r['selected_high_purity_normal_precision']==1 and r['selected_strict_normal_precision']==.5
 assert r['high_purity_normal_coverage']==1 and r['mean_tumor_contamination']==pytest.approx(.1)
 assert r['removed_supplied']['mean_tumor_contamination']==.4
 assert r['per_section'][1]['selected_spots']==0
 assert r['normal_profile_calibration']['status']=='unknown'

def test_empty_reference_is_unknown_precision_not_zero():
 r=sd.reference_diagnostics(np.eye(2),np.zeros(2,bool),np.zeros(2,bool),np.zeros(2))
 assert r['selected_spots']==0 and r['selected_high_purity_normal_precision'] is None
 assert r['high_purity_normal_coverage']==0 and r['mode']=='inferred'

@pytest.mark.parametrize('bad',[np.array([1,0]),np.array([True])])
def test_bad_reference_contract_rejected(bad):
 with pytest.raises(ValueError):sd.reference_diagnostics(np.eye(2),bad,np.zeros(2,bool),np.zeros(2))

def test_clone_permutation_mixed_and_unidentifiable():
 r=sd.clone_diagnostics(truth(),{'clone_labels':np.array([-1,-1,99,99,42,42,99])},np.ones(7,bool),'no_cna')
 assert r['ari_assigned_only']==r['nmi_assigned_only']==1
 assert r['matched_clones']==2 and r['assignment_coverage']==1
 assert r['mixed_spots']['spots']==1 and r['identifiability']=='not_established_latent_labels_only'

def test_merge_missing_and_normal_contamination_are_visible():
 r=sd.clone_diagnostics(truth(),{'clone_labels':np.array([8,8,8,8,8,8,-1])},np.ones(7,bool),'mixed')
 assert r['matched_clones']==0 and r['unmatched_truth_clones']==2
 assert r['predicted_clones'][0]['normal_pure_spots']==2
 assert r['predicted_clones'][0]['truth_tumor_groups_with_at_least_10pct_of_predicted_pure_group']==[1,2]
 assert r['iou_matrix']==[[pytest.approx(1/3)],[pytest.approx(1/3)]]

def test_split_and_partial_assignment_coverage():
 r=sd.clone_diagnostics(truth(),{'clone_labels':np.array([-1,-1,7,8,9,-1,7])},np.array([1,1,1,1,0,1,1],bool),'mixed')
 assert r['assignment_coverage']==.5
 assert r['truth_clones'][0]['predicted_groups_with_at_least_10pct_of_clone']==[7,8]
 assert r['extra_predicted_clones']==1

def test_no_prediction_groups():
 r=sd.clone_diagnostics(truth(),{'clone_labels':np.full(7,-1)},np.zeros(7,bool),'mixed')
 assert r['assignment_coverage']==0 and r['ari_assigned_only'] is None
 assert r['matched_clones']==0 and r['extra_predicted_clones']==0

def test_cna_fixed_domain_does_not_reward_missing_calls():
 obs={'count_mask':np.ones((3,3),bool),'reference_mask':np.array([1,0,0],bool)}
 t={'relative_signal':np.array([[0,0,0],[-1,0,1],[-1,0,1.]]),'clone_ids':np.array([0,1]),'clone_labels':np.array([0,1,1]),'pure_mask':np.ones(3,bool)}
 p={'relative_cna':t['relative_signal'].copy(),'callable_mask':np.ones((3,3),bool)}
 r=sd.cna_diagnostics(obs,t,p,np.ones((3,3),bool));g=r['groups'][1]
 assert g['eligible_entries']==6 and g['rmse_called_only']==0 and g['metrics_fixed_domain'] is not None
 p['callable_mask'][1,0]=False
 g=sd.cna_diagnostics(obs,t,p,np.ones((3,3),bool))['groups'][1]
 assert g['metrics_fixed_domain'] is None and g['coverage']==pytest.approx(5/6)
 assert g['rmse_called_only']==0

@pytest.mark.parametrize('phase,code',[('evaluation','a'),('development','b')])
def test_excludes_qualification_and_wrong_candidate(tmp_path,monkeypatch,phase,code):
 monkeypatch.setattr(sd,'inputs',lambda *_:pytest.fail('Must not read excluded measurement'))
 r=sd.build({'phase':phase,'candidate':{'code_sha256':code}}, {'id':'new','code_sha256':'a'},tmp_path)
 assert r['packet']['status']=='not_measured' and not r['packet']['cases']

def test_wrong_application_identity_is_unavailable_not_prior_scores(tmp_path):
 c={'id':'new','code_sha256':'a'}
 m={'phase':'development','candidate':c,'batch':{'rows':[{'id':'x','application':{'status':'completed','candidate_sha256':'b'}}]}}
 r=sd.build(m,c,tmp_path)
 assert r['packet']['coverage']=={'planned':1,'evaluated':0,'unavailable':1}
 assert json.loads((tmp_path/'collection-errors.json').read_text())[0]['detail']=='Candidate binding mismatch'

def make_images(tmp_path):
 original=tmp_path/'original';original.mkdir()
 inventory=[]
 for i,kind in enumerate(['wgd','cna_heatmap','cna_heatmap','accuracy']):
  p=original/f'f{i}.png';Image.new('RGB',(64,64),(i*40,20,50)).save(p)
  inventory.append({'id':str(i),'file':p.name,'sha256':sd.digest(p),'type':kind})
 mf=original/'manifest.json';sd.write(mf,{'candidate_id':'x','figure_inventory':inventory,'cases':[{'kind':'simulation','figures':[inventory[1]]},{'kind':'real','figures':[inventory[2]]}]})
 report={'manifest':str(mf),'manifest_sha256':sd.digest(mf)}
 step=tmp_path/'step';step.mkdir();figs=[]
 for i,mode in enumerate(['supplied','inferred']):
  p=step/f's{i}.png';Image.new('RGB',(64,64),(20,i*40,90)).save(p)
  figs.append({'id':f's{i}','file':p.name,'sha256':sd.digest(p),'type':'stepwise_diagnostic','case_id':'wgd-'+mode,'reference_mode':mode})
 mf=step/'figure-manifest.json';sd.write(mf,{'identity':{'candidate_id':'x','candidate_sha256':'a'},'figures':figs})
 return report,{'manifest':str(mf),'manifest_sha256':sd.digest(mf)},{'candidate_id':'x','code_sha256':'a'}

def test_images_preserve_original_four_add_two_bind_and_attach(tmp_path):
 report,step,identity=make_images(tmp_path)
 old=av.prepare(report,identity,tmp_path/'old');new=av.prepare(report,identity,tmp_path/'new',stepwise_report=step)
 assert len(old['images'])==4 and len(new['images'])==6
 assert [x['sha256'] for x in old['images']]==[x['sha256'] for x in new['images'][:4]]
 inputs,receipt=av.attach([],new);assert receipt['image_count']==6
 assert sum(c['type']=='input_image' for c in inputs[-1]['content'])==6
 Path(new['images'][-1]['path']).write_bytes(b'tampered')
 with pytest.raises(ValueError,match='image changed'):av.attach([],new)

def test_step_image_wrong_identity_and_source_tamper_rejected(tmp_path):
 report,step,identity=make_images(tmp_path)
 with pytest.raises(ValueError,match='identity mismatch'):av.prepare(report,{**identity,'code_sha256':'b'},tmp_path/'out',stepwise_report=step)
 p=Path(step['manifest']).parent/'s0.png';p.write_bytes(b'tampered')
 with pytest.raises(ValueError,match='integrity'):av.prepare(report,identity,tmp_path/'out2',stepwise_report=step)

@pytest.mark.parametrize('backend',['native','json_action'])
def test_real_analyst_reads_stepwise_pages_preserves_old_feedback_and_six_images(tmp_path,monkeypatch,backend):
 report,step,identity=make_images(tmp_path)
 packet=av.prepare(report,identity,tmp_path/'images',stepwise_report=step)
 feedback={'old_metric':.42,'stepwise_diagnostics':{'marker':'evaluator-step-fixture','cases':[{'i':i,'v':'x'*100} for i in range(50)]}}
 initial=feedback_initial_files(feedback,max_bytes=2000)
 assert restore_feedback(initial)==feedback
 provider=provider_for(tmp_path,monkeypatch,request_limit=4);calls=[]
 rootpage=next(n for n,s in initial.items() if n!='feedback.json' and 'evaluator-step-fixture' in s)
 detail=next(n for n,s in initial.items() if n!='feedback.json' and '"i":0' in s)
 def transport(payload):
  calls.append(payload);text=json.dumps(payload['input'])
  assert bound_tools(payload,backend)==ALLOWED_TOOLS|{'read_json'}
  assert 'ADDITIONAL STEPWISE DIAGNOSIS' in text
  assert sum(c.get('type')=='input_image' for x in payload['input'] if isinstance(x.get('content'),list) for c in x['content'])==6
  if len(calls)==1:return tool_response(backend,'read_file',{'file_path':'/feedback.json'},'r1')
  if len(calls)==2:
   assert 'old_metric' in text
   return tool_response(backend,'read_file',{'file_path':'/'+rootpage},'r2')
  if len(calls)==3:
   assert 'evaluator-step-fixture' in text
   return tool_response(backend,'read_file',{'file_path':'/'+detail},'r3')
  assert 'xxxxxxxxxx' in text
  return tool_response(backend,'submit_analysis',{'content':'Existing metrics retained. Normal-reference, partition, CNA and WGD diagnostics are descriptive; causes unverified.'},'s')
 monkeypatch.setattr(provider,'_transport',transport)
 result=DeepAgentsWorker(provider,backend,explicit_submission=True).run('performance_analyst','Keep original diagnosis.\n'+sd.INSTRUCTIONS,tmp_path/'worker',required_artifacts=['analysis.md'],initial_files=initial,vision_packet=packet)
 assert Path(result.workspace,'analysis.md').exists() and provider.request_count==4

@pytest.mark.parametrize('enabled',[False,True])
def test_actual_campaign_adds_diagnostics_without_gate_or_role_change(multimodal,monkeypatch,enabled):
 f=multimodal;f.config['stepwise_diagnostics']=enabled
 calls=[];analyses=[];old=campaign.DeepAgentsWorker.run
 realbuild=sd.build
 def capture(m,c,out,**kwargs):
  calls.append((m['phase'],c['id']))
  return realbuild(m,c,out,**kwargs)
 monkeypatch.setattr(sd,'build',capture)
 def worker(self,role,prompt,*args,**kwargs):
  if role=='performance_analyst':
   packet=restore_feedback({k:v for k,v in kwargs['initial_files'].items() if k.startswith('feedback.')})
   analyses.append(packet)
   assert ('ADDITIONAL STEPWISE DIAGNOSIS' in prompt)==enabled
   assert ('stepwise_diagnostics' in packet)==enabled
  return old(self,role,prompt,*args,**kwargs)
 monkeypatch.setattr(campaign.DeepAgentsWorker,'run',worker)
 result=campaign.run_campaign(f.root,f.config,'step-campaign')
 assert result['status']=='qualified' and result['rounds']==2 and len(f.replays)==12
 assert len(analyses)==1
 assert calls==([('development','round-001'),('development','round-002')] if enabled else [])

def test_registered_regression_membership_does_not_admit_fresh_qualification(tmp_path,monkeypatch):
 from bioalgo import evaluators
 obs=tmp_path/'obs.json';truthp=tmp_path/'truth.json';pred=tmp_path/'pred.json'
 for p in (obs,truthp,pred):p.write_text('{}')
 row={'observation_manifest':str(obs),'truth_manifest':str(truthp),
      'application':{'status':'completed','candidate_sha256':'a','observation_manifest_sha256':sd.digest(obs),'prediction':str(pred)}}
 monkeypatch.setattr(evaluators,'validate_bundle',lambda *a:({'origin':'simulation'},{'spot_ids':np.arange(2)},{},{},{'split':'evaluation'},{}))
 with pytest.raises(ValueError,match='Only development'):sd.case_diagnostics(row,'a')
 binding={(str(truthp.resolve()),str(obs.resolve())):sd.digest(truthp)}
 result,_=sd.case_diagnostics(row,'a',development_bindings=binding)
 assert result['status']=='unsupported'
 truthp.write_text('{"changed":true}')
 with pytest.raises(ValueError,match='Only development'):sd.case_diagnostics(row,'a',development_bindings=binding)
