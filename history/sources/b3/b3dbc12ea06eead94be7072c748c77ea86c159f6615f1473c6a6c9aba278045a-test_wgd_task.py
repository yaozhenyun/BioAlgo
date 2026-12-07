import copy,json,runpy
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pytest
from bioalgo import wgd_task as w
profile=runpy.run_path('/opt/bioalgo/cna_wgd_agent/tests/test_simulation_human.py')['profile']

def rows(prob=None):
 result=[]
 for ref in ['supplied','inferred']:
  for regime,truths in [('none',[False,False,False]),('ancestral',[True,True,True]),('branch_2',[False,True,True]),('branch_3',[False,False,True])]:
   clones=[{'truth_clone_id':i+1,'truth':v,'predicted_clone_id':10+i,'match_iou':1.,'probability':(.9 if v else .1) if prob is None else prob} for i,v in enumerate(truths)]
   result.append({'id':ref+regime,'seed':1,'family':'nb','scenario':'mixed','stratum':'distributional','pair_group':regime,'reference_mode':ref,'wgd_regime':regime,'status':'evaluated','clones':clones,'predicted_clones':3,'matched_clones':3})
  for label in [False,True]:
   result.append({'id':ref+str(label),'seed':1,'family':'nb','scenario':'nonidentifiable','stratum':'exact_input_ambiguity','pair_group':'amb'+ref,'reference_mode':ref,'wgd_regime':'ancestral' if label else 'none','status':'evaluated','clones':[{'truth':label,'probability':.5}],'partition':[{'members_sha256':'x','probability':.5}],'reference_sha256':'r','predicted_clones':1,'matched_clones':1})
 return result

def test_true_agreement_and_unchanged_cna_gate():
 good=w.aggregate(rows());assert good['passed'];assert good['target_unit']=='clone'
 cna={'qualified':False,'checks':{'cna':False}}
 assert not w.apply_gate(cna,good,{'output_contract':True})['qualified'];assert cna=={'qualified':False,'checks':{'cna':False}}
 assert w.apply_gate({'qualified':True,'checks':{'cna':True}},good,{'output_contract':True})['qualified']

@pytest.mark.parametrize('score',[0.,.5,1.,None])
def test_constant_or_abstaining_cannot_pass(score):
 data=rows()
 for row in data:
  if row['stratum']=='distributional':
   for c in row['clones']:c['probability']=score
 assert not w.aggregate(data)['passed']

def test_missing_positive_clones_stay_in_denominator():
 data=rows()
 for row in data:
  if row['stratum']=='distributional':
   for c in row['clones']:
    if c['truth']:c['probability']=None
 summary=w.aggregate(data);assert not summary['checks']['coverage'];assert not summary['checks']['discrimination']

@pytest.mark.parametrize('failure',['reference','partition','probability','confidence'])
def test_ambiguity_uses_partitions_reference_and_uncertainty(failure):
 data=rows();amb=[x for x in data if x['pair_group']=='ambsupplied']
 if failure=='reference':amb[1]['reference_sha256']='different'
 elif failure=='partition':amb[1]['partition'][0]['members_sha256']='different'
 elif failure=='probability':amb[1]['partition'][0]['probability']=.6
 else:
  for row in amb:row['partition'][0]['probability']=.9
 assert not w.aggregate(data)['checks']['ambiguity']

def test_reference_free_and_partial_wgd_each_required():
 for subset,key in [(lambda r:r['reference_mode']=='inferred','reference_conditions'),(lambda r:r['wgd_regime'].startswith('branch_'),'partial_wgd')]:
  data=rows()
  for row in data:
   if row['stratum']=='distributional' and subset(row):
    for c in row['clones']:c['probability']=.5
  assert not w.aggregate(data)['checks'][key]

def test_excess_spurious_clones_fail_recovery():
 data=rows()
 for r in data:r['predicted_clones']=30
 assert not w.aggregate(data)['checks']['clone_recovery']

def test_policy_is_version_bound():
 assert w.enabled({'wgd_task':{'version':w.VERSION}});assert not w.enabled({})
 with pytest.raises(ValueError):w.enabled({'wgd_task':{'version':w.VERSION,'auroc_min':0}})
 with pytest.raises(ValueError):w.enabled({'wgd_task':{'version':'joint-cna-wgd-v1'}})

def observation_arrays():
 return {'spot_ids':np.array(['a','b','c','d','e','f','g']), 'section_ids':np.array(['s']*7), 'reference_mask':np.array([1,0,0,0,0,0,0],bool)}

def predicted():
 return {'wgd_clone_ids':np.array([20,10,30]),'wgd_score':np.array([.9,.1,np.nan]),'clone_labels':np.array([-1,10,10,20,20,30,30]),'normal_reference_mask':np.array([1,0,0,0,0,0,0],bool)}

def test_valid_abstention_and_arbitrary_clone_ids():
 result=w.validate_arrays(observation_arrays(),predicted(),{'wgd_unit':'clone'})
 assert [x['clone_id'] for x in result]==[20,10,30];assert result[-1]['probability'] is None

@pytest.mark.parametrize('field,value',[
 ('wgd_clone_ids',np.array([10,10,30])),('wgd_clone_ids',np.array([10,20,99])),
 ('wgd_clone_ids',np.array(['20','10','30'])),('wgd_score',np.array([0,1,1])),
 ('wgd_score',np.array([np.inf,.2,.3])),('wgd_score',np.array([-.1,.2,.3])),
 ('wgd_score',np.array([1.1,.2,.3])),('wgd_score',np.ones(7)*.5),
 ('clone_labels',np.array([-1,10,10,20,20,30,99])),
 ('normal_reference_mask',np.array([0,1,0,0,0,0,0],bool)),
 ('normal_reference_mask',np.zeros(7,bool)),('normal_reference_mask',np.array([1,0,0,0,0,0,0])),
 ('wgd_section_ids',np.array(['s']))])
def test_bad_contract_rejected(field,value):
 data=predicted();data[field]=value
 with pytest.raises(ValueError):w.validate_arrays(observation_arrays(),data,{'wgd_unit':'clone'})

def test_inferred_reference_and_no_identifiable_normal():
 obs=observation_arrays();obs['reference_mask'][:]=False;data=predicted()
 w.validate_arrays(obs,data,{'wgd_unit':'clone'})
 data['normal_reference_mask'][:]=False
 with pytest.raises(ValueError):w.validate_arrays(obs,data,{'wgd_unit':'clone'})
 data['wgd_score'][:]=np.nan
 assert all(x['probability'] is None for x in w.validate_arrays(obs,data,{'wgd_unit':'clone'}))

def test_reference_spot_cannot_be_tumor_clone():
 data=predicted();data['clone_labels'][0]=10
 with pytest.raises(ValueError):w.validate_arrays(observation_arrays(),data,{'wgd_unit':'clone'})

def truth_arrays():
 return {'clone_ids':np.arange(4),'wgd_clone':np.array([False,False,True,True]),'clone_labels':np.array([0,1,1,2,2,3,3]),'pure_mask':np.ones(7,bool)}

def test_matching_is_label_invariant_and_does_not_use_wgd_scores():
 t=truth_arrays();p=predicted();result=w.match_truth(t,p)
 assert [r['predicted_clone_id'] for r in result]==[10,20,30]
 assert [r['truth'] for r in result]==[False,True,True]
 p['wgd_score']=1-p['wgd_score'];again=w.match_truth(t,p)
 assert [r['predicted_clone_id'] for r in again]==[10,20,30]

def test_merged_missed_and_false_normal_clones_are_penalized():
 p=predicted();p['clone_labels'][p['clone_labels']!=-1]=20;p['wgd_clone_ids']=np.array([20]);p['wgd_score']=np.array([.9])
 result=w.match_truth(truth_arrays(),p)
 assert all(x['probability'] is None for x in result)
 p=predicted();p['clone_labels'][p['clone_labels']==30]=-1;p['wgd_clone_ids']=np.array([20,10]);p['wgd_score']=np.array([.9,.1])
 result=w.match_truth(truth_arrays(),p);assert len(result)==3 and result[-1]['probability'] is None

@pytest.fixture
def observation(tmp_path):
 np.savez(tmp_path/'obs.npz',**observation_arrays());p=tmp_path/'obs.json';p.write_text(json.dumps({'id':'obs','arrays_file':'obs.npz'}));return p

def fake_manifest(monkeypatch,arrays,meta=None):
 @contextmanager
 def opened(path):yield ({'observation_id':'obs','wgd_unit':'clone',**(meta or {})},arrays)
 monkeypatch.setattr('bioalgo.artifact_storage.open_array_manifest',opened)

def test_prediction_partition_invariant_to_id_permutation(monkeypatch,observation):
 p=predicted();fake_manifest(monkeypatch,p);a=w.prediction(observation,'ignored')
 p['wgd_clone_ids']+=100;p['clone_labels']=np.where(p['clone_labels']>=0,p['clone_labels']+100,-1)
 fake_manifest(monkeypatch,p);b=w.prediction(observation,'ignored')
 assert a['partition']==b['partition'];assert a['reference_sha256']==b['reference_sha256']

def test_wrong_observation_and_missing_module(monkeypatch,observation):
 fake_manifest(monkeypatch,{});assert w.prediction(observation,'ignored')['status']=='unsupported'
 fake_manifest(monkeypatch,{}, {'observation_id':'other'})
 with pytest.raises(ValueError):w.prediction(observation,'ignored')

@pytest.fixture(scope='function')
def panel(profile,tmp_path):return w.prepare_panel(profile,tmp_path/'panel',seeds=[18],split='development',spots=80)

def test_panel_bound_paired_and_partial(panel):
 assert len(panel['cases'])==56;assert w.verify_panel(panel)==panel
 for c in panel['cases']:
  if c['wgd_regime'].startswith('branch_'):
   labels=[x['truth'] for x in c['truth_targets']];assert any(labels) and not all(labels)
 altered=copy.deepcopy(panel);altered['cases'].pop()
 with pytest.raises(ValueError):w.verify_panel(altered)
 p=Path(panel['cases'][0]['truth_manifest']);p.write_text(p.read_text()+' ')
 with pytest.raises(ValueError):w.verify_panel(panel)

def test_failed_execution_has_truth_denominators(panel):
 rows=[w.score_case(c,{'status':'failed'}) for c in panel['cases']]
 report=w.aggregate(rows);assert report['metrics']['clones_planned']==144;assert report['metrics']['clone_coverage']==0;assert not report['passed']

def test_live_assembly_roundtrip_and_real_summary(profile,tmp_path):
 from bioalgo.wgd_simulation import generate_human_world
 from bioalgo.live import assemble_prediction
 from bioalgo.artifact_storage import open_array_manifest
 from bioalgo.binning import build_gene_bins
 world=generate_human_world(tmp_path/'world',profile,seed=5,n_spots=80,wgd_event_clones=[3])
 _,obs=w.load_arrays(world['observation_manifest']);_,truth=w.load_arrays(world['truth_manifest'])
 # Explicit oracle fixture for transport/evaluator testing only, never a candidate.
 labels=truth['clone_labels'].copy();labels[labels==0]=-1;ids=np.unique(labels[labels>=0]);scores=np.array([.9 if truth['wgd_clone'][c] else .1 for c in ids])
 bins=build_gene_bins(obs,25);shape=(80,len(bins['bin_ids']))
 raw=tmp_path/'raw.npz';np.savez(raw,relative_cna=np.zeros(shape),callable_mask=np.ones(shape,bool),clone_labels=labels,wgd_clone_ids=ids,wgd_score=scores,normal_reference_mask=obs['reference_mask'])
 manifest=assemble_prediction(world['observation_manifest'],raw,tmp_path/'pred','fixture',origin='orchestration_fixture',io_contract='npz_multimodal_v2',output_resolution='bin')
 with open_array_manifest(manifest) as (m,a):
  from bioalgo.contracts import PredictionBundle
  PredictionBundle.model_validate(m)
  assert m['wgd_unit']=='clone';assert np.array_equal(a['wgd_clone_ids'],ids);assert 'wgd_section_ids' not in a
 real=w.real_summary({'applications':{'q':{'rna':{'status':'completed','prediction':manifest}}}})
 assert real['output_contract'];assert real['sections'][0]['unit']=='clone';assert real['accuracy'] is None
 from bioalgo.evaluators import evaluate_bundle
 assert evaluate_bundle(world['observation_manifest'],world['truth_manifest'],manifest)['E5']['target_unit']=='clone'

def test_render_and_sample_wgd(tmp_path):
 from bioalgo.round_visualization import render_round_report
 from bioalgo.analyst_vision import prepare
 summary=w.aggregate(rows());report=w.render_report(render_round_report,tmp_path/'figures',candidate_id='test',feedback={'wgd':summary,'gates':{'checks':{}}})
 manifest=json.loads(Path(report['manifest']).read_text());assert manifest['measured_summary']['wgd']==summary
 assert 'Subclone' in manifest['figure_inventory'][-1]['title']
 assert 'max section' not in manifest['figure_inventory'][-1]['caption'].lower()
 packet=prepare(report,{'candidate_id':'test'},tmp_path/'images');assert packet['images'][0]['type']=='wgd';assert len(packet['images'])<=4

def test_joint_merit_preserves_cna_base():
 base=lambda g:(.8,-.1);assert w.joint_merit({'checks':{}},base)==(.8,-.1)
 good=w.apply_gate({'qualified':False,'checks':{}},w.aggregate(rows()))
 bad=w.apply_gate({'qualified':False,'checks':{}},w.aggregate(rows(.5)))
 assert w.joint_merit(good,base)>w.joint_merit(bad,base)

@pytest.mark.parametrize('field',['observation_manifest','observation_manifest_sha256'])
def test_prediction_schema_requires_complete_input_binding(field):
 from bioalgo.contracts import PredictionBundle
 data={'id':'p','observation_id':'o','arrays_file':'p.npz','genome_build':'GRCh38','origin':'orchestration_fixture','information_tier':'rna_reference_free'}
 data[field]='source.json' if field=='observation_manifest' else 'a'*64
 with pytest.raises(ValueError):PredictionBundle.model_validate(data)
