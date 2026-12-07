import json,copy,runpy
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pytest
from bioalgo import wgd_task as w
profile=runpy.run_path('/opt/bioalgo/cna_wgd_agent/tests/test_simulation_human.py')['profile']

def rows(prob=None):
 result=[]
 for i in range(8):
  label=bool(i%2);score=(.9 if label else .1) if prob is None else prob
  result.append({'id':str(i),'seed':i//4,'family':'nb','scenario':'cna','stratum':'distributional','pair_group':str(i//2),'status':'evaluated','world_truth':label,'world_score':score,'sections':[]})
 for i in range(2):result.append({'id':'a'+str(i),'seed':1,'family':'nb','scenario':'nonidentifiable','stratum':'exact_input_ambiguity','pair_group':'a','status':'evaluated','world_truth':bool(i),'world_score':.5,'sections':[{'section_id':'q','probability':.5,'truth':bool(i)}]})
 return result

def test_true_agreement_can_pass_and_cna_remains_required():
 good=w.aggregate(rows());assert good['passed']
 cna={'qualified':False,'checks':{'cna':False}}
 joint=w.apply_gate(cna,good,{'output_contract':True});assert not joint['qualified'];assert cna=={'qualified':False,'checks':{'cna':False}}
 assert w.apply_gate({'qualified':True,'checks':{'cna':True}},good,{'output_contract':True})['qualified']

@pytest.mark.parametrize('score',[0.,.5,1.,None])
def test_constant_or_abstaining_cannot_pass(score):
 data=rows(.5)
 for item in data[:8]:item['world_score']=score
 assert not w.aggregate(data)['passed']

def test_class_dropout_not_rewarded():
 data=rows()
 for item in data[:8]:
  if item['world_truth']:item['world_score']=None
 summary=w.aggregate(data);assert not summary['checks']['coverage'];assert not summary['checks']['discrimination']

def test_confident_or_inconsistent_ambiguity_fails():
 data=rows();data[-1]['sections'][0]['probability']=.9
 assert not w.aggregate(data)['checks']['ambiguity']
 for item in data[-2:]:item['sections'][0]['probability']=.9
 assert not w.aggregate(data)['checks']['ambiguity']

def test_no_ambiguity_samples_cannot_pass():assert not w.aggregate(rows()[:8])['checks']['ambiguity']

def test_policy_cannot_be_relaxed_by_config():
 assert w.enabled({'wgd_task':{'version':w.VERSION}})
 assert not w.enabled({})
 with pytest.raises(ValueError):w.enabled({'wgd_task':{'version':w.VERSION,'auroc_min':0}})

@pytest.fixture
def observation(tmp_path):
 np.savez(tmp_path/'obs.npz',section_ids=np.array(['b','a','b']))
 p=tmp_path/'obs.json';p.write_text(json.dumps({'id':'obs','arrays_file':'obs.npz'}));return p

def fake_manifest(monkeypatch,arrays,meta=None):
 @contextmanager
 def opened(path):yield ({'observation_id':'obs','wgd_unit':'section',**(meta or {})},arrays)
 monkeypatch.setattr('bioalgo.artifact_storage.open_array_manifest',opened)

def test_alignment_not_sort_assumption(monkeypatch,observation):
 fake_manifest(monkeypatch,{'wgd_section_ids':np.array(['b','a']),'wgd_score':np.array([.9,.1])})
 result=w.prediction(observation,'ignored');assert [r['probability'] for r in result['sections']]==[.1,.9]

@pytest.mark.parametrize('ids,scores',[( ['a','a'],[.1,.2]),(['x','a'],[.1,.2]),(['a','b'],[np.inf,.2]),(['a','b'],[-.01,.2]),(['a','b'],[1.1,.2]),(['a','b'],[0,1])])
def test_bad_wgd_arrays_rejected(monkeypatch,observation,ids,scores):
 fake_manifest(monkeypatch,{'wgd_section_ids':np.array(ids),'wgd_score':np.array(scores)})
 with pytest.raises(ValueError):w.prediction(observation,'ignored')

def test_explicit_nan_is_supported_abstention(monkeypatch,observation):
 fake_manifest(monkeypatch,{'wgd_section_ids':np.array(['a','b']),'wgd_score':np.array([np.nan,.5])})
 result=w.prediction(observation,'ignored');assert result['status']=='valid';assert result['sections'][0]['probability'] is None

def test_missing_module_explicit(monkeypatch,observation):
 fake_manifest(monkeypatch,{});assert w.prediction(observation,'ignored')['status']=='unsupported'

def test_wrong_observation_rejected(monkeypatch,observation):
 fake_manifest(monkeypatch,{},meta={'observation_id':'other'})
 with pytest.raises(ValueError):w.prediction(observation,'ignored')

def test_panel_is_balanced_coupled_and_bound(profile,tmp_path):
 panel=w.prepare_panel(profile,tmp_path/'panel',seeds=[18],split='development',spots=80)
 assert w.verify_panel(panel)==panel
 altered=copy.deepcopy(panel);altered['cases'].pop()
 with pytest.raises(ValueError):w.verify_panel(altered)
 p=Path(panel['cases'][0]['truth_manifest']);p.write_text(p.read_text()+' ')
 with pytest.raises(ValueError):w.verify_panel(panel)

def test_render_and_sample_wgd(monkeypatch,tmp_path):
 from bioalgo.round_visualization import render_round_report
 from bioalgo.analyst_vision import prepare
 summary=w.aggregate(rows());report=w.render_report(render_round_report,tmp_path/'figures',candidate_id='test',feedback={'wgd':summary,'gates':{'checks':{}}})
 manifest=json.loads(Path(report['manifest']).read_text());assert manifest['measured_summary']['wgd']==summary
 assert manifest['figure_inventory'][-1]['type']=='wgd'
 assert 'wgd-summary.png' in Path(report['index_html']).read_text()
 packet=prepare(report,{'candidate_id':'test'},tmp_path/'images');assert packet['images'][0]['type']=='wgd';assert len(packet['images'])<=4

def test_joint_merit_legacy_and_tradeoff():
 base=lambda gate:(.8,-.1)
 assert w.joint_merit({'checks':{}},base)==(.8,-.1)
 good=w.apply_gate({'qualified':False,'checks':{'cna':False}},w.aggregate(rows()))
 bad=w.apply_gate({'qualified':False,'checks':{'cna':False}},w.aggregate(rows(.5)))
 assert w.joint_merit(good,base)>w.joint_merit(bad,base)
