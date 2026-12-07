import copy,itertools,runpy
from pathlib import Path
import numpy as np
import pytest
from bioalgo import wgd_task as w
profile=runpy.run_path('/opt/bioalgo/cna_wgd_agent/tests/test_simulation_human.py')['profile']

@pytest.fixture
def compact(profile,tmp_path):
 return w.prepare_panel(profile,tmp_path/'compact',seeds=[18,19,20],split='development',spots=80)

def test_three_seed_development_retains_all_strata(compact):
 assert len(compact['cases'])==72
 assert w.verify_panel(compact)==compact
 regular=[c for c in compact['cases'] if c['stratum']=='distributional']
 expected=set(itertools.product([18,19,20],['empirical_nb','empirical_resample'],['none','ancestral','branch_2','branch_3'],['supplied','inferred']))
 assert len(regular)==48 and {(c['seed'],c['family'],c['wgd_regime'],c['reference_mode']) for c in regular}==expected
 assert {c['scenario'] for c in regular}=={'mixed'}
 assert len([c for c in compact['cases'] if c['stratum']=='exact_input_ambiguity'])==24
 assert all(any(t['truth'] for t in c['truth_targets']) and any(not t['truth'] for t in c['truth_targets']) for c in regular if c['wgd_regime'].startswith('branch_'))
 for mutate in ['missing_branch','relabel_evaluation','wrong_recipe','duplicate_seed','missing_reference','wrong_ambiguity_family']:
  altered=copy.deepcopy(compact)
  if mutate=='missing_branch':altered['cases']=[c for c in altered['cases'] if c['wgd_regime']!='branch_3']
  elif mutate=='relabel_evaluation':altered['split']='evaluation';altered['recipe']=w.panel_recipe('evaluation')
  elif mutate=='wrong_recipe':altered['recipe']['scenarios']=['mixed','cna']
  elif mutate=='duplicate_seed':altered['seeds'].append(18)
  elif mutate=='missing_reference':altered['cases']=[c for c in altered['cases'] if c['reference_mode']=='supplied']
  else:
   for c in altered['cases']:
    if c['stratum']=='exact_input_ambiguity':c['family']='empirical_nb'
  with pytest.raises(ValueError):w.verify_panel(altered)

def test_qualification_identical_to_previous_full_recipe(profile,tmp_path):
 legacy=runpy.run_path('/opt/bioalgo/runtime/releases/cna-wgd-subclone-20261108-r1/workflow/wgd_task.py',run_name='bioalgo._legacy_wgd_test')
 previous=legacy['prepare_panel'](profile,tmp_path/'previous',seeds=[29],split='evaluation',spots=80)
 current=w.prepare_panel(profile,tmp_path/'current',seeds=[29],split='evaluation',spots=80)
 assert len(current['cases'])==56 and current['policy']==previous['policy']
 w.verify_panel(current)
 assert current['recipe']=={'id':'full-qualification-v2','scenarios':['cna','mixed','low_depth']}
 assert [c['id'] for c in current['cases']]==[c['id'] for c in previous['cases']]
 for before,after in zip(previous['cases'],current['cases']):
  assert before['truth_targets']==after['truth_targets']
  for field in ['observation','truth']:
   mb,ab=w.load_arrays(before[field+'_manifest']);ma,aa=w.load_arrays(after[field+'_manifest'])
   assert ma==mb and set(aa)==set(ab)
   for k in aa:assert np.array_equal(aa[k],ab[k]),(after['id'],field,k)
 assert legacy['aggregate'](legacy_test_rows())==w.aggregate(legacy_test_rows())

def legacy_test_rows():
 # Same existing score fixtures, so scheduling cannot alter score/gate semantics.
 return runpy.run_path(str(Path(__file__).with_name('test_wgd_task.py')))['rows']()

def test_invalid_split_creates_no_panel(profile,tmp_path):
 target=tmp_path/'invalid'
 with pytest.raises(ValueError):w.prepare_panel(profile,target,seeds=[1],split='train')
 assert not target.exists()
