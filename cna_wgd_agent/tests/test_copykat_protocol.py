from copy import deepcopy
import numpy as np
import pytest

from bioalgo.copykat_protocol import (native_metrics,matched_scores,assess_campaign,
                                     FAMILIES,SCENARIOS,NEGATIVE_SCENARIOS,frozen_policy)


def passing_evidence():
    baseline={'PCC':.5,'Gain_AUC':.7,'Loss_AUC':.7,'Macro_AUC':.7}
    candidate={'PCC':.6,'Gain_AUC':.8,'Loss_AUC':.8,'Macro_AUC':.8}
    rows=[{'family':f,'seed':123,'scenario':s,'failure':None,
           'candidate':dict(candidate),'CopyKAT':dict(baseline),'full_coverage':1.,'domain_coverage':1.,
           'negative_rmse':.05,'negative_altered_fraction':.01} for f in FAMILIES for s in SCENARIOS]
    real={'status':'completed','fixed_domain_verified':True,'domain_coverage':1.,'full_coverage':1.,
          'candidate':candidate,'CopyKAT':baseline}
    return rows,real


def test_native_metrics_are_affine_invariant_without_false_amplitude_comparison():
    truth=np.array([-1.,-1.,0.,0.,1.,1.]); pred=np.array([-.8,-.6,-.2,.1,.8,.5])
    a=native_metrics(truth,truth,pred); b=native_metrics(truth,truth,pred*7+12)
    for k in ('PCC','Gain_AUC','Loss_AUC','Macro_AUC'): assert a[k]==pytest.approx(b[k])
    assert 'rmse' not in a
    neutral=native_metrics(np.zeros(4),np.zeros(4),np.arange(4))
    assert all(neutral[k] is None for k in ('PCC','Gain_AUC','Loss_AUC','Macro_AUC'))


def test_candidate_cannot_drop_a_difficult_baseline_called_entry():
    x=np.ones((3,4)); mask=np.ones_like(x,bool); called=mask.copy(); called[0,0]=False
    with pytest.raises(ValueError,match='drops'):
        matched_scores(x,called,x,mask,mask)
    baseline_mask=mask.copy(); baseline_mask[0,0]=False
    _,_,coverage=matched_scores(x,called,x,baseline_mask,mask)
    assert coverage['fixed_domain_entries']==11
    assert coverage['full_coverage']==pytest.approx(11/12)


def test_full_panel_passes_but_missing_or_duplicate_world_cannot_pass():
    rows,real=passing_evidence()
    assert assess_campaign(rows,real,seeds=[123],semantics_passed=True)['qualified']
    for changed in [rows[1:],rows+[deepcopy(rows[0])]]:
        assert not assess_campaign(changed,real,seeds=[123],semantics_passed=True)['qualified']


@pytest.mark.parametrize('defect',['undefined','coverage','negative','family','real','semantics','failure'])
def test_scientific_and_execution_failures_cannot_be_hidden_by_good_averages(defect):
    rows,real=passing_evidence(); semantics=True
    if defect=='undefined': rows[1]['candidate']['Gain_AUC']=None
    if defect=='coverage': rows[1]['domain_coverage']=.999
    if defect=='negative': rows[0]['negative_rmse']=.3
    if defect=='family':
        for row in rows:
            if row['family']==FAMILIES[1]: row['candidate']['Macro_AUC']=.65
    if defect=='real': real['candidate']['Loss_AUC']=.69
    if defect=='semantics': semantics=False
    if defect=='failure': rows[0]['failure']='timeout'
    assert not assess_campaign(rows,real,seeds=[123],semantics_passed=semantics)['qualified']


def test_policy_cannot_be_weakened_after_seeing_results():
    rows,real=passing_evidence(); policy=frozen_policy(); policy['real_pcc_improvement']=0.
    with pytest.raises(ValueError,match='policy changed'):
        assess_campaign(rows,real,seeds=[123],semantics_passed=True,policy=policy)
