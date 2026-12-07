"""Frozen scientific contract for a new CopyKAT-targeted autonomous campaign.

Native CopyKAT scores are not log2 fold changes. Compare correlation and signed
ranking on a baseline-owned fixed domain; never compare native-amplitude RMSE.
This module does not change historical pooled-v4 qualification.
"""
from collections import Counter
from copy import deepcopy
import math

import numpy as np
from sklearn.metrics import roc_auc_score

FAMILIES = ('empirical_nb', 'empirical_resample')
SCENARIOS = ('no_cna', 'cna', 'mixed', 'wgd', 'low_depth',
             'reference_contamination', 'transcriptional', 'batch', 'ambient', 'nonidentifiable')
NEGATIVE_SCENARIOS = frozenset(('no_cna', 'transcriptional', 'nonidentifiable'))
POLICY = {
    'version': 'copykat-autonomy-1',
    'baseline': 'CopyKAT-1.2.5',
    'simulation_families': list(FAMILIES),
    'simulation_scenarios': list(SCENARIOS),
    'simulation_pcc_improvement': .005,
    'simulation_macro_auc_improvement': .005,
    'real_pcc_improvement': .005,
    'real_macro_auc_improvement': .005,
    'real_auc_component_margin': 0.,
    'candidate_full_coverage_min': .95,
    'baseline_domain_coverage_required': 1.,
    'negative_log2_rmse_max': .20,
    'negative_altered_fraction_max': .10,
    'log2_altered_threshold': .25,
    'selection_truth_scope': 'Public P6 aggregate DNA feedback; not independent patient validation',
}


def frozen_policy():
    return deepcopy(POLICY)


def native_metrics(truth_signal, truth_states, prediction):
    """Same entries for every method; undefined metrics stay undefined."""
    truth=np.asarray(truth_signal,dtype=np.float64).ravel()
    states=np.asarray(truth_states).ravel()
    pred=np.asarray(prediction,dtype=np.float64).ravel()
    if not len(truth) or truth.shape!=pred.shape or states.shape!=truth.shape:
        raise ValueError('Nonempty aligned profiles required')
    if not np.isfinite(truth).all() or not np.isfinite(pred).all() or not np.isin(states,[-1,0,1]).all():
        raise ValueError('Finite scores and signed truth states required')
    pcc=float(np.corrcoef(truth,pred)[0,1]) if np.ptp(truth)>0 and np.ptp(pred)>0 else None
    gain=float(roc_auc_score(states==1,pred)) if len(np.unique(states==1))==2 else None
    loss=float(roc_auc_score(states==-1,-pred)) if len(np.unique(states==-1))==2 else None
    return {'PCC':pcc,'Gain_AUC':gain,'Loss_AUC':loss,
            'Macro_AUC':(gain+loss)/2 if gain is not None and loss is not None else None,
            'n_entries':len(truth), 'truth_class_counts':{str(s):int((states==s).sum()) for s in [-1,0,1]}}


def matched_scores(candidate, callable_mask, baseline, baseline_mask, eligible_mask):
    """Candidate may not change the comparison population, even for one entry."""
    candidate,baseline=np.asarray(candidate),np.asarray(baseline)
    called,domain,eligible=map(np.asarray,(callable_mask,baseline_mask,eligible_mask))
    if len({a.shape for a in (candidate,baseline,called,domain,eligible)})!=1:
        raise ValueError('Comparison axes differ')
    if any(a.dtype!=bool for a in (called,domain,eligible)):
        raise ValueError('Boolean comparison masks required')
    domain=domain&eligible
    if not domain.any() or not eligible.any(): raise ValueError('Empty comparison domain')
    if not called[domain].all(): raise ValueError('Candidate drops frozen CopyKAT-called entries')
    if not np.isfinite(baseline[domain]).all() or not np.isfinite(candidate[called&eligible]).all():
        raise ValueError('Nonfinite called prediction')
    return candidate[domain],baseline[domain],{
        'fixed_domain_entries':int(domain.sum()),'eligible_entries':int(eligible.sum()),
        'candidate_called_entries':int((called&eligible).sum()),
        'full_coverage':float((called&eligible).sum()/eligible.sum()),'domain_coverage':1.}


def _finite(value):
    return isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value)


def _valid_metrics(metrics):
    if not isinstance(metrics,dict): return False
    if not _finite(metrics.get('PCC')) or not -1<=metrics['PCC']<=1: return False
    for key in ('Gain_AUC','Loss_AUC','Macro_AUC'):
        if not _finite(metrics.get(key)) or not 0<=metrics[key]<=1: return False
    return math.isclose(metrics['Macro_AUC'],(metrics['Gain_AUC']+metrics['Loss_AUC'])/2,abs_tol=1e-12)


def assess_campaign(simulation_rows, real_result, *, seeds, semantics_passed, policy=None):
    """Fail closed on missing cases, altered policy, undefined positive metrics.

    Rows must contain family/scenario/seed, failure, candidate and CopyKAT metric
    dictionaries, coverage, and negative-control diagnostics in candidate units.
    Mean improvements are calculated per generator family, not pooled by genes.
    """
    policy=frozen_policy() if policy is None else policy
    if policy!=POLICY: raise ValueError('Campaign policy changed from the frozen contract')
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s)!=int or s<0 for s in seeds):
        raise ValueError('Distinct nonnegative seeds required')
    expected={(f,s,q) for f in FAMILIES for s in seeds for q in SCENARIOS}
    keys=[(r.get('family'),r.get('seed'),r.get('scenario')) for r in simulation_rows]
    counts=Counter(keys)
    checks={'complete_panel':set(keys)==expected and all(v==1 for v in counts.values()),
            'no_execution_failures':bool(simulation_rows) and all(r.get('failure','missing') is None for r in simulation_rows),
            'semantics':semantics_passed is True}
    checks['coverage']=bool(simulation_rows) and all(
        _finite(r.get('full_coverage')) and r['full_coverage']>=policy['candidate_full_coverage_min']
        and r.get('domain_coverage')==1. for r in simulation_rows)
    positives=[r for r in simulation_rows if r.get('scenario') not in NEGATIVE_SCENARIOS]
    checks['defined_positive_metrics']=bool(positives) and all(
        _valid_metrics(r.get(method)) for r in positives for method in ('candidate','CopyKAT'))
    negatives=[r for r in simulation_rows if r.get('scenario') in NEGATIVE_SCENARIOS]
    checks['negative_controls']=bool(negatives) and all(
        _finite(r.get('negative_rmse')) and r['negative_rmse']<=policy['negative_log2_rmse_max']
        and _finite(r.get('negative_altered_fraction')) and r['negative_altered_fraction']<=policy['negative_altered_fraction_max']
        for r in negatives)
    improvements={}
    for family in FAMILIES:
        rows=[r for r in positives if r.get('family')==family]
        for metric,minimum in [('PCC',policy['simulation_pcc_improvement']),('Macro_AUC',policy['simulation_macro_auc_improvement'])]:
            defined=bool(rows) and all(_finite(r.get(m,{}).get(metric)) for r in rows for m in ('candidate','CopyKAT'))
            delta=float(np.mean([r['candidate'][metric]-r['CopyKAT'][metric] for r in rows])) if defined else None
            improvements[family+'_'+metric]=delta
            checks[family+'_'+metric]=delta is not None and delta>=minimum
    real_result=real_result or {}
    checks['real_execution']=real_result.get('status')=='completed'
    checks['real_metric_consistency']=all(_valid_metrics(real_result.get(m)) for m in ('candidate','CopyKAT'))
    checks['real_fixed_domain']=real_result.get('domain_coverage')==1. and real_result.get('fixed_domain_verified') is True
    checks['real_coverage']=_finite(real_result.get('full_coverage')) and real_result['full_coverage']>=policy['candidate_full_coverage_min']
    for metric,minimum in [('PCC',policy['real_pcc_improvement']),('Macro_AUC',policy['real_macro_auc_improvement']),
                           ('Gain_AUC',0.),('Loss_AUC',0.)]:
        a,b=[real_result.get(m,{}).get(metric) for m in ('candidate','CopyKAT')]
        checks['real_'+metric]=_finite(a) and _finite(b) and a-b>=minimum
    return {'qualified':all(checks.values()),'checks':checks,'simulation_improvements':improvements,
            'planned_worlds':len(expected),'received_worlds':len(simulation_rows),'policy':policy}
