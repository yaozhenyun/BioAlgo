"""Evaluator-owned development diagnostics. Advisory only; no new gates or candidate execution."""
from pathlib import Path
import hashlib,json,html
import numpy as np

VERSION='stepwise-development-v1'
INSTRUCTIONS = """
ADDITIONAL STEPWISE DIAGNOSIS (retain ALL existing analyst duties, decision brief,
proposal tests, source tracing, paired comparisons and CNA signal-preservation review):
Read stepwise_diagnostics in feedback, including its paging references, status,
coverage, case identities and per-case failures. It is evaluator-computed development
diagnostics, separate from candidate_self_reported mechanism diagnostics and all gates.
Add sections for (1) normal-reference selection, (2) clone partition, (3) clone-stratified
CNA, (4) WGD matching -> finite-probability -> discrimination/calibration.
For each: give measured evidence, localized failure, alternative explanations and a
falsifiable next check. Distinguish upstream failure from a downstream causal claim.
A selected reference mask is a calibration subset, not a complete normal-cell classifier.
Do not maximize reference coverage at the expense of purity; -1 labels are normal/mixed/
unresolved/unassigned, not a normal classifier. Pair ARI/NMI with assignment coverage and
unmatched/spurious clone counts; clone IDs are arbitrary. Mixed spots and unidentifiable
latent lineages cannot be judged as uniquely observable hard clusters. Missing fitted
normal profiles or intermediate arrays remain unknown. Do not infer them from output names.
Keep supplied/inferred cases, seeds, count families and WGD regimes separate; repeated
worlds/pairs are dependent. Separate clone-unmatched, matched-abstained and finite but
incorrect WGD probabilities. New diagnostic thresholds/figures are descriptive, not gates.
Real data have no spot/clone truth here. Qualification truth is not part of this packet.
No oracle truth, fixed clone count or exact answers may be inserted into candidate code.
For paired RNA development worlds, compare the correlation and slope for each gene mean across spots with the correlation and slope of within-gene deviations. Check common-domain and defined-pair counts. A shared component lost when references are hidden motivates a calibration hypothesis; a remaining within-gene component can guide a separate spatial or H&E test. These are diagnostic associations.
For WGD development, compare same-clone pair ranking from the reported CNA profiles within sections, within physical-distance bands, and across sections. Check informative strata and common callable profile columns. Relative expression profiles and partitions may retain different amounts of lineage information. Compare the spatial-only control before attributing local recovery to genomics. Spatial structure in these simulations does not establish transfer to tissue.
Read all numeric tables; attached stepwise figures are at most two identity-selected
examples, not all cases. Keep prior result images and their signal-preservation analysis.
"""

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    return str(path)

def ratio(a,b):
    return float(a/b) if b else None

def reference_diagnostics(fractions,used,supplied,sections):
    f=np.asarray(fractions,float);used=np.asarray(used);supplied=np.asarray(supplied)
    if f.ndim!=2 or f.shape[1]<1 or not np.isfinite(f).all() or (f<0).any() or not np.allclose(f.sum(1),1):
        raise ValueError('Invalid cell fractions')
    if used.dtype!=bool or used.shape!=(len(f),) or supplied.dtype!=bool or supplied.shape!=used.shape:
        raise ValueError('Invalid reference masks')
    normal=f[:,0];high=normal>=.8;strict=np.isclose(normal,1,rtol=0,atol=1e-8)
    chosen=normal[used];n=int(used.sum())
    def selection(mask):
        return {'spots':int(mask.sum()),'mean_normal_cell_fraction':float(normal[mask].mean()) if mask.any() else None,
                'mean_tumor_contamination':float((1-normal[mask]).mean()) if mask.any() else None}
    return {'status':'evaluated','mode':'supplied' if supplied.any() else 'inferred','selected_spots':n,
            'selection_status':'empty_reference' if n==0 else 'nonempty',
            'selected_high_purity_normal_precision':ratio(int((used&high).sum()),n),
            'selected_strict_normal_precision':ratio(int((used&strict).sum()),n),
            'high_purity_normal_coverage':ratio(int((used&high).sum()),int(high.sum())),
            'coverage_is_not_full_classifier_recall_or_gate':True,
            'true_high_purity_normal_spots':int(high.sum()),'true_strict_normal_spots':int(strict.sum()),
            **selection(used),
            'normal_fraction_quantiles':np.quantile(chosen,[0,.25,.5,.75,1]).tolist() if n else None,
            'supplied_reference':selection(supplied),'retained_supplied':selection(used&supplied),
            'removed_supplied':selection(supplied&~used),'selected_outside_supplied':int((used&~supplied).sum()) if supplied.any() else None,
            'per_section':[{'section_index':i,'spots':int(mask.sum()),'selected_spots':int((used&mask).sum()),
                            'true_high_purity_normal_spots':int((high&mask).sum())}
                           for i,s in enumerate(np.unique(sections)) for mask in [np.asarray(sections)==s]],
            'normal_profile_calibration':{'status':'unknown','reason':'No host-validated fitted-normal-profile/intermediate-output contract; not inferred from final CNA.'}}

def clone_diagnostics(truth,pred,callable_spots,scenario):
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
    y=np.asarray(truth['clone_labels']);p=np.asarray(pred['clone_labels']);pure=np.asarray(truth['pure_mask'],bool)
    call=np.asarray(callable_spots,bool)
    if y.shape!=p.shape or pure.shape!=y.shape or call.shape!=y.shape:raise ValueError('Clone axis mismatch')
    tids=[int(c) for c in np.asarray(truth['clone_ids']) if c!=0 and np.any(pure&(y==c))]
    pids=[int(c) for c in np.unique(p) if c>=0]
    tumor=pure&(y!=0);valid=tumor&call&(p>=0)
    matrix=np.array([[int(np.sum(pure&(y==t)&(p==q))) for q in pids] for t in tids],dtype=int).reshape(len(tids),len(pids))
    overlap=np.zeros(matrix.shape)
    for i,t in enumerate(tids):
        for j,q in enumerate(pids):
            a=pure&(y==t);b=pure&(p==q)
            overlap[i,j]=ratio(int(np.sum(a&b)),int(np.sum(a|b))) or 0.
    matches=[]
    if overlap.size:
        ii,jj=linear_sum_assignment(-overlap)
        matches=[{'truth_clone_id':tids[i],'predicted_clone_id':pids[j],'iou':float(overlap[i,j])}
                 for i,j in zip(ii,jj) if overlap[i,j]>=.5]
    rows=[]
    for i,t in enumerate(tids):
        n=int((pure&(y==t)).sum());match=next((v for v in matches if v['truth_clone_id']==t),None)
        rows.append({'truth_clone_id':t,'eligible_pure_spots':n,'assigned_spots':int((pure&(y==t)&(p>=0)&call).sum()),
          'unassigned_spots':int((pure&(y==t)&(p<0)).sum()),'noncallable_spots':int((pure&(y==t)&~call).sum()),
          'largest_overlap_recall':ratio(int(matrix[i].max()),n) if len(pids) else 0.,
          'predicted_groups_with_at_least_10pct_of_clone':[pids[j] for j in range(len(pids)) if matrix[i,j]/n>=.1],
          'one_to_one_match':match})
    columns=[]
    for j,q in enumerate(pids):
        n=int((pure&(p==q)).sum())
        columns.append({'predicted_clone_id':q,'all_assigned_spots':int((p==q).sum()),'pure_assigned_spots':n,
          'normal_pure_spots':int((pure&(y==0)&(p==q)).sum()),
          'truth_tumor_groups_with_at_least_10pct_of_predicted_pure_group':[tids[i] for i in range(len(tids)) if n and matrix[i,j]/n>=.1]})
    informative=scenario not in ('no_cna','transcriptional','nonidentifiable')
    return {'status':'evaluated','eligibility':'pure tumor spots; normal pure spots included in matching unions',
      'identifiability':'not_established_latent_labels_only' if not informative else 'CNA-bearing_simulated_lineages_not_a_guarantee_of_identifiability',
      'eligible_spots':int(tumor.sum()),'assigned_callable_spots':int(valid.sum()),'assignment_coverage':ratio(int(valid.sum()),int(tumor.sum())),
      'ari_assigned_only':float(adjusted_rand_score(y[valid],p[valid])) if valid.sum()>=2 else None,
      'nmi_assigned_only':float(normalized_mutual_info_score(y[valid],p[valid])) if valid.sum()>=2 else None,
      'truth_clone_ids':tids,'predicted_clone_ids':pids,'overlap_counts':matrix.tolist(),'iou_matrix':overlap.tolist(),
      'truth_clones':rows,'predicted_clones':columns,'matched_clones':len(matches),
      'unmatched_truth_clones':len(tids)-len(matches),'extra_predicted_clones':len(pids)-len(matches),
      'mixed_spots':{'spots':int((~pure).sum()),'assigned_spots':int((~pure&(p>=0)).sum()),
                     'status':'diagnostic_only_no_unique_hard_label_accuracy'},
      'descriptive_fragment_threshold':.1,'matching_iou_threshold':.5,'used_for_acceptance':False}

def wgd_cascade(truth,pred):
    from .wgd_task import match_truth
    if not all(k in pred for k in ('wgd_clone_ids','wgd_score','clone_labels')):
        return {'status':'unsupported','reason':'No complete clone WGD output'}
    rows=match_truth(truth,pred);matched=[r for r in rows if r['predicted_clone_id'] is not None]
    finite=[r for r in matched if r['probability'] is not None]
    return {'status':'evaluated','truth_clones':len(rows),'matched_clones':len(matched),
      'unmatched_clones':len(rows)-len(matched),'matched_abstained':len(matched)-len(finite),
      'finite_probabilities':len(finite),'finite_probability_coverage':ratio(len(finite),len(rows)),
      'brier_matched_finite_only':float(np.mean([(r['probability']-float(r['truth']))**2 for r in finite])) if finite else None,
      'wrong_at_0_5_matched_finite_only':sum((r['probability']>=.5)!=r['truth'] for r in finite),
      'clones':rows,'scope':'Conditional probability errors never replace full coverage; existing WGD gates unchanged.'}

def cna_diagnostics(obs,truth,pred,baseline_mask=None):
    from .copykat_protocol import native_metrics,POLICY
    a=np.asarray(truth['relative_signal']);b=np.asarray(pred['relative_cna'])
    call=np.asarray(pred['callable_mask'],bool);eligible=np.asarray(obs['count_mask'],bool)&~np.asarray(obs['reference_mask'],bool)[:,None]
    if a.shape!=b.shape or call.shape!=a.shape:raise ValueError('CNA projection shape mismatch')
    domain=eligible if baseline_mask is None else eligible&baseline_mask
    threshold=POLICY['log2_altered_threshold'];groups=[]
    for cid in np.asarray(truth['clone_ids']):
        mask=domain & (np.asarray(truth['pure_mask'],bool)&(np.asarray(truth['clone_labels'])==cid))[:,None]
        valid=mask&call
        signal=a[mask];predicted=b[mask]
        states=np.where(signal>threshold,1,np.where(signal<-threshold,-1,0))
        err=b[valid]-a[valid];neutral=valid&(np.abs(a)<=threshold);altered=valid&(np.abs(a)>threshold)
        groups.append({'truth_clone_id':int(cid),'eligible_entries':int(mask.sum()),'called_entries':int(valid.sum()),
          'coverage':ratio(int(valid.sum()),int(mask.sum())),
          'metrics_fixed_domain':native_metrics(signal,states,predicted) if mask.any() and call[mask].all() else None,
          'fixed_domain_status':'complete' if mask.any() and call[mask].all() else 'empty_or_missing_calls',
          'rmse_called_only':float(np.sqrt(np.mean(err**2))) if err.size else None,
          'true_altered_called_entries':int(altered.sum()),
          'missed_altered_fraction_called_only':ratio(int((altered&(np.abs(b)<=threshold)).sum()),int(altered.sum())),
          'neutral_false_altered_fraction_called_only':ratio(int((neutral&(np.abs(b)>threshold)).sum()),int(neutral.sum()))})
    return {'status':'evaluated','scope':'fixed_CopyKAT_gene_domain' if baseline_mask is not None else 'observed_gene_domain_no_CopyKAT_comparison',
            'unit':'pure_spot_by_gene','groups':groups,'missing_calls_policy':'No imputation or score on a selectively reduced fixed domain; undefined when any fixed-domain call missing. Called-only errors additionally report coverage',
            'threshold':threshold,'note':'Existing global scores and local-signal visual diagnosis remain authoritative; these are stratified diagnostics only.'}

def cna_signal_components(truth, prediction, domain, called):
    """Partition fixed-domain covariance into gene means and within-gene deviations."""
    if not np.any(domain):
        return {'status': 'empty_fixed_domain'}
    if np.any(domain & ~called):
        return {'status': 'incomplete_fixed_domain'}

    n_genes = truth.shape[1]
    weights = np.zeros(n_genes, dtype=np.int64)
    gene_means = np.zeros((2, n_genes))
    within = np.zeros(3)
    for start in range(0, n_genes, 256):
        block = slice(start, min(start + 256, n_genes))
        valid = domain[:, block]
        n = valid.sum(axis=0)
        weights[block] = n
        residuals = []
        for i, signal in enumerate((truth, prediction)):
            values = np.where(valid, signal[:, block], 0.0).astype(np.float64, copy=False)
            if not np.isfinite(values).all():
                return {'status': 'nonfinite_fixed_domain'}
            means = np.divide(values.sum(axis=0), n, out=np.zeros_like(n, dtype=float), where=n > 0)
            gene_means[i, block] = means
            values -= means
            values[~valid] = 0.0
            residuals.append(values)
        y, x = residuals
        within += [np.einsum('ij,ij->', y, y), np.einsum('ij,ij->', x, x), np.einsum('ij,ij->', y, x)]

    active = weights > 0
    w = weights[active]
    means = gene_means[:, active]
    # Subtract the first value to preserve exact constants during weighted centering.
    centered = means - means[:, :1]
    centered -= np.average(centered, axis=1, weights=w)[:, None]
    y, x = centered
    between = np.array([np.sum(w * y*y), np.sum(w * x*x), np.sum(w * y*x)])
    total = within + between
    def describe(moments):
        yy, xx, yx = moments
        yt = 64 * np.finfo(float).eps * max(float(total[0]), 1.0)
        xt = 64 * np.finfo(float).eps * max(float(total[1]), 1.0)
        corr = float(np.clip(yx / np.sqrt(yy*xx), -1.0, 1.0)) if yy > yt and xx > xt else None
        return {'pcc': corr, 'slope_prediction_on_truth': float(yx/yy) if yy > yt else None}
    return {'status': 'complete', 'entries': int(w.sum()), 'genes': int(active.sum()),
            'domain_sha256': hashlib.sha256(np.packbits(domain).tobytes()).hexdigest(),
            'total': describe(total), 'gene_mean': describe(between), 'within_gene': describe(within)}


def paired_cna_components(cases):
    """Summarize matched reference conditions, using only fully called development worlds."""
    by_world = {}
    for case in cases:
        if case.get('domain') != 'cna':
            continue
        if (not isinstance(case.get('seed'), int) or not isinstance(case.get('family'), str)
                or not isinstance(case.get('scenario'), str)
                or case.get('reference_mode') not in ('supplied','inferred')):
            continue
        key = (case.get('seed'), case.get('family'), case.get('scenario'))
        modes = by_world.setdefault(key, {})
        mode = case.get('reference_mode')
        if mode in modes:
            modes[mode] = None
        else:
            modes[mode] = case.get('cna_signal_components')
    groups = {}
    for (_, family, scenario), modes in by_world.items():
        bucket = groups.setdefault((family, scenario), {'planned_pairs': 0, 'metrics': []})
        bucket['planned_pairs'] += 1
        left, right = (modes.get(mode) for mode in ('supplied', 'inferred'))
        if not all(isinstance(x, dict) and x.get('status') == 'complete' for x in (left, right)):
            continue
        if any(left[k] != right[k] for k in ('candidate_sha256', 'scoring_observation_sha256',
               'truth_sha256', 'baseline_sha256', 'entries', 'genes', 'domain_sha256')):
            continue
        bucket['metrics'].append((left, right))
    result = []
    for (family, scenario), group in sorted(groups.items()):
        pairs = group['metrics']
        measures = {}
        for component in ('total', 'gene_mean', 'within_gene'):
            measures[component] = {}
            for key in ('pcc', 'slope_prediction_on_truth'):
                values = [(a[component][key], b[component][key]) for a, b in pairs
                          if a[component][key] is not None and b[component][key] is not None]
                measures[component][key] = {'defined_pairs': len(values),
                    **{mode:float(np.mean([v[i] for v in values])) if values else None
                       for i, mode in enumerate(('supplied', 'inferred'))}}
        result.append({'family':family, 'scenario':scenario, 'planned_pairs':group['planned_pairs'],
                       'matched_pairs':len(pairs), 'equal_world_means':measures})
    return result


def wgd_profile_separation(obs, pred, truth):
    """Evaluator-only pair ranking before hard clone assignment on development worlds."""
    from scipy.spatial.distance import pdist
    from scipy.stats import rankdata
    if (any(k not in truth for k in ('pure_mask','clone_labels')) or
            any(k not in obs for k in ('coordinates','section_ids')) or
            any(k not in pred for k in ('relative_cna','callable_mask'))):
        return {'status': 'missing_input'}
    use = np.asarray(truth['pure_mask'], bool) & (np.asarray(truth['clone_labels']) > 0)
    labels = np.asarray(truth['clone_labels'])[use]
    coordinates = np.asarray(obs['coordinates'])[use]
    _, sections = np.unique(np.asarray(obs['section_ids'])[use], return_inverse=True)
    eligible = len(labels)
    values = np.asarray(pred['relative_cna'])
    common = np.asarray(pred['callable_mask'], bool).all(axis=0)
    result = {'pure_tumor_spots': eligible, 'common_profile_columns': int(common.sum()),
              'total_profile_columns': len(common)}
    if eligible < 2 or not common.any():
        return dict(result, status='insufficient_common_support')
    pairs = eligible * (eligible-1) // 2
    if pairs > 250_000 or pairs * common.sum() > 300_000_000:
        return dict(result, status='diagnostic_work_limit')
    matrix = values[np.ix_(use, common)]
    if not np.isfinite(matrix).all() or not np.isfinite(coordinates).all():
        return dict(result, status='nonfinite_input')
    i, j = np.triu_indices(eligible, 1)
    same = labels[i] == labels[j]
    cna = pdist(matrix, 'euclidean')
    spatial = pdist(coordinates, 'euclidean')
    if not np.isfinite(cna).all() or not np.isfinite(spatial).all():
        return dict(result, status='nonfinite_distance')

    def strata_auc(strata, distance):
        values = []
        positive = negative = 0
        for indices in strata:
            y = same[indices]
            m = int(y.sum())
            n = len(y) - m
            positive += m
            negative += n
            if m and n:
                ranks = rankdata(-distance[indices], method='average')
                values.append(float((ranks[y].sum() - m*(m+1)/2) / (m*n)))
        return {'same_pairs': positive, 'different_pairs': negative,
                'defined_strata': len(values), 'auc': float(np.mean(values)) if values else None}

    within, adjusted, across = [], [], []
    si,sj = sections[i], sections[j]
    # Group actual pairs, also supporting sections with no comparable pairs.
    group = np.minimum(si,sj) * (sections.max()+1) + np.maximum(si,sj)
    order = np.argsort(group, kind='stable')
    for idx in np.split(order, np.flatnonzero(np.diff(group[order]))+1):
        first = idx[0]
        if si[first] != sj[first]:
            across.append(idx)
            continue
        within.append(idx)
        edges = np.quantile(spatial[idx], [.25, .5, .75])
        bands = np.searchsorted(edges, spatial[idx], side='right')
        adjusted.extend(idx[bands==k] for k in range(4))
    return dict(result, status='evaluated',
                cna_within_section=strata_auc(within, cna),
                cna_within_distance_bands=strata_auc(adjusted, cna),
                cna_across_sections=strata_auc(across, cna),
                spatial_within_section=strata_auc(within, spatial))


def case_diagnostics(row,candidate_sha256,*,development_bindings=None):
    from .evaluators import validate_bundle
    from .binning import is_binned_prediction,bounded_gene_prediction_view
    app=row.get('application',{})
    if app.get('status')!='completed':return {'status':'not_measured','reason':'Candidate application not completed'},None
    if app.get('candidate_sha256')!=candidate_sha256:raise ValueError('Candidate binding mismatch')
    original=Path(row['observation_manifest']);actual=Path(row.get('reference_free_observation',original))
    if digest(actual)!=app['observation_manifest_sha256']:raise ValueError('Application observation binding mismatch')
    prediction=Path(app['prediction'])
    om,obs,pm,pred,tm,truth=validate_bundle(original,prediction,row['truth_manifest'])
    registered=(development_bindings or {}).get((str(Path(row['truth_manifest']).resolve()),str(original.resolve())))==digest(row['truth_manifest'])
    if om.get('origin')!='simulation' or (tm.get('split')!='development' and not registered):
        raise ValueError('Only development simulation truth may enter stepwise diagnostics')
    n=len(obs['spot_ids'])
    joint_output = 'normal_reference_mask' in pred and 'clone_labels' in pred
    quantify = (row.get('domain') == 'cna' and row.get('baseline') and (tm.get('split') == 'development' or registered))
    unsupported = {'status':'unsupported','reason':'No shared reference/clone output','spots':n}
    separation = None
    if row.get('domain') == 'wgd' and row.get('stratum') == 'distributional':
        separation = wgd_profile_separation(obs, pred, truth)
        unsupported['wgd_profile_separation'] = separation
    if not joint_output and not quantify:
        return unsupported, None
    if is_binned_prediction(pm):pred=bounded_gene_prediction_view(pm,pred,obs,max_entries=8_000_000)
    baseline_mask=None
    if row.get('baseline'):
        from .copykat_native import load_native
        _,baseline_mask=load_native(row['baseline'],original,obs)
    components = None
    if quantify:
        domain = np.asarray(obs['count_mask'],bool) & ~np.asarray(obs['reference_mask'],bool)[:, None] & baseline_mask
        components = cna_signal_components(truth['relative_signal'],pred['relative_cna'],domain,pred['callable_mask'])
        components.update(candidate_sha256=candidate_sha256,scoring_observation_sha256=digest(original),
                          truth_sha256=digest(row['truth_manifest']),baseline_sha256=digest(row['baseline']))
    if not joint_output:
        if components is not None:unsupported['cna_signal_components'] = components
        return unsupported, None
    supplied=np.zeros(n,bool) if row.get('reference_free_observation') else np.asarray(obs['reference_mask'],bool)
    callable_spots=np.asarray(pred['callable_mask'],bool).any(axis=1)
    result={'status':'evaluated','spots':n,
      'identity':{'candidate_sha256':candidate_sha256,'observation_sha256':digest(actual),'truth_sha256':digest(row['truth_manifest']),
                  'prediction_sha256':digest(prediction),'prediction_arrays_sha256':pm.get('arrays_sha256')},
      'normal_reference':reference_diagnostics(truth['cell_fractions'],pred['normal_reference_mask'],supplied,obs['section_ids']),
      'clone_partition':clone_diagnostics(truth,pred,callable_spots,row.get('scenario',tm.get('scenario'))),
      'wgd':wgd_cascade(truth,pred)}
    if separation is not None:
        result['wgd_profile_separation'] = separation
    result['cna']=cna_diagnostics(obs,truth,pred,baseline_mask)
    if components is not None:result['cna_signal_components'] = components
    # Only rendering uses per-spot truth. Model-facing tables have aggregate overlaps, no raw spot ID truth arrays.
    drawing={'coordinates':obs.get('coordinates'),'sections':obs['section_ids'],'normal':truth['cell_fractions'][:,0],
             'used':pred['normal_reference_mask'],'truth':truth['clone_labels'],'pure':truth['pure_mask'],'pred':pred['clone_labels']}
    return result,drawing

def inputs(measurement):
    rows=[]
    for i,r in enumerate((measurement.get('batch') or {}).get('rows',[])):
        rows.append({**r,'diagnostic_id':'cna-supplied-'+str(r.get('id') or '-'.join(str(r.get(k,i)) for k in ('seed','family','scenario'))),'domain':'cna','reference_mode':'supplied'})
    for i,r in enumerate((measurement.get('real') or {}).get('reference_capability',{}).get('rows',[])):
        rows.append({**r,'diagnostic_id':'cna-inferred-'+str(r.get('id') or '-'.join(str(r.get(k,i)) for k in ('seed','family','scenario'))),'domain':'cna','reference_mode':'inferred'})
    wgd=measurement.get('wgd') or {}
    applications={r['case_id']:r['application'] for r in wgd.get('results',[])}
    for c in wgd.get('panel',{}).get('cases',[]):
        # Exact-input ambiguity controls are deliberately not assigned a single identifiable lineage truth.
        if c.get('stratum')=='distributional':
            rows.append({**c,'application':applications.get(c['id'],{}),'diagnostic_id':'wgd-'+c['id'],'domain':'wgd'})
    return rows

def render_case(path,drawing,case):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    xy=np.asarray(drawing['coordinates'])
    if xy.shape!=(len(drawing['truth']),2) or not np.isfinite(xy).all():raise ValueError('Invalid coordinates')
    # Offset sections only for a combined display; preserve within-section positions.
    xy=xy.copy();sections=np.asarray(drawing['sections']);span=max(1.,float(np.ptp(xy[:,0])))
    for i,s in enumerate(np.unique(sections)):xy[sections==s,0]+=i*(span*1.2)
    fig,axes=plt.subplots(2,3,figsize=(13,7.6),layout='constrained')
    sc=axes[0,0].scatter(*xy.T,c=drawing['normal'],vmin=0,vmax=1,s=13,cmap='viridis');fig.colorbar(sc,ax=axes[0,0],shrink=.7)
    axes[0,0].set_title('True normal cell fraction')
    axes[0,1].scatter(*xy.T,c=np.asarray(drawing['used'],int),vmin=0,vmax=1,s=13,cmap='coolwarm')
    axes[0,1].set_title('Shared reference: red selected / blue unused')
    y=np.asarray(drawing['truth']);p=np.asarray(drawing['pred']);pure=np.asarray(drawing['pure'])
    k=case['clone_partition'];mapping={m['one_to_one_match']['predicted_clone_id']:m['truth_clone_id'] for m in k['truth_clones'] if m['one_to_one_match']}
    aligned=np.array([mapping.get(int(v),-1 if v<0 else -2) for v in p])
    colors=ListedColormap(['#999999','#eeeeee','#66c2a5','#fc8d62','#8da0cb','#e78ac3'])
    norm=BoundaryNorm(np.arange(-2.5,4.5),colors.N)
    axes[0,2].scatter(*xy.T,c=np.where(pure,y,-1),cmap=colors,norm=norm,s=13);axes[0,2].set_title('Truth dominant clone (mixed grey)')
    axes[1,0].scatter(*xy.T,c=aligned,cmap=colors,norm=norm,s=13);axes[1,0].set_title('Matched prediction; unmatched dark grey')
    for ax in [*axes[0],axes[1,0]]:ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
    mat=np.asarray(k['overlap_counts'])
    if mat.size:
        # Bound only displayed columns; full matrix remains in JSON.
        shown=mat[:,:16];axes[1,1].imshow(shown,aspect='auto',cmap='Blues')
        axes[1,1].set_xticks(range(shown.shape[1]),k['predicted_clone_ids'][:16]);axes[1,1].set_yticks(range(shown.shape[0]),k['truth_clone_ids'])
        for i in range(shown.shape[0]):
            for j in range(shown.shape[1]):axes[1,1].text(j,i,str(shown[i,j]),ha='center',va='center',fontsize=8,color='white' if shown[i,j]>shown.max()/2 else 'black')
    axes[1,1].set_title('Pure tumor overlap (first 16 predicted groups)');axes[1,1].set_xlabel('Predicted ID');axes[1,1].set_ylabel('Truth ID')
    axes[1,2].axis('off');ref=case['normal_reference'];w=case['wgd']
    fmt=lambda v:'unknown' if v is None else format(v,'.4g') if isinstance(v,float) else str(v)
    axes[1,2].text(0,1,'Reference selected: '+str(ref['selected_spots'])+'\nMean tumor contamination: '+fmt(ref['mean_tumor_contamination'])+
      '\nClone assignment coverage: '+fmt(k['assignment_coverage'])+'\nMatched / truth clones: '+str(k['matched_clones'])+' / '+str(len(k['truth_clone_ids']))+
      '\nWGD finite / matched: '+str(w.get('finite_probabilities'))+' / '+str(w.get('matched_clones'))+
      '\n\nDiagnostics only; no new gates.\nMixed/unknown is not normal.\nSections offset for display.',va='top',fontsize=10,wrap=True)
    from matplotlib.patches import Patch
    axes[1,2].legend(handles=[Patch(color=colors(i),label=label) for i,label in enumerate(['Unmatched predicted','Mixed / unassigned','Normal lineage','Clone 1','Clone 2','Clone 3'])],loc='lower left',fontsize=9,frameon=False,ncol=2)
    fig.suptitle(case['case_id']+'\nNormal reference and clone diagnostic; numeric tables cover all cases',fontsize=11)
    fig.savefig(path,dpi=115);plt.close(fig)

def build(measurement,candidate,output,*,development_cases=()):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    identity={'candidate_id':candidate['id'],'candidate_sha256':candidate['code_sha256']}
    packet={'version':VERSION,'identity':identity,'source':'evaluator_computed','phase':'development','used_for_acceptance':False,
      'status':'not_measured','cases':[],'figures':[],
      'limits':['Normal selection is a subset, not full normal classification.','Clones/worlds/reference pairs are dependent.',
                'No unique hard-label accuracy for mixed spots or unidentifiable lineages.',
                'No real-data spot/clone accuracy or early qualification truth.','No causal attribution without intervention.',
                'Fitted normal profiles and internal intermediate outputs are unavailable unless independently contracted.']}
    development_bindings={(str(Path(c['truth_manifest']).resolve()),str(Path(c['observation_manifest']).resolve())):digest(c['truth_manifest'])
                          for c in development_cases if c.get('truth_manifest') and c.get('observation_manifest')}
    measured=measurement or {}
    if measured.get('candidate',{}).get('code_sha256')!=candidate['code_sha256'] or measured.get('phase')!='development':
        packet['reason']='No matching development measurement; earlier or qualification evidence excluded'
        rows=[]
    else:rows=inputs(measured)
    # Stable identity-based selection; preserve all numeric case results.
    chosen=set()
    for domain in ('wgd','cna'):
        for mode in ('supplied','inferred'):
            eligible=sorted([r for r in rows if r['domain']==domain and r.get('reference_mode')==mode and r.get('scenario')=='mixed'],key=lambda r:r['diagnostic_id'])
            if eligible:chosen.add(eligible[0]['diagnostic_id'])
    figures=[];provenance=[]
    for row in rows:
        case={k:row[k] for k in ('domain','reference_mode','seed','family','scenario','wgd_regime') if k in row}
        case['case_id']=row['diagnostic_id']
        try:
            facts,drawing=case_diagnostics(row,candidate['code_sha256'],development_bindings=development_bindings);case.update(facts)
            if drawing is not None and case['case_id'] in chosen:
                name='stepwise-'+hashlib.sha256(case['case_id'].encode()).hexdigest()[:12]+'.png'
                try:
                    render_case(output/name,drawing,case)
                    figures.append({'id':name[:-4],'file':name,'sha256':digest(output/name),'type':'stepwise_diagnostic',
                        'case_id':case['case_id'],'reference_mode':case.get('reference_mode'),'case_kind':'simulation',
                        'title':'Normal reference and clone partition','caption':'Evaluator-derived development truth comparison; identity-selected example. Full numeric tables cover all cases; diagnostic only.'})
                except Exception as exc:
                    case['figure_status']='unavailable';case['figure_error_type']=type(exc).__name__
        except Exception as exc:
            # Preserve measured run/gates even when diagnostic collection is unavailable.
            case.update(status='unavailable',reason='Source/contract/identity validation or diagnostic computation failed',
                        error_type=type(exc).__name__)
            provenance.append({'case_id':case['case_id'],'error_type':type(exc).__name__,'detail':str(exc)[:1200]})
        packet['cases'].append(case)
    packet['status']='complete' if rows and all(c['status']=='evaluated' for c in packet['cases']) else ('partial' if rows else 'not_measured')
    packet['coverage']={'planned':len(rows),'evaluated':sum(c['status']=='evaluated' for c in packet['cases']),
                        'unavailable':sum(c['status']!='evaluated' for c in packet['cases'])}
    packet['scope']={'data':'configured development plus frozen registered regression cases only',
                     'excluded_exact_input_ambiguity_cases':sum(c.get('stratum')!='distributional' for c in (measured.get('wgd') or {}).get('panel',{}).get('cases',[])),
                     'real_data_truth_available':False,'new_qualification_truth_excluded':True}
    packet['wgd_cascade_by_reference']={}
    for mode in ('supplied','inferred'):
        cc=[c for c in packet['cases'] if c.get('domain')=='wgd' and c.get('reference_mode')==mode and c.get('status')=='evaluated']
        packet['wgd_cascade_by_reference'][mode]={'cases':len(cc),
          **{key:sum(c['wgd'].get(key,0) for c in cc) for key in ('truth_clones','matched_clones','unmatched_clones','matched_abstained','finite_probabilities')},
          'empty_reference_cases':sum(c['normal_reference']['selected_spots']==0 for c in cc)}
    packet['paired_cna_signal_components'] = paired_cna_components(packet['cases'])
    packet['figures']=[{k:v for k,v in f.items() if k!='file'} for f in figures]
    write(output/'diagnostics.json',packet);write(output/'collection-errors.json',provenance)
    manifest={'version':VERSION,'identity':identity,'figures':figures,'diagnostics_sha256':digest(output/'diagnostics.json')}
    write(output/'figure-manifest.json',manifest)
    body='<html><meta charset="utf-8"><title>Stepwise diagnosis</title><h1>Stepwise development diagnosis</h1><p>Advisory only; existing gates and analysis preserved.</p><a href="diagnostics.json">All numeric diagnostics</a>'
    body+=''.join('<h2>'+html.escape(f['case_id'])+'</h2><img style="max-width:100%" src="'+f['file']+'">' for f in figures)
    (output/'index.html').write_text(body+'</html>')
    return {'packet':packet,'manifest':str((output/'figure-manifest.json').resolve()),
            'manifest_sha256':digest(output/'figure-manifest.json'),'index_html':str((output/'index.html').resolve()),
            'diagnostics':str((output/'diagnostics.json').resolve()),'diagnostics_sha256':digest(output/'diagnostics.json')}
