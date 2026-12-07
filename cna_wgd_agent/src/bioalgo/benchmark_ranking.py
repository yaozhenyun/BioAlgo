"""Paper-style study-balanced task ranks from hash-verified adapter reports."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import BENCH_COMMIT
from .real_benchmark import file_hash
from .util import write_json

# Direction is fixed by metric semantics, not supplied by a result producer.
METRICS = {
    'cna_profile': {'PCC': False, 'Max_Macro_F1': False},
    'rna_proxy_profile': {'PCC': False, 'Max_Macro_F1': False},
    'published_dna_correlation': {'PCC': False, 'Spearman_CC': False},
    'normal_diploid_rmse': {'Normal_RMSE': True},
    'cn_loh': {'LOH_ROC_AUC': False, 'LOH_PR_AUC': False},
    'published_cn_loh': {'LOH_ROC_AUC': False, 'LOH_PR_AUC': False},
    'published_mouse_clone_correlation': {'mean_best_pcc': False},
    'segmentation_accuracy': {'matching_rate': False, 'mean_boundary_error': True, 'altered_region_iou': False},
    'tumor_normal': {'MCC': False, 'F1_Score': False, 'Call_Rate': False},
    'subclone_detection_in_slice': {'ARI': False},
    'subclone_genomic_profile': {'native_mean_best_max_f1': False, 'native_mean_best_pcc': False},
    'subclone_detection_organ': {'ARI': False},
    'computational_efficiency': {'runtime_sec': True, 'peak_rss_kib': True},
}


def _values(report, task, metric, methods, dataset_id):
    if report.get('upstream_commit') != BENCH_COMMIT:
        raise ValueError('Report uses an unapproved upstream revision')
    if task == 'cn_loh':
        if report.get('task') != 'cna_profile' or report.get('track') != 'copy_neutral_LOH':
            raise ValueError('Expected copy-neutral LOH report')
    elif report.get('task') != task:
        raise ValueError('Report task mismatch')
    if task == 'computational_efficiency':
        identities = [v['metadata']['dataset_id'] for v in report['provenance'].values()]
    elif task == 'subclone_genomic_profile':
        identities = [v['metadata']['dataset_id'] for v in report['profiles'].values()]
    elif task == 'rna_proxy_profile':
        identities = [v['dataset_id'] for v in report['profiles'].values()]
    else:
        identities = [report['truth']['dataset_id']]
    if not identities or any(value != dataset_id for value in identities):
        raise ValueError('Report dataset identity mismatch')
    out = {method: None for method in methods}
    if report.get('status') not in {'completed', 'partial'}:
        return out
    for method in methods:
        if task in {'cna_profile', 'cn_loh', 'published_cn_loh', 'rna_proxy_profile', 'published_dna_correlation', 'normal_diploid_rmse'}:
            rows = [row for row in report['metrics'] if row['Method'] == method and row['Metric'] == metric]
            if len(rows) > 1:
                raise ValueError('Duplicate method/metric in report')
            value = rows[0]['Value'] if rows else None
        elif task == 'tumor_normal':
            rows = [row for row in report['metrics'] if row['Model'] == method]
            if len(rows) > 1:
                raise ValueError('Duplicate method in report')
            value = rows[0].get(metric) if rows else None
        elif task in {'subclone_detection_in_slice', 'subclone_detection_organ'}:
            value = report['metrics'].get(metric, {}).get(method + '_Preds')
        elif task == 'segmentation_accuracy':
            value = report['metrics'].get(method, {}).get(metric)
        elif task == 'published_mouse_clone_correlation':
            value = report['metrics'].get(method, {}).get(metric)
        elif task == 'subclone_genomic_profile':
            scores = report['metrics'].get(method, {})
            value = scores.get(metric)
            if metric == 'native_mean_best_pcc' and scores.get('n_truth_clones_with_defined_pcc') != scores.get('n_truth_clones'):
                value = None
        else:
            rows = [row for row in report['measurements'] if row['model'] == method]
            if len(rows) > 1:
                raise ValueError('Duplicate method measurement')
            value = rows[0].get(metric) if rows and rows[0]['eligible_for_comparison'] else None
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value):
                raise ValueError('Nonfinite or nonnumeric metric')
            out[method] = float(value)
    return out


def rank_benchmark(spec_path, output):
    """Keep a fixed method panel and compare all metrics on the same datasets."""
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    methods = spec.get('methods')
    if spec.get('schema_version') != '1.0' or not isinstance(methods, list) or not methods or any(not isinstance(m, str) or not m for m in methods) or len(set(methods)) != len(methods):
        raise ValueError('Version 1.0 and unique nonempty methods required')
    if not spec.get('comparison_protocol') or not isinstance(spec.get('groups'), list) or not spec['groups']:
        raise ValueError('Predeclared comparison protocol and nonempty task groups required')
    group_ids, groups, audit_rows = set(), [], []
    for group in spec['groups']:
        if not isinstance(group.get('id'), str) or not group['id'] or group['id'] in group_ids:
            raise ValueError('Unique task group ID required')
        group_ids.add(group['id'])
        metrics = group.get('metrics', [])
        datasets = group.get('datasets', [])
        if not metrics or not datasets:
            raise ValueError('Each group requires metrics and a complete dataset panel')
        keys = [(m.get('task'), m.get('metric')) for m in metrics]
        if len(set(keys)) != len(keys) or any(t not in METRICS or m not in METRICS[t] for t, m in keys):
            raise ValueError('Unsupported or duplicate ranking metric; descriptive resolution is not accuracy')
        # Distinct tasks must never be compressed into an overall score. The
        # two subclone views are parts of one biological task in the paper.
        families = {'subclone_detection_in_slice' if t == 'subclone_genomic_profile' else t for t, _ in keys}
        if len(families) != 1:
            raise ValueError('Cannot combine biologically distinct tasks in one ranking')
        if 'usability' in group and (not isinstance(group['usability'], dict) or set(keys) != {
                ('computational_efficiency', 'runtime_sec'), ('computational_efficiency', 'peak_rss_kib')}):
            raise ValueError('Usability requires exactly runtime and memory in a resource group')
        expected_studies, retained, excluded, seen = set(), [], [], set()
        organ_reference_roles = set()
        reports_used = []
        for ds in datasets:
            dataset_id, study = ds.get('dataset_id'), ds.get('study_id')
            if not isinstance(dataset_id, str) or not dataset_id or dataset_id in seen or not isinstance(study, str) or not study:
                raise ValueError('Unique datasets and explicit source study IDs required')
            seen.add(dataset_id)
            expected_studies.add(study)
            values, reasons, loaded = {}, [], {}
            for task, metric in keys:
                key = task + '/' + metric
                entry = ds.get('reports', {}).get(task)
                scores = {method: None for method in methods}
                if entry is None:
                    reasons.append(task + ': report not provided')
                elif entry.get('unavailable_reason'):
                    if entry.get('status') not in {'blocked', 'unsupported', 'failed', 'cancelled', 'timeout'}:
                        raise ValueError('Unavailable report requires an explicit terminal status')
                    reasons.append(task + ': ' + entry['status'] + ': ' + entry['unavailable_reason'])
                else:
                    if task not in loaded:
                        path = (spec_path.parent / entry['path']).resolve()
                        if file_hash(path) != entry['sha256']:
                            raise ValueError('Report hash mismatch')
                        loaded[task] = json.loads(path.read_text())
                        if task == 'subclone_detection_organ':
                            reference = loaded[task].get('truth', {}).get('truth_kind')
                            if reference == 'pathology_grade_soft_reference':
                                if loaded[task].get('reference_role') != 'pathology_grade_concordance':
                                    raise ValueError('Organ pathology report must disclose soft-reference role')
                                organ_reference_roles.add('pathology_grade_concordance')
                            elif reference in {'registered_spatial_dna', 'independent_clone_annotation'}:
                                organ_reference_roles.add('independent_label_agreement')
                            else:
                                raise ValueError('Unsupported organ reference kind')
                            if len(organ_reference_roles) > 1:
                                raise ValueError('Cannot mix pathology concordance with independent clone accuracy')
                        reports_used.append({'dataset_id': dataset_id, 'task': task, 'path': str(path), 'sha256': entry['sha256']})
                    scores = _values(loaded[task], task, metric, methods, dataset_id)
                values[key] = scores
                for method, value in scores.items():
                    if value is None:
                        reasons.append(f'{key}: no comparable value for {method}')
                    audit_rows.append({'group': group['id'], 'dataset_id': dataset_id, 'study_id': study,
                                       'metric': key, 'method': method, 'value': value})
            if reasons:
                excluded.append({'dataset_id': dataset_id, 'study_id': study, 'reasons': list(dict.fromkeys(reasons))})
            else:
                retained.append({'dataset_id': dataset_id, 'study_id': study, 'values': values})
        row = {'id': group['id'], 'task': next(iter(families)), 'status': 'blocked', 'metrics': {},
               'n_expected_datasets': len(datasets), 'n_retained_datasets': len(retained),
               'expected_studies': sorted(expected_studies), 'excluded_datasets': excluded,
               'task_scores': None, 'task_ranks': None, 'reports': reports_used}
        missing_studies = expected_studies - {d['study_id'] for d in retained}
        if organ_reference_roles:
            row['reference_role'] = next(iter(organ_reference_roles))
        if len(methods) < 2:
            row['reason'] = 'At least two methods required; N=1 rank normalization is undefined'
        elif not retained or missing_studies:
            row['reason'] = 'No complete common dataset panel for one or more expected studies'
            row['studies_without_comparable_data'] = sorted(missing_studies)
        else:
            normalized = []
            for task, metric in keys:
                key = task + '/' + metric
                frame = pd.DataFrame([{'dataset_id': d['dataset_id'], 'study_id': d['study_id'], **d['values'][key]} for d in retained])
                ranks = frame.set_index(['study_id', 'dataset_id'])[methods].rank(axis=1, ascending=METRICS[task][metric], method='average')
                study_means = ranks.groupby(level='study_id').mean()
                balanced = study_means.mean(axis=0)
                rerank = balanced.rank(ascending=True, method='average')
                scores = 1 - (rerank - 1) / (len(methods) - 1)
                normalized.append(scores)
                row['metrics'][key] = {'dataset_ranks': ranks.reset_index().to_dict(orient='records'),
                    'study_mean_ranks': study_means.to_dict(orient='index'),
                    'study_balanced_mean_ranks': balanced.to_dict(), 'metric_ranks': rerank.to_dict(),
                    'normalized_scores': scores.to_dict(), 'lower_is_better': METRICS[task][metric]}
            task_scores = pd.DataFrame(normalized).mean(axis=0)
            row.update(status='partial' if excluded else 'completed', task_scores=task_scores.to_dict(),
                       task_ranks=task_scores.rank(ascending=False, method='average').to_dict())
        if 'usability' in group:
            from .benchmark_usability import add_usability
            add_usability(row, group['usability'], spec_path.parent, methods, spec['comparison_protocol'])
        groups.append(row)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(audit_rows).to_csv(output / 'dataset_values.tsv', sep='\t', index=False)
    states = [g['status'] for g in groups]
    result = {'status': states[0] if len(set(states)) == 1 else 'partial', 'spec_sha256': file_hash(spec_path),
              'methods': methods, 'comparison_protocol': spec['comparison_protocol'], 'groups': groups,
              'overall_accuracy_score': None, 'paper_doi': '10.1038/s41467-026-77500-5',
              'policy': {'aggregation': 'Dataset metric ranks -> within-study mean -> equal-study mean -> rerank -> 1-(rank-1)/(N-1) -> equal-metric task mean',
                         'ties': 'Average ranks (explicit implementation choice)',
                         'missing': 'Fixed methods; common complete datasets across all task metrics; no rank if any study has no retained data',
                         'partial': 'Scores with excluded datasets are conditional common-subset results, not complete-panel performance'},
              'limitations': ['Method versions, information tiers, held-out split and source study mapping must be frozen in the comparison protocol.',
                              'Hash verification establishes report identity, not biological truth or independence.',
                              'Resource groups without an explicit usability review cover runtime/memory only; practical composites require all three metrics.',
                              'Native LOH_PR_AUC is average precision; do not reinterpret it as trapezoidal PR area.',
                              'Oracle maximum-F1 values remain evaluation oracles; no deployment thresholds are inferred.']}
    write_json(output / 'ranking_spec.json', spec)
    write_json(output / 'result.json', result)
    return result
