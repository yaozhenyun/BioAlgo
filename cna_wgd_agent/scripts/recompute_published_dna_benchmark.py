"""Recompute published correlations and audit why figure z-scores cannot reproduce RMSE."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bioalgo.benchmark_published_dna import CASES, published_table
from bioalgo.benchmark_suite import run_suite
from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'data/st_cnabench/references/published_dna_figures/catalog.json'
OUT = ROOT / 'runs/benchmark-published-dna-reproduction-20260924'
TOLERANCE = 1e-8


def main():
    catalog = json.loads(CATALOG.read_text())
    if catalog['status'] != 'verified':
        raise ValueError('Verified imported track catalog required')
    OUT.mkdir(parents=True, exist_ok=False)
    spec = {'schema_version': '1.0', 'required_tasks': ['published_dna_correlation', 'normal_diploid_rmse'], 'evaluations': []}
    for case in catalog['cases']:
        if sha256(ROOT / case['reference']) != case['reference_sha256']:
            raise ValueError('Prepared reference changed')
        item = {'id': case['dataset_id'], 'task': 'normal_diploid_rmse' if case['normal'] else 'published_dna_correlation'}
        if case['normal']:
            item.update(unavailable_kind='blocked', unavailable_reason='Published figure profiles are z-scored; unstandardized log2 predictions are not available for RMSE recomputation. Zero is not imputed.')
        else:
            item.update(inputs={name: str(ROOT / path) for name, path in case['published_profiles'].items()},
                        truth=str(ROOT / case['reference']), parameters={'minimum_coverage': 1.0})
        spec['evaluations'].append(item)
    write_json(OUT / 'suite_spec.json', spec)
    suite = run_suite(ROOT, OUT / 'suite_spec.json', OUT / 'suite')
    reported, reported_source = published_table(ROOT, 'Figure_2b_metrics_heatmap.tsv')
    comparisons = []
    for case in catalog['cases']:
        if case['normal']:
            continue
        report = json.loads((OUT / 'suite' / case['dataset_id'] / 'result.json').read_text())
        for row in report['metrics']:
            method = report['profiles'][row['Method']]['reported_method_display']
            match = reported[(reported['Section'] == case['dataset_id']) & (reported['Method'] == method)]
            if len(match) != 1 or not np.isfinite(match.iloc[0][row['Metric']]):
                raise ValueError('Expected unique finite published correlation')
            expected = float(match.iloc[0][row['Metric']])
            observed = row['Value']
            error = abs(observed - expected) if observed is not None else None
            comparisons.append({'dataset': case['dataset_id'], 'method': method, 'metric': row['Metric'],
                'published': expected, 'recomputed': observed, 'absolute_error': error,
                'within_tolerance': error is not None and error <= TOLERANCE})
    pd.DataFrame(comparisons).to_csv(OUT / 'correlation_reproduction.tsv', sep='\t', index=False)
    normal_reported, normal_source = published_table(ROOT, 'Figure_2f_normal_slice_cnv_rmse.tsv')
    scale_audit = []
    for dataset, (filename, _, normal) in CASES.items():
        if not normal:
            continue
        data, source = published_table(ROOT, filename)
        for method, group in data[data['method'] != 'GT'].groupby('method'):
            alias = method.replace(' (cna)', ' (cnv)')
            match = normal_reported[(normal_reported['dataset'] == dataset) & (normal_reported['method_display'] == alias)]
            if len(match) != 1:
                raise ValueError('Unknown or duplicate published normal method')
            naive = float(np.sqrt(np.mean(group['value'].to_numpy() ** 2)))
            expected = float(match.iloc[0]['value'])
            scale_audit.append({'dataset': dataset, 'method': alias, 'bins': len(group),
                'figure_mean': float(group['value'].mean()), 'figure_sample_std': float(group['value'].std()),
                'naive_rmse_on_zscore': naive, 'published_unstandardized_rmse': expected,
                'numerically_equal': abs(naive - expected) <= TOLERANCE,
                'eligible_for_raw_rmse': False, 'source_sha256': source['sha256']})
    pd.DataFrame(scale_audit).to_csv(OUT / 'normal_scale_audit.tsv', sep='\t', index=False)
    result = {'status': 'correlations_reproduced' if all(r['within_tolerance'] for r in comparisons) else 'correlation_discrepancy',
        'suite_status': suite['status'], 'suite_counts': suite['counts'], 'source_catalog_sha256': sha256(CATALOG),
        'reported_correlations_sha256': reported_source['sha256'], 'reported_rmse_sha256': normal_source['sha256'],
        'comparison_tolerance_absolute': TOLERANCE, 'correlation_values_checked': len(comparisons),
        'correlation_values_matched': sum(r['within_tolerance'] for r in comparisons),
        'maximum_absolute_error': max(r['absolute_error'] for r in comparisons if r['absolute_error'] is not None),
        'normal_figure_tracks_checked': len(scale_audit),
        'normal_naive_rmse_mismatches': sum(not r['numerically_equal'] for r in scale_audit),
        'normal_raw_rmse_reproduced': False, 'locally_executed_methods': False,
        'scope': 'Numerical reproduction from published outputs, not execution of 13 methods or evaluation of a new bioalgo algorithm',
        'limitations': ['Standardization preserves PCC, but removes amplitude needed for raw RMSE.',
            'Even an all-zero standardized track is insufficient by itself to reconstruct the original unstandardized signal.',
            'No AUC/F1, segmentation, absolute copy or WGD labels are derived from z-scores.']}
    write_json(OUT / 'result.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
