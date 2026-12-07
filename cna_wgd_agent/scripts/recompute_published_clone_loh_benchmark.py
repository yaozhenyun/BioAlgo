"""Recompute published LOH metrics and selected native CRC clone metrics."""
import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.stats import pearsonr

from bioalgo.benchmark_clone_profiles import _read_profile
from bioalgo.benchmark_published_dna import published_table
from bioalgo.benchmark_suite import run_suite
from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'data/st_cnabench/references/published_clone_loh_figures_v2/catalog.json'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--reuse-suite', type=Path, help='Hash-verified completed suite; redo only summary-table comparison')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    catalog = json.loads(CATALOG.read_text())
    spec = {'schema_version': '1.0', 'required_tasks': ['published_cn_loh', 'subclone_genomic_profile'], 'evaluations': []}
    for case in catalog['cases']:
        if sha256(ROOT / case['reference']) != case['reference_sha256']:
            raise ValueError('Reference changed')
        # Native F1 sweeps on continuous tracks are costly. Keep this selection
        # explicit; independent PCC below covers all six imported methods.
        names = case['published_profiles']
        if case['task'] == 'subclone_genomic_profile':
            names = {n: p for n, p in names.items() if n in {'Clonalscope-WGS', 'Clonalscope-NoWGS'}}
        spec['evaluations'].append({'id': case['dataset_id'], 'task': case['task'],
            'inputs': {n: str(ROOT / p) for n, p in names.items()}, 'truth': str(ROOT / case['reference']),
            'parameters': {'minimum_coverage': 1.0} if case['task'] == 'published_cn_loh' else {}})
    write_json(out / 'suite_spec.json', spec)
    suite_folder = out / 'suite'
    if args.reuse_suite:
        suite_folder = args.reuse_suite.resolve()
        if json.loads((suite_folder / 'suite_spec.json').read_text()) != spec:
            raise ValueError('Reused suite has different inputs or settings')
        suite = json.loads((suite_folder / 'result.json').read_text())
        if suite['status'] != 'completed':
            raise ValueError('Only completed suites may be reused')
        for row in suite['evaluations']:
            if sha256(suite_folder / row['result']) != row['result_sha256']:
                raise ValueError('Reused suite report changed')
        write_json(out / 'reused_suite.json', {'path': str(suite_folder), 'sha256': sha256(suite_folder / 'result.json')})
    else:
        suite = run_suite(ROOT, out / 'suite_spec.json', suite_folder)
    comparisons = []
    reported_loh, loh_source = published_table(ROOT, 'Figure_2c_metrics_heatmap_loh.tsv')
    reported_crc, crc_source = published_table(ROOT, 'Figure_4d_subclone_detection_metric.tsv')

    def compare(dataset, method, metric, observed, expected, scope):
        observed = float(observed) if observed is not None and np.isfinite(observed) else None
        expected = float(expected) if expected is not None and np.isfinite(expected) else None
        error = abs(observed - expected) if observed is not None and expected is not None else None
        comparisons.append({'dataset': dataset, 'method': method, 'metric': metric, 'scope': scope,
            'observed': observed, 'published': expected, 'absolute_error': error,
            'both_undefined': observed is None and expected is None,
            'within_tolerance': error is not None and error <= 1e-8})

    for case in catalog['cases']:
        path = suite_folder / case['dataset_id'] / 'result.json'
        if not path.exists():
            raise ValueError('Evaluation did not emit result: ' + case['dataset_id'])
        result = json.loads(path.read_text())
        if case['task'] == 'published_cn_loh':
            for row in result['metrics']:
                display = result['predictions'][row['Method']]['metadata']['source_method_display']
                display = {'Numbat(cnv)': 'Numbat (cnv)', 'Xclone(cnv)': 'Xclone (cnv)'}.get(display, display)
                match = reported_loh[(reported_loh.Section == case['dataset_id']) & (reported_loh.Method == display)]
                if len(match) != 1:
                    raise ValueError('Ambiguous reported LOH metric')
                compare(case['dataset_id'], display, row['Metric'], row['Value'], match.iloc[0][row['Metric']], 'native_metrics')
        else:
            _, gt = _read_profile(ROOT / case['reference'], truth=True)
            for name, manifest in case['published_profiles'].items():
                meta, pred = _read_profile(ROOT / manifest)
                display = {'Clonalscope_WGS': 'Clonalscope (WGS)', 'Clonalscope_NoWGS': 'Clonalscope (NoWGS)'}.get(meta['source_method_display'], meta['source_method_display'])
                for gt_clone, prefix in [('GT_2', 'Subclone1'), ('GT_3', 'Subclone2')]:
                    truth = gt[gt.Clone_ID == gt_clone].set_index('BinID').CN_Score
                    values = []
                    for _, clone in pred.groupby('Clone_ID'):
                        series = clone.set_index('BinID').CN_Score.reindex(truth.index)
                        if series.isna().any():
                            raise ValueError('Missing published clone bins')
                        if np.ptp(series) > 0 and np.ptp(truth) > 0:
                            values.append(float(pearsonr(truth, series).statistic))
                    metric = prefix + ' Max PCC'
                    expected = reported_crc[(reported_crc.method == display) & (reported_crc.metric == metric)]
                    if len(expected) != 1:
                        raise ValueError('Ambiguous reported CRC metric')
                    compare(case['dataset_id'], display, metric, max(values) if values else None, expected.iloc[0]['value'], 'independent_source_pcc')
                    if name in result['metrics']:
                        row = next(r for r in result['metrics'][name]['per_truth_clone'] if r['truth_clone'] == gt_clone)
                        if abs(row['best_pcc'] - max(values)) > 1e-8:
                            raise ValueError('Native and direct PCC disagree')
                        metric = prefix + ' Max F1'
                        expected = reported_crc[(reported_crc.method == display) & (reported_crc.metric == metric)]
                        compare(case['dataset_id'], display, metric, row['best_max_f1'], expected.iloc[0]['value'], 'native_metrics')
    pd.DataFrame(comparisons).to_csv(out / 'reproduction.tsv', sep='\t', index=False)
    result = {'status': 'reproduced' if all(r['within_tolerance'] for r in comparisons) else 'published_metric_discrepancy',
        'suite_status': suite['status'], 'suite_counts': suite['counts'], 'catalog_sha256': sha256(CATALOG),
        'summary_source_hashes': {'LOH': loh_source['sha256'], 'CRC': crc_source['sha256']},
        'values_checked': len(comparisons), 'values_matched': sum(r['within_tolerance'] for r in comparisons),
        'both_undefined_count': sum(r['both_undefined'] for r in comparisons),
        'finite_comparisons': sum(r['absolute_error'] is not None for r in comparisons),
        'maximum_absolute_error': max(r['absolute_error'] for r in comparisons if r['absolute_error'] is not None),
        'locally_executed_callers': False, 'new_model_requests': 0,
        'scope': '30 native LOH values; 12 direct CRC PCC values; 4 selected native CRC F1 values. No spot-label or WGD evaluation.'}
    write_json(out / 'result.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
