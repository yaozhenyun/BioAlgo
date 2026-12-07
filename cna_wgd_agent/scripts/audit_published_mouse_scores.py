"""Check mapped mouse correlations against direct published-coordinate joins."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bioalgo.benchmark_published_dna import published_table
from bioalgo.benchmark_published_mouse import TABLES
from bioalgo.datasets import dataset_registry
from bioalgo.util import read_json, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]


def direct_corr(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report_path = args.report.resolve()
    report = read_json(report_path)
    if report['task'] != 'published_mouse_clone_correlation' or report['common_reference_coverage'] != 1:
        raise ValueError('This reproduction audit expects the full published-bin comparison')
    main, main_record = published_table(ROOT, next(iter(TABLES)))
    truth = main[main.method == 'GT']
    checks = []
    for method, values in report['metrics'].items():
        metadata = report['profiles'][method]['metadata']
        source, record = published_table(ROOT, metadata['source_table'])
        if record['sha256'] != metadata['source_table_sha256'] or record['sha256'] != TABLES[metadata['source_table']]:
            raise ValueError('Source identity changed')
        source = source[source.method == metadata['source_method_display']]
        for pair in values['pairs']:
            joined = truth[truth.clone_id == pair['truth_clone']].merge(
                source[source.clone_id == pair['prediction_clone']], on=['chromosome', 'start', 'end'],
                suffixes=('_truth', '_prediction'), validate='one_to_one')
            if len(joined) != 4842:
                raise ValueError('Incomplete direct coordinate join')
            x, y = joined.value_truth, joined.value_prediction
            expected = {'pcc': direct_corr(x, y),
                        'spearman': direct_corr(x.rank(method='average'), y.rank(method='average'))}
            for metric, value in expected.items():
                observed = pair[metric]
                error = None if value is None or observed is None else abs(value - observed)
                checks.append({'method': method, 'truth_clone': pair['truth_clone'],
                    'prediction_clone': pair['prediction_clone'], 'metric': metric, 'reported': observed,
                    'direct_source_value': value, 'absolute_error': error,
                    'both_undefined': value is None and observed is None,
                    'agrees': (value is None and observed is None) or (error is not None and error <= 1e-12)})
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(checks).to_csv(out / 'direct_comparison.tsv', sep='\t', index=False)
    registry = dataset_registry(ROOT)
    write_json(out / 'registry.json', registry)
    summary = {'status': 'verified' if all(r['agrees'] for r in checks) else 'discrepancy',
        'report_sha256': sha256(report_path), 'main_source_sha256': main_record['sha256'],
        'source_tables': TABLES, 'values_checked': len(checks),
        'finite_values_matched': sum(r['agrees'] and not r['both_undefined'] for r in checks),
        'undefined_values_preserved': sum(r['both_undefined'] for r in checks),
        'maximum_absolute_error': max(r['absolute_error'] for r in checks if r['absolute_error'] is not None),
        'registry_sha256': sha256(out / 'registry.json'),
        'scope': 'Independent arithmetic against original published tables; not local caller execution or comparison to unavailable raw-log2 F1 truth'}
    write_json(out / 'result.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
