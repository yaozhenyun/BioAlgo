"""Compare direct source-table correlations with adapter and paper-summary values."""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr, spearmanr

from bioalgo.benchmark_published_dna import CASES, published_table
from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/benchmark-published-dna-reproduction-20260924'


def main():
    prior = pd.read_csv(RUN / 'correlation_reproduction.tsv', sep='\t')
    rows = []
    for dataset, (filename, _, normal) in CASES.items():
        if normal:
            continue
        original, source = published_table(ROOT, filename)
        for precision, data in [('default', original), ('round_trip', pd.read_csv(
                ROOT / 'data/st_cnabench/paper_assets/source_tables' / filename,
                sep='\t', float_precision='round_trip'))]:
            wide = data[data['track'] == 'CNA'].pivot(index='bin_id', columns='method', values='value')
            for method in wide.columns:
                if method == 'GT':
                    continue
                for metric, function in [('PCC', pearsonr), ('Spearman_CC', spearmanr)]:
                    direct = float(function(wide['GT'], wide[method]).statistic)
                    matched = prior[(prior['dataset'] == dataset) & (prior['method'] == method.replace(' (cna)', ' (cnv)')) & (prior['metric'] == metric)]
                    if len(matched) != 1:
                        raise ValueError('Unique prior correlation row required')
                    item = matched.iloc[0]
                    rows.append({'dataset': dataset, 'method': item['method'], 'metric': metric,
                        'float_parser': precision, 'direct_source_value': direct,
                        'adapter_value': float(item['recomputed']), 'published_summary_value': float(item['published']),
                        'direct_vs_adapter_error': abs(direct - item['recomputed']),
                        'direct_vs_published_error': abs(direct - item['published']),
                        'source_sha256': source['sha256']})
    frame = pd.DataFrame(rows)
    frame.to_csv(RUN / 'direct_source_correlations.tsv', sep='\t', index=False)
    summary = {'status': 'adapter_agrees_with_figure_source' if (frame['direct_vs_adapter_error'] <= 1e-8).all() else 'adapter_discrepancy',
        'prior_report_sha256': sha256(RUN / 'result.json'), 'direct_computations': len(frame),
        'maximum_direct_vs_adapter_error': float(frame['direct_vs_adapter_error'].max()),
        'published_summary_discrepancies_by_parser': frame.assign(mismatch=frame['direct_vs_published_error'] > 1e-8).groupby('float_parser')['mismatch'].sum().astype(int).to_dict(),
        'interpretation': 'Direct source-table calculations reproduce the adapter, while some published summary correlations differ. Parsing precision does not explain the material differences.',
        'cause_of_source_summary_differences': 'Unresolved; raw pre-figure method outputs and exact source-export scripts are not available here.',
        'policy': 'Do not tune values, thresholds or tolerance to force agreement. Do not claim exact paper reproduction.'}
    write_json(RUN / 'source_consistency_audit.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
