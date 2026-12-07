"""Verify Supplementary Figure 17 scaling and remaining CRC clone correlations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from bioalgo.benchmark_published_dna import published_table
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ['Supplementary_Figure_17a_InferCNV_GT_AB_clustered_karyogram.tsv',
    'Supplementary_Figure_17b_SCEVAN_GT_AB_clustered_karyogram.tsv',
    'Supplementary_Figure_17c_Xclone_Numbat_GT_AB_clustered_karyogram.tsv']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    main, main_record = published_table(ROOT, 'Figure_4a_unified_clustered_karyogram.tsv')
    main = main[(main.component == 'CNA_score') & (main.method == 'GT')]
    summary, summary_record = published_table(ROOT, 'Figure_4d_subclone_detection_metric.tsv')
    scale, correlations = [], []
    coordinates = ['chromosome', 'start', 'end']
    for name in SOURCES:
        frame, record = published_table(ROOT, name)
        for clone, group in frame[frame.method == 'GT'].groupby('clone_id'):
            joined = group.merge(main[main.clone_id == clone], on=coordinates,
                suffixes=('_supp', '_main'), validate='one_to_one')
            if len(joined) != 10213 or len(joined) != len(group):
                raise ValueError('Incomplete reference coordinate match')
            x, y = joined.value_main.to_numpy(), joined.value_supp.to_numpy()
            error = float(np.max(np.abs((x - x.mean()) / x.std(ddof=1) - y)))
            if not np.isfinite(error) or error > 1e-12:
                raise ValueError('Supplementary GT is not the declared per-clone sample-standardized main GT')
            scale.append({'source': name, 'source_sha256': record['sha256'], 'clone': clone,
                'bins': len(joined), 'supp_mean': float(y.mean()), 'supp_std_ddof1': float(y.std(ddof=1)),
                'raw_log2_difference': float(np.max(np.abs(x-y))), 'per_clone_zscore_error_ddof1': error})
        for method, pred in frame[frame.method != 'GT'].groupby('method'):
            for clone, prefix in [('GT_2', 'Subclone1'), ('GT_3', 'Subclone2')]:
                values = []
                for pred_clone, rows in pred.groupby('clone_id'):
                    joined = rows.merge(main[main.clone_id == clone], on=coordinates,
                        suffixes=('_pred', '_gt'), validate='one_to_one')
                    if len(joined) != 10213 or not np.isfinite(joined[['value_gt', 'value_pred']]).all().all():
                        raise ValueError('Missing genomic bins or scores')
                    values.append({'pred_clone': pred_clone,
                        'pcc': float(pearsonr(joined.value_gt, joined.value_pred).statistic)})
                if not all(np.isfinite(v['pcc']) for v in values):
                    raise ValueError('Undefined pair requires explicit missing-value handling')
                best = max(values, key=lambda r: r['pcc'])
                metric = prefix + ' Max PCC'
                expected = summary[(summary.method == method) & (summary.metric == metric)]
                if len(expected) != 1:
                    raise ValueError('Summary entry not unique')
                published = float(expected.iloc[0]['value'])
                error = abs(best['pcc'] - published)
                correlations.append({'method': method, 'metric': metric, 'observed': best['pcc'],
                    'published': published, 'absolute_error': error, 'within_1e8': error <= 1e-8,
                    'all_pairs': values, 'source': name, 'source_sha256': record['sha256']})
    pd.DataFrame(scale).to_csv(out / 'scale_checks.tsv', sep='\t', index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != 'all_pairs'} for r in correlations]).to_csv(
        out / 'correlations.tsv', sep='\t', index=False)
    result = {'status': 'audited', 'main_source_sha256': main_record['sha256'],
        'summary_source_sha256': summary_record['sha256'], 'scale_checks': scale,
        'correlations': correlations, 'values_checked': len(correlations),
        'values_matched': sum(r['within_1e8'] for r in correlations),
        'scope': 'Scale-invariant PCC only; z-scored plot GT is not log2 DNA truth for fixed event thresholds.'}
    write_json(out / 'result.json', result)
    print(json.dumps({'status': result['status'], 'values_checked': result['values_checked'],
                      'values_matched': result['values_matched']}), flush=True)


if __name__ == '__main__':
    main()
