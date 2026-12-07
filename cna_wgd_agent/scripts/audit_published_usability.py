"""Check published usability components; preserve figure normalization discrepancies."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bioalgo.util import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Fresh audit directory required')
    root = Path(__file__).resolve().parents[1]
    tables = root / 'data/st_cnabench/paper_assets/source_tables'
    catalog = read_json(tables / 'catalog.json')
    names = ['Supplementary_Figure_23_usability_matrix.tsv', 'Figure_6a_performance_summary_matrix.tsv']
    hashes = {}
    for name in names:
        record = next(r for r in catalog['files'] if r['file'] == name)
        digest = sha256(tables / name)
        if digest != record['sha256']:
            raise ValueError('Published source table hash mismatch')
        hashes[name] = digest
    data = pd.read_csv(tables / names[0], sep='\t')
    criteria = {'Tutorial', 'Bug_Fixing', 'Input_Compat', 'Output_Interp', 'Install_Ease', 'Efficiency'}
    rows = []
    for method, frame in data.groupby('method', sort=False):
        if frame.metric.duplicated().any() or set(frame.metric) != criteria | {'total_score', 'category_rank'} or frame.category.nunique() != 1:
            raise ValueError('Unexpected source usability dimensions')
        scores = frame.set_index('metric').value
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite source usability value')
        total = float(scores.loc[sorted(criteria)].sum())
        rows.append({'method': method, 'category': frame.category.iloc[0],
                     'component_sum': total, 'published_total': float(scores.total_score),
                     'published_category_rank': float(scores.category_rank)})
    totals = pd.DataFrame(rows)
    totals['computed_category_rank'] = totals.groupby('category').component_sum.rank(ascending=False, method='average')
    totals['category_size'] = totals.groupby('category').method.transform('count')
    totals['category_normalized_score'] = 1 - (totals.computed_category_rank - 1) / (totals.category_size - 1)
    totals['total_matches'] = totals.component_sum == totals.published_total
    totals['rank_matches'] = totals.computed_category_rank == totals.published_category_rank
    figure = pd.read_csv(tables / names[1], sep='\t')
    figure = figure[(figure.group == 'Practicality') & (figure.label == 'Usability')].copy()
    figure['base_method'] = figure.method.str.replace(r' \([^)]*\)$', '', regex=True)
    compared = figure.merge(totals, left_on='base_method', right_on='method', how='left', suffixes=('_figure', '_source'), validate='many_to_one')
    compared['normalization_matches'] = np.isclose(compared.adjust_score, compared.category_normalized_score, atol=1e-12, rtol=0)
    scored = compared.adjust_score.notna() & compared.category_normalized_score.notna()
    mismatches = compared.loc[scored & ~compared.normalization_matches,
                              ['method_figure', 'category', 'adjust_score', 'category_normalized_score']].to_dict(orient='records')
    args.output.mkdir(parents=True)
    totals.to_csv(args.output / 'component_audit.tsv', sep='\t', index=False)
    compared.to_csv(args.output / 'figure_comparison.tsv', sep='\t', index=False)
    result = {'status': 'partial' if mismatches or not totals.total_matches.all() or not totals.rank_matches.all() else 'verified',
              'origin': 'published_reference', 'source_sha256': hashes,
              'methods': len(totals), 'matching_component_totals': int(totals.total_matches.sum()),
              'matching_category_ranks': int(totals.rank_matches.sum()),
              'comparable_figure_rows': int(scored.sum()), 'normalization_discrepancies': mismatches,
              'unscored_figure_rows': compared.loc[~scored, 'method_figure'].tolist(),
              'interpretation': 'Supplementary category ranks are checked within their published categories. Figure 6 normalization is compared with 1-(rank-1)/(category N-1); disagreement is preserved, not corrected or silently called reproduction.',
              'limitations': ['Historical author ratings, not local usability reviews or ratings of newly generated algorithms.',
                              'The source includes Efficiency in usability; preserve this author choice and disclose possible overlap with separately ranked runtime/memory.',
                              'No local practical-applicability rank can reuse these ratings by relabelling method names.'],
              'api_calls': 0}
    write_json(args.output / 'result.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
