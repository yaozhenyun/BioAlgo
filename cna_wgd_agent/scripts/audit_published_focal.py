"""Audit published focal counts and sensitivities without inventing recovered events."""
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
        raise FileExistsError('Fresh output required')
    root = Path(__file__).resolve().parents[1]
    base = root / 'data/st_cnabench/paper_assets/source_tables'
    catalog = read_json(base / 'catalog.json')
    names = ['Supplementary_Figure_8a_Focal_CNV_counts.tsv', 'Supplementary_Figure_8b_Focal_CNV_sensitivity.tsv']
    hashes = {}
    for name in names:
        source = next(r for r in catalog['files'] if r['file'] == name)
        hashes[name] = sha256(base / name)
        if hashes[name] != source['sha256']:
            raise ValueError('Published source table changed')
    counts, scores = [pd.read_csv(base / name, sep='\t') for name in names]
    mapping = {'All CNVs': 'All CNVs', 'Focal Type 1 (<3MB)': 'Type1 Focal CNV',
               'Focal Type 2 (<25% Arm)': 'Type2 Focal CNV'}
    scores['source_scale'] = scores.scale
    scores['scale'] = scores.source_scale.map(mapping)
    keys = ['dataset', 'panel', 'scale']
    if scores.scale.isna().any() or counts.duplicated(keys).any() or scores.duplicated(keys + ['method']).any():
        raise ValueError('Unexpected focal labels or duplicated source keys')
    if (not np.isfinite(counts['count']).all() or (counts['count'] < 0).any()
            or not np.equal(counts['count'], np.floor(counts['count'])).all()
            or not np.isfinite(scores.sensitivity).all() or not scores.sensitivity.between(0, 1).all()):
        raise ValueError('Invalid source counts or sensitivity')
    joined = scores.merge(counts, on=keys, how='left', validate='many_to_one')
    if joined['count'].isna().any():
        raise ValueError('Sensitivity row has no published event-count key')
    joined['sensitivity_times_count'] = joined.sensitivity * joined['count']
    # Integer compatibility is necessary, not sufficient, for a recovered-event
    # numerator. Never round this product and call it a recovered event count.
    joined['compatible_with_integer_recovered_count'] = np.isclose(
        joined.sensitivity_times_count, np.round(joined.sensitivity_times_count), rtol=0, atol=1e-6)
    methods = list(scores.method.unique())
    rows, exclusions = [], []
    for (panel, scale), truth in counts.groupby(['panel', 'scale'], sort=False):
        positive = truth[truth['count'] > 0]
        available = joined[(joined.panel == panel) & (joined.scale == scale)]
        common = set(positive.dataset)
        for method in methods:
            common &= set(available[available.method == method].dataset)
        missing = sorted(set(positive.dataset) - common)
        exclusions.extend({'panel': panel, 'scale': scale, 'dataset': ds,
                           'reason': 'Positive event count lacks sensitivity for at least one declared method'} for ds in missing)
        for method in methods:
            frame = available[(available.method == method) & available.dataset.isin(common)]
            denominator = int(frame['count'].sum())
            rows.append({'panel': panel, 'scale': scale, 'method': method,
                         'declared_datasets': len(truth), 'positive_event_datasets': len(positive),
                         'common_scored_datasets': len(common), 'zero_event_datasets': int((truth['count'] == 0).sum()),
                         'event_count_weight_denominator': denominator,
                         'weighted_published_sensitivity': float(frame.sensitivity_times_count.sum() / denominator) if denominator else None,
                         'status': 'partial' if missing else ('completed' if denominator else 'undefined')})
    incompatible = joined[(joined['count'] > 0) & ~joined.compatible_with_integer_recovered_count]
    args.output.mkdir(parents=True)
    joined.to_csv(args.output / 'joined_source_rows.tsv', sep='\t', index=False)
    incompatible.to_csv(args.output / 'noninteger_event_numerators.tsv', sep='\t', index=False)
    pd.DataFrame(rows).to_csv(args.output / 'weighted_published_sensitivity.tsv', sep='\t', index=False)
    result = {'status': 'partial' if len(incompatible) or exclusions else 'verified', 'origin': 'published_reference',
              'source_sha256': hashes, 'scale_mapping': mapping, 'datasets': int(counts.dataset.nunique()),
              'methods': methods, 'count_rows': len(counts), 'sensitivity_rows': len(scores),
              'paired_rows': len(joined), 'noninteger_recovered_event_products': len(incompatible),
              'common_panel_exclusions': exclusions, 'summary_rows': len(rows),
              'event_level_reproduction_established': False,
              'limitations': ['Count-weighted published sensitivity is recomputed on a fixed common method panel; it is not a reconstructed integer event-recovery rate.',
                             'Noninteger sensitivity*event_count contradicts that count being its exact event-recall denominator; products are not rounded into invented events.',
                             'Zero-event datasets contribute zero weight, not a scored zero recall.',
                             'Raw segment/call correspondence is absent from these two tables; exact original focal recovery cannot be reconstructed from them alone.'],
              'api_calls': 0}
    write_json(args.output / 'result.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'common_panel_exclusions'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
