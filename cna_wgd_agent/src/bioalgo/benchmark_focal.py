"""Explicit event-level focal recovery, distinct from native bin sensitivity."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import BENCH_COMMIT
from .real_benchmark import file_hash
from .util import write_json

SCALES = ('all_events', 'focal_type1', 'focal_type2')
POLICY = 'GT-centered altered-event recovery with >=50% reciprocal overlap; direction-agnostic; full GT event denominator'


def annotate_focal_events(events, chromosome_info):
    result = events.copy()
    result['Length'] = result.End - result.Start
    result['Focal_Type1'] = result.Length < 3_000_000
    flags = []
    for row in result.itertuples():
        info = chromosome_info.get(str(row.Chromosome))
        if info is None:
            flags.append(None)
            continue
        cen, length = info['cen'], info['len']
        if not 0 < cen < length or row.End > length:
            raise ValueError('Event outside declared chromosome/arm bounds')
        arm = cen if (row.Start + row.End) / 2 < cen else length - cen
        flags.append(bool(row.Length < 0.25 * arm))
    result['Focal_Type2'] = pd.Series(flags, index=result.index, dtype='boolean')
    return result


def focal_recovery(events, match_rows):
    if [r['truth_segment'] for r in match_rows] != list(events.index):
        raise ValueError('Focal truth event/match denominator mismatch')
    recovered = pd.Series([r['matched_prediction'] is not None for r in match_rows], index=events.index, dtype=bool)
    masks = {'all_events': pd.Series(True, index=events.index),
             'focal_type1': events.Focal_Type1, 'focal_type2': events.Focal_Type2.fillna(False)}
    metrics = {}
    for scale, mask in masks.items():
        total = int(mask.sum())
        found = int((mask & recovered).sum())
        unknown = int(events.Focal_Type2.isna().sum()) if scale == 'focal_type2' else 0
        metrics[scale] = {'truth_events': total, 'recovered_events': found,
                          'unknown_classification_events': unknown,
                          'event_recall': found / total if total else None,
                          'status': 'partial' if unknown else ('completed' if total else 'undefined')}
    return metrics


def summarize_focal(spec_path, output):
    """Pool counts across a fixed common dataset panel; never average bin scores."""
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    methods = spec.get('methods')
    datasets = spec.get('datasets')
    if (spec.get('schema_version') != '1.0' or not isinstance(methods, list) or not methods
            or any(not isinstance(v, str) or not v for v in methods) or len(set(methods)) != len(methods)
            or not isinstance(datasets, list) or not datasets or not spec.get('comparison_protocol')):
        raise ValueError('Explicit methods, dataset panel and comparison protocol required')
    seen, expected_truth, included, excluded, rows, reports = set(), set(), [], [], [], []
    for case in datasets:
        name = case.get('dataset_id')
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError('Unique dataset IDs required')
        seen.add(name)
        if case.get('unavailable_reason'):
            excluded.append({'dataset_id': name, 'reason': case['unavailable_reason']})
            continue
        path = (spec_path.parent / case['path']).resolve()
        if file_hash(path) != case['sha256']:
            raise ValueError('Focal report hash mismatch')
        report = json.loads(path.read_text())
        if report.get('task') != 'segmentation_accuracy' or report.get('upstream_commit') != BENCH_COMMIT or report.get('truth', {}).get('dataset_id') != name:
            raise ValueError('Expected matching segmentation report, sample and pinned upstream')
        track = report.get('focal_event_recovery', {})
        reports.append({'dataset_id': name, 'path': str(path), 'sha256': case['sha256']})
        if track.get('policy') != POLICY or track.get('definition_version') != '1.0':
            excluded.append({'dataset_id': name, 'reason': 'No compatible event-level focal track; native bin metrics cannot be substituted'})
            continue
        identity = (report['truth'].get('patient_id'), report['truth'].get('sha256'))
        if not all(identity) or identity in expected_truth:
            raise ValueError('Missing or repeated DNA reference; repeated views cannot inflate the event denominator')
        expected_truth.add(identity)
        scores = track.get('methods', {})
        if any(m not in scores for m in methods):
            excluded.append({'dataset_id': name, 'reason': 'Incomplete fixed method panel'})
            continue
        counts = {}
        for method in methods:
            if set(scores[method]) != set(SCALES):
                raise ValueError('All three event scales required')
            for scale in SCALES:
                value = scores[method][scale]
                n, k, unknown = [value.get(key) for key in ('truth_events', 'recovered_events', 'unknown_classification_events')]
                if any(type(v) is not int or v < 0 for v in (n, k, unknown)) or k > n:
                    raise ValueError('Invalid integer event counts')
                ratio = value.get('event_recall')
                if (n == 0 and ratio is not None) or (n and (isinstance(ratio, bool) or not isinstance(ratio, (float, int)) or not np.isfinite(ratio) or abs(ratio - k / n) > 1e-12)):
                    raise ValueError('Event recall disagrees with count denominator')
                counts[(method, scale)] = (n, k, unknown)
            all_n, all_k, all_unknown = counts[(method, 'all_events')]
            if all_unknown or counts[(method, 'focal_type1')][2]:
                raise ValueError('Only chromosome-arm classification may be unknown')
            if any(counts[(method, s)][0] > all_n or counts[(method, s)][1] > all_k
                   or counts[(method, s)][2] + counts[(method, s)][0] > all_n for s in SCALES[1:]):
                raise ValueError('Focal subsets exceed all-event counts')
        if any(len({(counts[(m, s)][0], counts[(m, s)][2]) for m in methods}) != 1 for s in SCALES):
            raise ValueError('Methods do not share truth event denominators')
        if any(v[2] for v in counts.values()):
            excluded.append({'dataset_id': name, 'reason': 'Unknown chromosome-arm classification; no silent event deletion'})
            continue
        included.append(name)
        rows.extend({'dataset_id': name, 'method': m, 'scale': s, 'truth_events': n, 'recovered_events': k}
                    for (m, s), (n, k, _) in counts.items())
    summaries = []
    for method in methods:
        for scale in SCALES:
            values = [v for v in rows if v['method'] == method and v['scale'] == scale]
            n, k = sum(v['truth_events'] for v in values), sum(v['recovered_events'] for v in values)
            summaries.append({'method': method, 'scale': scale, 'truth_events': n, 'recovered_events': k,
                              'event_count_weighted_recall': k / n if n else None})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows, columns=['dataset_id', 'method', 'scale', 'truth_events', 'recovered_events']).to_csv(output / 'dataset_event_counts.tsv', sep='\t', index=False)
    pd.DataFrame(summaries).to_csv(output / 'weighted_event_recall.tsv', sep='\t', index=False)
    result = {'status': 'blocked' if not included else ('partial' if excluded or any(v['event_count_weighted_recall'] is None for v in summaries) else 'completed'),
              'task': 'focal_event_recovery_summary', 'spec_sha256': file_hash(spec_path),
              'comparison_protocol': spec['comparison_protocol'], 'methods': methods,
              'expected_datasets': len(datasets), 'included_datasets': included, 'excluded_datasets': excluded,
              'reports': reports, 'metrics': summaries, 'overall_accuracy_score': None,
              'policy': POLICY, 'aggregation': 'sum(recovered truth events) / sum(truth events), not equal-dataset or study-balanced averaging',
              'limitations': ['Explicit local event-recovery extension, not exact reproduction of published focal sensitivities.',
                             'Direction-agnostic calls; does not establish gain/loss state correctness.',
                             'Missing candidates exclude a dataset for every method; subset scores remain partial.',
                             'Zero truth events have undefined recall, never zero or perfect performance.']}
    write_json(output / 'spec.json', spec)
    write_json(output / 'result.json', result)
    return result
