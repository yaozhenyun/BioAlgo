"""Paper equations 1-2: altered-region overlap and GT-centered segment recovery.

This supplements the pinned upstream code; it does not claim a native upstream
implementation. FACETS VCF coordinates are explicitly converted to half-open.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .datasets import BENCH_COMMIT
from .real_benchmark import checked_artifact, checked_facets_truth, file_hash
from .util import write_json


def _validate(frame):
    frame = frame.copy()
    if frame.isna().any().any():
        raise ValueError('Missing segment field')
    frame['Chromosome'] = frame.Chromosome.astype(str).str.replace(r'^chr', '', regex=True)
    if not frame.Chromosome.isin([str(i) for i in range(1, 23)] + ['X', 'Y']).all():
        raise ValueError('Unsupported chromosome')
    coords = frame[['Start', 'End']].to_numpy(float)
    if not np.isfinite(coords).all() or not np.equal(coords, np.floor(coords)).all():
        raise ValueError('Coordinates must be finite integers')
    frame[['Start', 'End']] = frame[['Start', 'End']].astype('int64')
    if (frame.Start < 0).any() or (frame.End <= frame.Start).any():
        raise ValueError('Invalid segment interval')
    frame = frame.sort_values(['Chromosome', 'Start', 'End']).reset_index(drop=True)
    for _, group in frame.groupby('Chromosome'):
        if (group.Start.to_numpy()[1:] < np.maximum.accumulate(group.End.to_numpy())[:-1]).any():
            raise ValueError('Overlapping segments; caller event boundaries must be unambiguous')
    return frame


def _overlap_length(left, right):
    """Both inputs contain nonoverlapping half-open intervals, sorted by start."""
    i = j = total = 0
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        total += max(0, min(a[1], b[1]) - max(a[0], b[0]))
        if a[1] <= b[1]:
            i += 1
        else:
            j += 1
    return int(total)


def score_segments(truth_events, predictions, assayed):
    """All truth events count; boundary error is defined only for matched pairs."""
    matches, rows = [], []
    truth_bp = int((truth_events.End - truth_events.Start).sum())
    predicted_bp = int((predictions.End - predictions.Start).sum())
    overlap = covered_predicted = 0
    for chrom, pred_chr in predictions.groupby('Chromosome'):
        p = pred_chr[['Start', 'End']].to_numpy()
        g = truth_events.loc[truth_events.Chromosome == chrom, ['Start', 'End']].to_numpy()
        a = assayed.loc[assayed.Chromosome == chrom, ['Start', 'End']].to_numpy()
        overlap += _overlap_length(g, p)
        covered_predicted += _overlap_length(a, p)
    for gt_id, gt in truth_events.iterrows():
        length = int(gt.End - gt.Start)
        candidates = predictions[predictions.Chromosome == gt.Chromosome]
        eligible = []
        for pred_id, pred in candidates.iterrows():
            intersection = max(0, min(gt.End, pred.End) - max(gt.Start, pred.Start))
            pred_length = int(pred.End - pred.Start)
            if intersection * 2 >= length and intersection * 2 >= pred_length:
                error = (abs(int(pred.Start - gt.Start)) + abs(int(pred.End - gt.End))) / (2 * length)
                iou = intersection / (length + pred_length - intersection)
                eligible.append((float(iou), float(error), int(pred.Start), int(pred.End), int(pred_id)))
        eligible.sort(key=lambda x: (-x[0], x[1], x[2], x[3], x[4]))
        selected = eligible[0] if eligible else None
        rows.append({'truth_segment': int(gt_id), 'Chromosome': gt.Chromosome,
                     'Start': int(gt.Start), 'End': int(gt.End), 'eligible_prediction_count': len(eligible),
                     'matched_prediction': selected[4] if selected else None,
                     'boundary_error': selected[1] if selected else None})
        for iou, error, start, end, pred_id in eligible:
            matches.append({'truth_segment': int(gt_id), 'prediction_segment': pred_id,
                            'pair_iou': iou, 'boundary_error': error, 'selected': pred_id == selected[4]})
    errors = [row['boundary_error'] for row in rows if row['boundary_error'] is not None]
    union = truth_bp + covered_predicted - overlap
    return {'n_truth_events': len(truth_events), 'n_predicted_events': len(predictions),
            'n_matched_truth_events': len(errors), 'matching_rate': len(errors) / len(truth_events) if len(truth_events) else None,
            'mean_boundary_error': float(np.mean(errors)) if errors else None,
            'altered_region_iou': overlap / union if union else None,
            'truth_altered_bp': truth_bp, 'predicted_altered_bp': predicted_bp,
            'predicted_bp_within_dna_coverage': covered_predicted,
            'predicted_bp_outside_dna_coverage': predicted_bp - covered_predicted,
            'intersection_bp': overlap, 'union_bp_within_dna_coverage': union}, rows, matches


def evaluate_segmentation(root, predictions, truth_manifest, output):
    if not predictions or any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]*', n) or n == 'GT' for n in predictions):
        raise ValueError('Predictions with valid method names required')
    truth, vcf = checked_facets_truth(truth_manifest, require_minor=False, supported_builds=('GRCh38', 'GRCh37'))
    records = []
    for line in vcf.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        fields = line.split('\t')
        info = dict(item.split('=', 1) for item in fields[7].split(';') if '=' in item)
        records.append({'Chromosome': fields[0], 'Start': int(fields[1]) - 1,
                        'End': int(info['END']), 'TotalCopy': int(info['TCN_EM'])})
    assayed = _validate(pd.DataFrame(records))
    events = assayed.loc[assayed.TotalCopy != 2].reset_index(drop=True)
    from .benchmark_focal import annotate_focal_events, focal_recovery, POLICY
    from .real_benchmark import upstream
    upstream(root)
    if truth['genome_build'] == 'GRCh37':
        from .benchmark_grch37 import chromosome_info
        chromosome_reference, reference = chromosome_info(root)
    else:
        from st_cnabench.evaluate.utils.constants import HG38_INFO
        chromosome_reference = HG38_INFO
        reference = {'genome_build': 'GRCh38', 'implementation': 'Pinned native HG38_INFO'}
    events = annotate_focal_events(events, chromosome_reference)
    frames, provenance = {}, {}
    for name, manifest in predictions.items():
        meta, path = checked_artifact(manifest, 'segments')
        if any(meta.get(k) != truth.get(k) for k in ('dataset_id', 'patient_id', 'genome_build')):
            raise ValueError('Prediction/truth sample or build mismatch')
        if meta.get('interval_convention') != '0-based-half-open' or meta.get('segment_kind') != 'called_cna_events' or not meta.get('event_definition'):
            raise ValueError('Explicit half-open called CNA events required; gene intervals are not segments')
        if meta.get('analysis_unit') not in {'sample', 'section'} or meta.get('eligible_units') != [truth['dataset_id']]:
            raise ValueError('Bulk truth only supports one declared matched sample/section, not spot accuracy')
        frame = pd.read_csv(path, sep='\t', dtype={'Unit': str, 'Chromosome': str})
        if set(frame.columns) != {'Unit', 'Chromosome', 'Start', 'End'} or not set(frame.Unit) <= {truth['dataset_id']}:
            raise ValueError('Expected Unit/Chromosome/Start/End with matched sample ID')
        frames[name] = _validate(frame)
        provenance[name] = {'manifest_sha256': file_hash(manifest), 'metadata': meta}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    events.to_csv(output / 'truth_events.tsv', sep='\t', index=False)
    assayed.to_csv(output / 'dna_coverage.tsv', sep='\t', index=False)
    metrics, undefined, focal_metrics = {}, {}, {}
    for name, frame in frames.items():
        metric, rows, pairs = score_segments(events, frame, assayed)
        focal_metrics[name] = focal_recovery(events, rows)
        metrics[name] = metric
        if metric['mean_boundary_error'] is None:
            undefined[name] = 'No matched truth events; boundary error is undefined, not zero'
        pd.DataFrame(rows, columns=['truth_segment', 'Chromosome', 'Start', 'End', 'eligible_prediction_count', 'matched_prediction', 'boundary_error']).to_csv(output / f'{name}.truth_matches.tsv', sep='\t', index=False)
        pd.DataFrame(pairs, columns=['truth_segment', 'prediction_segment', 'pair_iou', 'boundary_error', 'selected']).to_csv(output / f'{name}.eligible_pairs.tsv', sep='\t', index=False)
        frame.to_csv(output / f'{name}.prediction_segments.tsv', sep='\t', index=False)
    result = {'status': 'partial' if undefined else 'completed', 'task': 'segmentation_accuracy',
              'implementation': 'bioalgo paper-derived extension; absent from pinned native task implementation',
              'implementation_sha256': file_hash(__file__),
              'paper_sha256': file_hash(Path(root) / 'sources/papers/s41467-026-77500-5_reference.pdf'),
              'upstream_commit': BENCH_COMMIT, 'paper_doi': '10.1038/s41467-026-77500-5', 'paper_equations': [1, 2],
              'truth_manifest_sha256': file_hash(truth_manifest), 'truth': truth, 'predictions': provenance,
              'reference': reference,
              'metrics': metrics, 'unscored_methods': undefined,
              'focal_event_recovery': {'definition_version': '1.0', 'policy': POLICY, 'methods': focal_metrics,
                  'type1': 'Truth event length strictly <3,000,000 bp.',
                  'type2': 'Truth event length strictly <25% of midpoint-selected chromosome arm using the declared genome reference.',
                  'arm_policy': 'Midpoint arm selection follows pinned upstream convention; unknown arms remain explicit.',
                  'scope': 'Local stratification of segment recovery; not native bin sensitivity or signed gain/loss recall.'},
              'coordinate_policy': 'FACETS inclusive POS/END converted to [POS-1, END); predictions must already be half-open.',
              'matching_policy': 'At least 50% reciprocal overlap; GT-centered, prediction reuse allowed.',
              'multiple_match_policy': 'Highest pair IoU, then lowest boundary error, then ascending coordinates (explicit implementation choice).',
              'boundary_formula': '(|pred_start-gt_start|+|pred_end-gt_end|)/(2*(gt_end-gt_start)) in half-open coordinates',
              'limitations': ['All non-diploid total-copy FACETS segments are altered; copy-neutral LOH is excluded.',
                  'Matching is direction-agnostic altered-region recovery, not gain/loss classification.',
                  'Truth caller segment boundaries are retained; adjacent altered segments are not silently merged.',
                  'IoU is restricted to DNA-assayed intervals; out-of-coverage predicted base pairs are reported separately.',
                  'Matching uses original unclipped predicted segment lengths and boundaries.',
                  'Mean boundary error is conditional on recovered truth events; read it together with matching rate.',
                  'Bulk DNA cannot establish spot-specific breakpoints or historical WGD.']}
    write_json(output / 'result.json', result)
    return result
