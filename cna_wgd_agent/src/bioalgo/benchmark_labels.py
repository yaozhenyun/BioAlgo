"""Truth-gated label evaluation using pinned upstream task implementations."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import re

import numpy as np

from .real_benchmark import checked_artifact, file_hash, upstream
from .datasets import BENCH_COMMIT
from .util import write_json

TASKS = {'tumor_normal', 'subclone_detection_in_slice', 'subclone_detection_organ'}


def evaluate_labels(root, predictions, truth_manifest, output, *, task, spatial_threshold=None, seed=0):
    import pandas as pd
    if task not in TASKS or not predictions:
        raise ValueError('Supported task and predictions required')
    for name in predictions:
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]*', name) or name == 'GT':
            raise ValueError('Invalid or reserved model name')
    tm, truth_path = checked_artifact(truth_manifest, 'labels')
    soft_pathology = tm.get('truth_kind') == 'pathology_grade_soft_reference'
    if tm.get('task') != task or tm.get('truth_kind') not in {'independent_pathology', 'registered_spatial_dna', 'independent_clone_annotation', 'pathology_grade_soft_reference'}:
        raise ValueError('Task requires explicitly independent labels, not calibration or RNA-derived proxy labels')
    if soft_pathology:
        if task != 'subclone_detection_organ':
            raise ValueError('Pathology grades are soft references only for organ-level concordance')
        if any(not isinstance(tm.get(k), str) or not tm[k].strip() for k in ('grading_system', 'annotation_provenance')):
            raise ValueError('Soft pathology requires grading system and annotation provenance')
        if tm.get('reference_role') != 'pathology_grade_concordance':
            raise ValueError('Explicit pathology_grade_concordance reference role required')
    if not tm.get('pairing_source') or not tm.get('dataset_id') or not tm.get('patient_id'):
        raise ValueError('Truth lacks pairing provenance')
    if task != 'tumor_normal' and tm.get('truth_kind') == 'independent_pathology':
        raise ValueError('Pathology alone is not a validated clone identity')
    if tm.get('truth_kind') == 'registered_spatial_dna' and not tm.get('registration_provenance'):
        raise ValueError('Spatial DNA labels require documented registration')
    coords_path = (Path(truth_manifest).resolve().parent / tm['coordinates']).resolve()
    if not coords_path.is_relative_to(Path(truth_manifest).resolve().parent) or file_hash(coords_path) != tm['coordinates_sha256']:
        raise ValueError('Coordinate provenance mismatch')
    if not tm.get('coordinate_units'):
        raise ValueError('Coordinate units required')
    if task in {'tumor_normal', 'subclone_detection_in_slice'} and tm['coordinate_units'] not in {'array_indices', 'micrometers', 'pixels'}:
        raise ValueError('Spatial scoring requires verified coordinate units before choosing a distance threshold')
    if spatial_threshold is None:
        if task in {'tumor_normal', 'subclone_detection_in_slice'} and tm['coordinate_units'] != 'array_indices':
            raise ValueError('Explicit spatial threshold required for physical/pixel coordinates; array-index defaults cannot be reused')
        spatial_threshold = 2.1
    if not np.isfinite(spatial_threshold) or spatial_threshold <= 0:
        raise ValueError('Spatial threshold must be positive and use declared coordinate units')
    truth = pd.read_csv(truth_path, sep='\t', dtype={'Barcodes': str, 'Label': str})
    coords = pd.read_csv(coords_path, sep='\t', dtype={'Barcodes': str})
    if set(truth.columns) != {'Barcodes', 'Label'} or not {'Barcodes', 'x', 'y'} <= set(coords.columns):
        raise ValueError('Labels require Barcodes/Label; coordinates require Barcodes/x/y')
    for frame in (truth, coords):
        if frame['Barcodes'].isna().any() or frame['Barcodes'].duplicated().any():
            raise ValueError('Missing or duplicate barcodes')
    if truth['Label'].isna().any() or truth.empty:
        raise ValueError('Missing truth labels')
    if not set(truth.Barcodes) <= set(coords.Barcodes):
        raise ValueError('Truth spots missing coordinates')
    coordinate_ids = set(coords.Barcodes)
    coords = coords.set_index('Barcodes').loc[truth.Barcodes]
    if not np.isfinite(coords[['x', 'y']].to_numpy()).all():
        raise ValueError('Nonfinite coordinates')
    model_frames, metadata, calibration, unlabeled_predictions = {}, {}, set(), {}
    for name, manifest in predictions.items():
        pm, path = checked_artifact(manifest, 'labels')
        if any(pm.get(key) != tm.get(key) for key in ('dataset_id', 'patient_id', 'task')):
            raise ValueError('Prediction/truth sample or task mismatch')
        if 'calibration_ids' not in pm:
            raise ValueError('Prediction must declare calibration IDs, including an empty list')
        calibration.update(pm['calibration_ids'])
        frame = pd.read_csv(path, sep='\t', dtype={'Barcodes': str, 'Label': str})
        if set(frame.columns) != {'Barcodes', 'Label'} or frame.Barcodes.isna().any() or frame.Barcodes.duplicated().any():
            raise ValueError('Invalid prediction label table')
        if not set(frame.Barcodes) <= coordinate_ids:
            raise ValueError('Prediction IDs absent from declared coordinate universe')
        # Real registered DNA often labels only part of an observed tissue.
        # Predictions on coordinate-registered but unlabeled spots are neither
        # wrong nor missing calls; keep them outside the truth denominator.
        unlabeled_predictions[name] = int((~frame.Barcodes.isin(truth.Barcodes)).sum())
        model_frames[name] = frame.set_index('Barcodes').Label.replace({'-1': np.nan, 'unknown': np.nan, 'Unassigned': np.nan})
        metadata[name] = pm
    eligible = truth.loc[~truth.Barcodes.isin(calibration)].set_index('Barcodes')
    if eligible.empty:
        raise ValueError('No independent spots after excluding calibration labels')
    aligned = eligible.rename(columns={'Label': 'GT_Preds'})
    aligned['GT_Preds'] = aligned['GT_Preds'].astype(object)
    aligned[['x', 'y']] = coords.loc[aligned.index, ['x', 'y']]
    for name, frame in model_frames.items():
        # Upstream shuffles .values in place. Pandas 3 StringArray does not
        # implement numpy shuffle semantics; object Series yields a real ndarray.
        aligned[name + '_Preds'] = frame.reindex(aligned.index).astype(object)
    called = {name: int(aligned[name + '_Preds'].notna().sum()) for name in predictions}
    shared = aligned[[name + '_Preds' for name in predictions]].notna().all(axis=1)
    if task == 'tumor_normal':
        if not set(aligned.GT_Preds) <= {'0', '1'} or any(not set(aligned[n + '_Preds'].dropna()) <= {'0', '1'} for n in predictions):
            raise ValueError('Tumor-normal labels must be 0/1; uncalled predictions use -1 or empty')
    source = upstream(root)
    run = importlib.import_module('st_cnabench.evaluate.tasks.' + task + '.metrics').run_metrics
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    aligned.reset_index().to_csv(output / 'aligned_labels.tsv', sep='\t', index=False)
    scores, excluded = {}, {}
    random_state = np.random.get_state()
    np.random.seed(seed)
    try:
        if task == 'tumor_normal':
            # Reindex predictions to all eligible GT IDs: absence means uncalled,
            # never a smaller denominator or an implicit negative prediction.
            frames = {'GT': aligned[['GT_Preds']].reset_index()}
            for name in predictions:
                if called[name] < 2:
                    excluded[name] = 'Fewer than two callable spots; upstream spatial graph unavailable'
                else:
                    frames[name] = aligned[[name + '_Preds']].fillna('-1').reset_index()
            coord_csv = output / 'coordinates.csv'
            aligned[['x', 'y']].rename(columns={'x': 'array_row', 'y': 'array_col'}).to_csv(coord_csv)
            if len(frames) > 1:
                result = run(frames, str(coord_csv), spatial_method='distance', threshold=spatial_threshold)
                scores = json.loads(result.to_json(orient='records'))
        elif shared.any():
            if task == 'subclone_detection_in_slice':
                results = run(aligned.reset_index(), spatial_method='distance', threshold=spatial_threshold)
                scores = {'ARI': results[1], 'V_measure': results[3], 'NMI': results[5],
                          'spatial_coherence': results[6], 'call_rate': results[11]}
            else:
                # The pinned organ implementation casts missing values to a label;
                # explicitly restrict to shared calls instead and report coverage.
                results = run(aligned.loc[shared].reset_index())
                scores = {'ARI': results[1], 'V_measure': results[3], 'NMI': results[5]}
        else:
            excluded = {name: 'No shared callable spots' for name in predictions}
    finally:
        np.random.set_state(random_state)
    record = {'status': 'completed' if scores else 'blocked', 'task': task,
              'reference_role': 'pathology_grade_concordance' if soft_pathology else 'independent_label_agreement',
              'scope': ('Agreement with pathology grades, not validated clone identities or evolutionary history'
                        if soft_pathology else 'Label agreement with the declared independently sourced reference'),
              'upstream_commit': BENCH_COMMIT, 'upstream_directory': str(source),
              'truth_manifest_sha256': file_hash(truth_manifest), 'truth': tm, 'predictions': metadata,
              'n_truth': len(truth), 'n_eligible': len(eligible),
              'n_calibration_excluded': len(truth) - len(eligible), 'n_shared_called': int(shared.sum()),
              'n_predictions_without_truth': unlabeled_predictions,
              'n_called': called, 'call_rate': {k: v / len(eligible) for k, v in called.items()},
              'metrics': scores, 'unscored_methods': excluded, 'spatial_threshold': spatial_threshold,
              'spatial_seed': seed, 'coordinate_units': tm['coordinate_units'],
              'limitations': (['Pathology grades are a soft reference; a high ARI/NMI does not validate clonal evolution or a true lineage tree.'] if soft_pathology else []) + [
                             'Clone genomic profile matching is a separate benchmark clone-profiles evaluation and is not included in label scores.',
                             'Metadata declarations require source review; labels cannot establish a true evolutionary tree.']}
    # Normalize NaN values produced by upstream into JSON null without changing scores.
    record = json.loads(pd.Series([record]).to_json(orient='values'))[0]
    write_json(output / 'result.json', record)
    return record
