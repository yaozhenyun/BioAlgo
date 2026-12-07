"""Copy-neutral LOH track using matched DNA truth and pinned native metrics."""
import importlib
import json
from pathlib import Path
import re

import numpy as np

from .datasets import BENCH_COMMIT
from .real_benchmark import checked_artifact, checked_facets_truth, file_hash, upstream
from .util import write_json


def evaluate_cn_loh(root, predictions, truth_manifest, output, *, bin_size=100000):
    import pandas as pd
    if not predictions or type(bin_size) is not int or bin_size <= 0:
        raise ValueError('Predictions and positive integer bin size required')
    truth, path = checked_facets_truth(truth_manifest)
    frames, provenance = {}, {}
    for name, manifest in predictions.items():
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]*', name) or name == 'GT':
            raise ValueError('Invalid or reserved method name')
        meta, table = checked_artifact(manifest, 'loh_profile')
        if any(meta.get(k) != truth[k] for k in ('dataset_id', 'patient_id', 'genome_build')):
            raise ValueError('Prediction and truth sample/build mismatch')
        if meta.get('interval_convention') != '0-based-half-open' or meta.get('event_definition') != 'TCN=2 and LCN=0':
            raise ValueError('Requires explicit copy-neutral LOH definition and half-open intervals')
        if meta.get('signal_units') != 'cn_loh_probability_or_fraction' or not meta.get('allele_evidence'):
            raise ValueError('CN-LOH prediction needs allele evidence and probability/fraction units')
        frame = pd.read_csv(table, sep='\t', dtype={'Chromosome': str})
        if set(frame.columns) != {'Chromosome', 'Start', 'End', 'LOH_Status'} or frame.empty or frame.isna().any().any():
            raise ValueError('Nonempty Chromosome/Start/End/LOH_Status table required')
        values = frame[['Start', 'End', 'LOH_Status']].to_numpy(float)
        if not np.isfinite(values).all() or not np.equal(values[:, :2], np.floor(values[:, :2])).all():
            raise ValueError('Invalid profile values or noninteger intervals')
        if (frame.Start < 0).any() or (frame.End <= frame.Start).any() or not frame.LOH_Status.between(0, 1).all():
            raise ValueError('Invalid intervals or LOH probabilities')
        frame['Chromosome'] = frame.Chromosome.str.replace(r'^chr', '', regex=True)
        if not frame.Chromosome.isin([str(c) for c in range(1, 23)] + ['X', 'Y']).all():
            raise ValueError('Unsupported chromosome')
        frame = frame.sort_values(['Chromosome', 'Start', 'End'])
        for _, group in frame.groupby('Chromosome'):
            if (group.Start.to_numpy()[1:] < np.maximum.accumulate(group.End.to_numpy())[:-1]).any():
                raise ValueError('Overlapping sample-level LOH segments')
        frames[name], provenance[name] = frame, {'manifest_sha256': file_hash(manifest), 'metadata': meta}
    upstream(root)
    load = importlib.import_module('st_cnabench.evaluate.utils.io').load_facets
    mapping = importlib.import_module('st_cnabench.evaluate.tasks.cna_profile.mapping').run_mapping
    metrics = importlib.import_module('st_cnabench.evaluate.tasks.cna_profile.metrics').run_metrics
    map_to_bin = importlib.import_module('st_cnabench.evaluate.utils.binning').map_to_bin
    bins = importlib.import_module('st_cnabench.evaluate.utils.genomics').generate_ref_bins(bin_size=bin_size)
    # Native load_facets emits LOH_Status; mapping requires GT_LOH_Status for GT.
    gt = load(str(path)).rename(columns={'LOH_Status': 'GT_LOH_Status'})
    coverage = lambda frame, col: int(map_to_bin(frame[['Chromosome', 'Start', 'End', col]].rename(columns={col: 'Value'}), bins).notna().sum())
    truth_bins = coverage(gt, 'GT_LOH_Status')
    method_bins = {name: coverage(frame, 'LOH_Status') for name, frame in frames.items()}
    aligned = mapping({'LOH_Profile': {'GT': gt, **frames}}, bin_size=bin_size)
    common = aligned['LOH_Profile']
    if common.empty:
        raise ValueError('No common LOH bins; no score emitted')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    common.to_csv(output / 'aligned_loh.tsv', sep='\t', index=False)
    scores = metrics(aligned, save_dir=str(output))
    result = {'task': 'cna_profile', 'track': 'copy_neutral_LOH', 'status': 'completed',
        'upstream_commit': BENCH_COMMIT, 'truth_manifest_sha256': file_hash(truth_manifest), 'truth': truth,
        'predictions': provenance, 'bin_size': bin_size, 'truth_bins': truth_bins, 'method_bins': method_bins,
        'common_bins': len(common), 'common_truth_coverage': len(common) / truth_bins if truth_bins else 0,
        'metrics': json.loads(scores.to_json(orient='records')),
        'scope': 'Matched sample-level copy-neutral LOH; TCN=2 and LCN=0',
        'threshold_policy': 'Native maximum F1 is an evaluation oracle; no threshold tuned here is deployable.',
        'limitations': ['Bulk DNA is not per-spot allele truth.', 'Not all LOH: deletions with LOH are outside the positive class.',
                       'Exact pinned FACETS POS handling retained; no fine-boundary accuracy claim.']}
    write_json(output / 'result.json', result)
    return result
