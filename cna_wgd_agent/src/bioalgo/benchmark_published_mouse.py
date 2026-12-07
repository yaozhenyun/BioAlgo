"""Auxiliary mouse clone correlations on published mm10 comparison bins."""
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from .benchmark_clone_profiles import _read_profile
from .benchmark_genomes import reference_bins, align_clones_to_reference
from .benchmark_published_dna import ARCHIVE_SHA, published_table
from .datasets import BENCH_COMMIT
from .real_benchmark import file_hash, upstream
from .util import write_json

DATASET = 'published_mouse_liver_metastasis_bin05'
SUBJECT = 'published_mouse_liver_metastasis_case'
TABLES = {
    'Supplementary_Figure_20a_mouse_bin05_filtered_karyogram.tsv': '6e4a5fc534d8d0b6f2407184c6b881776f97f1871db3b08fb2c6ef01a9c96cb9',
    'Supplementary_Figure_20b_mouse_bin05_InferCNV_GT_AB_karyogram.tsv': '71eadacbeaf8da377cac286ddcf7469964b6d7b64e5b20ce8540e68c753f748f',
    'Supplementary_Figure_20c_mouse_bin05_SCEVAN_GT_AB_karyogram.tsv': '472b02ef4fa806394174e77b3575b12b6891c449aab7551b371bf18b4f2e8c6f',
}
COLS = ['BinID', 'Clone_ID', 'Chromosome', 'Start', 'End', 'CN_Score']


def equal_profiles(actual, expected):
    pd.testing.assert_frame_equal(actual[COLS].sort_values(COLS[:2]).reset_index(drop=True),
        expected[COLS].sort_values(COLS[:2]).reset_index(drop=True), check_dtype=False,
        check_exact=False, atol=1e-12, rtol=1e-12)


def mouse_source_profiles(root, bins):
    profiles, provenance = {}, {}
    for filename, digest in TABLES.items():
        raw, record = published_table(root, filename)
        if record['sha256'] != digest:
            raise ValueError('Published mouse source hash changed')
        for method, group in raw.groupby('method', sort=False):
            frame = group.rename(columns={'clone_id': 'Clone_ID', 'chromosome': 'Chromosome',
                'start': 'Start', 'end': 'End', 'value': 'CN_Score'})
            frame = frame[['Clone_ID', 'Chromosome', 'Start', 'End', 'CN_Score']].merge(
                bins, on=['Chromosome', 'Start', 'End'], how='left', validate='many_to_one')[COLS]
            if frame.isna().any().any() or frame.duplicated(['BinID', 'Clone_ID']).any():
                raise ValueError('Mouse plot coordinates do not match exact mm10 reference bins')
            if method in profiles:
                equal_profiles(frame, profiles[method])
            else:
                profiles[method] = frame
                provenance[method] = {'source_table': filename, 'source_table_sha256': digest}
    if set(profiles['GT'].Clone_ID) != {'GT_2', 'GT_3'} or profiles['GT'].BinID.nunique() != 4842:
        raise ValueError('Published mouse reference identity/coverage changed')
    # The supplied plot tracks are sample-standardized separately per clone.
    for _, group in profiles['GT'].groupby('Clone_ID'):
        if abs(group.CN_Score.mean()) > 1e-10 or abs(group.CN_Score.std(ddof=1) - 1) > 1e-10:
            raise ValueError('Published mouse GT does not have the reviewed z-score scale')
    return profiles, provenance


def evaluate_mouse_correlations(root, predictions, truth_manifest, output, *, minimum_coverage=.5):
    if (not predictions or isinstance(minimum_coverage, bool) or not 0 < minimum_coverage <= 1
            or any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]*', n) or n == 'GT' for n in predictions)):
        raise ValueError('Valid method names and a positive shared-coverage gate required')
    upstream(root)
    bins, genome = reference_bins(root, 'GRCm38')
    tm, truth = _read_profile(truth_manifest, correlation_only=True)
    expected = {'dataset_id': DATASET, 'patient_id': SUBJECT, 'genome_build': 'GRCm38',
        'truth_kind': 'published_spatial_dna_clone_zscore', 'signal_units': 'zscore_of_clone_cna_signal',
        'source_archive_sha256': ARCHIVE_SHA, 'source_tables': TABLES, 'normal_clone_ids': []}
    if any(tm.get(k) != v for k, v in expected.items()):
        raise ValueError('Published mouse truth provenance mismatch')
    source, sources = mouse_source_profiles(root, bins)
    equal_profiles(truth, source['GT'])
    frames = {'GT': truth}
    provenance = {'GT': {'manifest_sha256': file_hash(truth_manifest), 'metadata': tm}}
    for name, manifest in predictions.items():
        pm, frame = _read_profile(manifest, correlation_only=True)
        if any(pm.get(k) != tm.get(k) for k in ('dataset_id', 'patient_id', 'genome_build')):
            raise ValueError('Prediction/truth mouse sample or genome mismatch')
        if pm.get('prediction_origin') == 'published_mouse_clone_plot':
            method = pm.get('source_method_display')
            if method == 'GT' or method not in sources or any(pm.get(k) != v for k, v in sources[method].items()):
                raise ValueError('Published mouse prediction source mismatch')
            equal_profiles(frame, source[method])
        frames[name] = frame
        provenance[name] = {'manifest_sha256': file_hash(manifest), 'metadata': pm}
    sizes = bins.groupby('Chromosome').End.max().to_dict()
    if any(row.End > sizes[row.Chromosome] for frame in frames.values() for row in frame.itertuples()):
        raise ValueError('Clone interval exceeds mm10 chromosome size')
    fingerprints = [m['metadata'].get('observation_manifest_sha256') for n, m in provenance.items() if n != 'GT']
    if any(fingerprints) and (not all(fingerprints) or len(set(fingerprints)) != 1):
        raise ValueError('Methods must use the same observation input')
    aligned = align_clones_to_reference(frames, bins)
    common = aligned['GT'].BinID.nunique()
    reference_count = truth.BinID.nunique()
    if common < 2 or common / reference_count < minimum_coverage:
        raise ValueError('Insufficient shared mouse reference coverage; missing bins are not imputed')
    gt = aligned['GT'].pivot(index='BinID', columns='Clone_ID', values='CN_Score')
    results, undefined = {}, {}
    for method in predictions:
        pred = aligned[method].pivot(index='BinID', columns='Clone_ID', values='CN_Score').reindex(gt.index)
        pairs, best = [], []
        for clone in gt:
            values = []
            for predicted in pred:
                valid = np.ptp(gt[clone]) > 0 and np.ptp(pred[predicted]) > 0
                row = {'truth_clone': clone, 'prediction_clone': predicted,
                    'pcc': float(pearsonr(gt[clone], pred[predicted]).statistic) if valid else None,
                    'spearman': float(spearmanr(gt[clone], pred[predicted]).statistic) if valid else None}
                pairs.append(row)
                values.append(row)
            defined = [v for v in values if v['pcc'] is not None]
            best.append({'truth_clone': clone, 'best_pcc': max(v['pcc'] for v in defined) if defined else None,
                'best_spearman': max(v['spearman'] for v in defined) if defined else None,
                'n_defined_pairs': len(defined)})
        missing = sum(r['pcc'] is None for r in pairs)
        if missing:
            undefined[method] = missing
        # A truth clone with no finite match cannot disappear from the mean.
        results[method] = {'pairs': pairs, 'per_truth_clone': best,
            'mean_best_pcc': float(np.mean([r['best_pcc'] for r in best])) if all(r['best_pcc'] is not None for r in best) else None,
            'n_truth_clones': len(gt.columns), 'n_predicted_clones': len(pred.columns)}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, frame in aligned.items():
        frame.to_csv(output / (name + '.aligned.tsv'), sep='\t', index=False)
    result = {'status': 'partial' if undefined else 'completed', 'task': 'published_mouse_clone_correlation',
        'upstream_commit': BENCH_COMMIT, 'genome_reference': genome, 'truth': tm, 'profiles': provenance,
        'reference_bins': int(reference_count), 'common_bins': int(common),
        'common_reference_coverage': common / reference_count, 'minimum_coverage': minimum_coverage,
        'metrics': results, 'unscored_methods': undefined, 'overall_accuracy_score': None,
        'metric_implementation': 'Pinned mean-overlap mapping and common-bin intersection on explicit mm10; scipy clone-pair correlations and best match',
        'limitations': ['Published standardized DNA reference, not raw log2 copy ratios.',
            'No F1 at the raw DNA threshold, integer copy states, segmentation-boundary or WGD accuracy.',
            'Adjacent mouse sections are unregistered: no transferred spot-label accuracy.',
            'Best matches may reuse a predicted clone; not one-to-one assignment.',
            'Imported plot predictions are not locally executed callers.']}
    write_json(output / 'result.json', result)
    return result
