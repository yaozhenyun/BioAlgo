"""Published bulk-DNA figure references: correlation and normal-tissue RMSE.

Standardized figure tracks preserve correlation, not copy ratios or event labels.
RMSE requires unstandardized log2 predictions and separately documented normal DNA.
"""
import importlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from .datasets import BENCH_COMMIT
from .real_benchmark import checked_artifact, file_hash, upstream
from .util import write_json

ARCHIVE_SHA = 'd59ba91bc90cd3ee7559eaf7efb3f74bedc812475a14e10ae7f8f80ddd42e849'
CASES = {
    'HCC-2T': ('Supplementary_Figure_5a_HCC-2T_karyogram.tsv', 'HCC-2', False),
    'HCC-4L': ('Supplementary_Figure_5b_HCC-4L_karyogram.tsv', 'HCC-4', False),
    'cHC-1L': ('Supplementary_Figure_5c_cHC-1L_karyogram.tsv', 'cHC-1', False),
    'cHC-1N': ('Supplementary_Figure_10a_cHC-1N_normal_karyogram.tsv', 'cHC-1', True),
    'HCC-3N': ('Supplementary_Figure_10b_HCC-3N_normal_karyogram.tsv', 'HCC-3', True),
    'HCC-4N': ('Supplementary_Figure_10c_HCC-4N_normal_karyogram.tsv', 'HCC-4', True),
}


def published_table(root, name):
    if Path(name).name != name:
        raise ValueError('Source table must have a simple filename')
    base = Path(root) / 'data/st_cnabench/paper_assets/source_tables'
    catalog = json.loads((base / 'catalog.json').read_text())
    row = next((r for r in catalog['files'] if r['file'] == name), None)
    if (catalog.get('status') != 'verified' or catalog.get('archive_sha256') != ARCHIVE_SHA
            or not row or file_hash(base / name) != row['sha256']):
        raise ValueError('Verified publisher source table required')
    return pd.read_csv(base / name, sep='\t', dtype={'chromosome': str}), row


def validate_bins(frame, bins, value_column):
    required = ['BinID', 'Chromosome', 'Start', 'End', value_column]
    frame = frame[required].copy()
    frame['Chromosome'] = frame['Chromosome'].astype(str)
    if frame.empty or frame['BinID'].duplicated().any():
        raise ValueError('Nonempty unique genomic bins required')
    if not np.isfinite(frame[['Start', 'End', value_column]].to_numpy()).all():
        raise ValueError('Nonfinite genomic coordinates or signals')
    joined = frame.merge(bins, on='BinID', how='left', suffixes=('', '_ref'), validate='one_to_one')
    if any(not (joined[key] == joined[key + '_ref']).all() for key in ('Chromosome', 'Start', 'End')):
        raise ValueError('Source coordinates do not match pinned hg38 bins')
    return frame


def source_profiles(table, bins):
    if 'track' in table:
        table = table.loc[table['track'] == 'CNA']
    result = {}
    for method, group in table.groupby('method', sort=False):
        renamed = group.rename(columns={'bin_id': 'BinID', 'chromosome': 'Chromosome',
                                         'start': 'Start', 'end': 'End', 'value': 'Signal'})
        result[method] = validate_bins(renamed, bins, 'Signal')
    if 'GT' not in result:
        raise ValueError('Published DNA GT track required')
    return result


def checked_published_reference(root, manifest, bins, *, normal):
    meta, path = checked_artifact(manifest, 'reference')
    dataset = meta.get('dataset_id')
    expected_kind = 'published_normal_tissue_reference' if normal else 'published_bulk_dna_zscore'
    if dataset not in CASES or CASES[dataset][2] != normal or meta.get('kind') != expected_kind:
        raise ValueError('Published reference case/kind does not match requested task')
    filename, patient, _ = CASES[dataset]
    if (meta.get('patient_id') != patient or meta.get('genome_build') != 'GRCh38'
            or meta.get('interval_convention') != '0-based-half-open' or meta.get('bin_size') != 100000
            or meta.get('source_table') != filename or meta.get('source_archive_sha256') != ARCHIVE_SHA):
        raise ValueError('Published reference provenance mismatch')
    original, source_record = published_table(root, filename)
    if meta.get('source_table_sha256') != source_record['sha256']:
        raise ValueError('Published reference source hash mismatch')
    gt = source_profiles(original, bins)['GT']
    frame = validate_bins(pd.read_csv(path, sep='\t', dtype={'Chromosome': str}), bins, 'Signal')
    pd.testing.assert_frame_equal(frame.sort_values('BinID').reset_index(drop=True),
                                  gt.sort_values('BinID').reset_index(drop=True), check_dtype=False,
                                  check_exact=False, rtol=1e-12, atol=1e-12)
    if normal and (meta.get('expected_log2_baseline') != 0 or not (frame['Signal'] == 0).all()):
        raise ValueError('Normal tissue requires explicitly documented zero baseline')
    return meta, frame


def score_aligned(common, names, *, normal):
    rows = []
    for name in names:
        prediction = common[name + '_CN_Score'].to_numpy()
        if normal:
            # Preserve offsets and amplitude. Never z-score or center here.
            value = float(np.sqrt(np.mean(np.square(prediction))))
            rows.append({'Method': name, 'Metric': 'Normal_RMSE', 'Value': value})
        else:
            truth = common['GT_Score'].to_numpy()
            for metric, function in [('PCC', pearsonr), ('Spearman_CC', spearmanr)]:
                value = None if np.ptp(prediction) == 0 or np.ptp(truth) == 0 else float(function(prediction, truth).statistic)
                rows.append({'Method': name, 'Metric': metric, 'Value': value})
    return rows


def evaluate_published_dna(root, profiles, truth_manifest, output, *, normal=False, minimum_coverage=0.5):
    if (not profiles or isinstance(minimum_coverage, bool) or not 0 < minimum_coverage <= 1
            or any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', n) or n == 'GT' for n in profiles)):
        raise ValueError('Profiles, valid method names and a positive coverage gate required')
    upstream(root)
    bins = importlib.import_module('st_cnabench.evaluate.utils.genomics').generate_ref_bins(bin_size=100000)
    bins['Chromosome'] = bins['Chromosome'].astype(str)
    truth, gt = checked_published_reference(root, truth_manifest, bins, normal=normal)
    frames, provenance = {}, {}
    for name, manifest in profiles.items():
        meta, path = checked_artifact(manifest, 'profile')
        if any(meta.get(k) != truth.get(k) for k in ('dataset_id', 'patient_id', 'genome_build')):
            raise ValueError('Prediction and published DNA sample/build mismatch')
        if meta.get('interval_convention') != '0-based-half-open':
            raise ValueError('Explicit half-open profile coordinates required')
        units = meta.get('signal_units')
        if normal and (units != 'log2_relative_expression' or meta.get('prediction_origin') == 'published_figure_zscore'):
            raise ValueError('Normal RMSE requires unstandardized log2 predictions; figure z-scores cannot recover amplitude')
        if not normal and units not in {'log2_relative_expression', 'zscore_of_log2_relative_expression'}:
            raise ValueError('Unsupported profile signal units')
        frame = pd.read_csv(path, sep='\t', dtype={'Chromosome': str})
        if (frame.empty or not np.isfinite(frame[['Start', 'End', 'CN_Score']].to_numpy()).all()
                or (frame['Start'] < 0).any() or (frame['End'] <= frame['Start']).any()
                or not np.equal(frame[['Start', 'End']], np.floor(frame[['Start', 'End']])).all().all()):
            raise ValueError('Finite nonempty profiles and valid integer intervals required')
        frame['Chromosome'] = frame['Chromosome'].str.replace(r'^chr', '', regex=True)
        frames[name], provenance[name] = frame, meta
    # Comparing different observation selections is not allowed when fingerprints
    # exist. Published tracks have no raw observation fingerprint; disclose that.
    fingerprints = [p.get('observation_manifest_sha256') for p in provenance.values()]
    if any(fingerprints) and (not all(fingerprints) or len(set(fingerprints)) != 1):
        raise ValueError('Methods must use the same observation input')
    mapping = importlib.import_module('st_cnabench.evaluate.tasks.cna_profile.mapping').run_mapping
    map_bins = importlib.import_module('st_cnabench.evaluate.utils.binning').map_to_bin
    aligned = mapping({'CN_Profile': {'GT': gt.rename(columns={'Signal': 'GT_Score'}), **frames}}, bin_size=100000)
    common = aligned['CN_Profile']
    if len(common) < (1 if normal else 2) or len(common) / len(gt) < minimum_coverage:
        raise ValueError('Insufficient shared reference coverage; missing bins are not filled with zero')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    common.to_csv(output / 'aligned.tsv', sep='\t', index=False)
    rows = score_aligned(common, profiles, normal=normal)
    pd.DataFrame(rows).to_csv(output / 'metrics.tsv', sep='\t', index=False)
    result = {'status': 'completed', 'task': 'normal_diploid_rmse' if normal else 'published_dna_correlation',
        'upstream_commit': BENCH_COMMIT, 'truth': truth, 'truth_manifest_sha256': file_hash(truth_manifest),
        'profiles': provenance, 'reference_bins': len(gt), 'common_bins': len(common),
        'common_reference_coverage': len(common) / len(gt), 'minimum_coverage': minimum_coverage,
        'method_bins': {name: int(map_bins(frame[['Chromosome', 'Start', 'End', 'CN_Score']].rename(columns={'CN_Score': 'Value'}), bins).notna().sum()) for name, frame in frames.items()},
        'metrics': rows, 'unscored_methods': sorted({r['Method'] for r in rows if r['Value'] is None}),
        'locally_executed_methods': False if all(p.get('prediction_origin') == 'published_figure_zscore' for p in provenance.values()) else None,
        'metric_implementation': 'Pinned common-bin mapping; scipy correlations as in upstream' if not normal else 'Paper-derived extension: sqrt(mean(log2_signal**2)), no centering or z-scoring',
        'scope': 'Recomputation on published DNA-referenced genomic bins, not whole-genome or spot-level copy accuracy',
        'limitations': ['Figure reference bins are the published comparison subset; unrepresented loci are not imputed.',
            'Raw FACETS copy states and segmentation boundaries are not reconstructed from standardized values.',
            'No gain/loss F1, allele copy state or WGD accuracy is inferred from z-scores.',
            'Published method tracks are imported results, not local executions of those methods.'],
        'overall_accuracy_score': None}
    write_json(output / 'result.json', result)
    return result
