"""Independent-DNA genomic view of the pinned in-slice subclone task."""
import importlib
import json
from pathlib import Path
import re

import numpy as np

from .datasets import BENCH_COMMIT
from .real_benchmark import checked_artifact, file_hash, upstream
from .util import write_json


def _read_profile(manifest, *, truth=False, correlation_only=False):
    import pandas as pd
    meta, path = checked_artifact(manifest, 'clone_profiles')
    for key in ('dataset_id', 'patient_id', 'clone_definition', 'binning_provenance'):
        if not meta.get(key):
            raise ValueError('Missing sample/clone/bin provenance: ' + key)
    if meta.get('genome_build') not in {'GRCh38', 'GRCm38'} or meta.get('interval_convention') != '0-based-half-open':
        raise ValueError('Explicit GRCh38 or GRCm38 half-open coordinates required')
    if truth:
        if meta.get('truth_kind') != 'independent_dna_clone_profiles' or not meta.get('pairing_source') or not meta.get('dna_assay'):
            raise ValueError('Independent DNA clone profiles and pairing/assay provenance required')
        if meta.get('signal_units') != 'log2_copy_ratio' or not meta.get('copy_ratio_baseline'):
            raise ValueError('DNA truth requires documented log2 copy ratio baseline')
    elif meta.get('signal_units') not in ({'log2_relative_expression', 'log2_copy_ratio', 'paper_harmonized_cna_signal'} |
                                        ({'zscore_of_clone_cna_signal'} if correlation_only else set())):
        raise ValueError('Prediction requires log2 or explicitly published harmonized CNA units')
    elif meta.get('signal_units') == 'paper_harmonized_cna_signal' and meta.get('prediction_origin') != 'published_figure_clonal_profile':
        raise ValueError('Published harmonized units require verified published profile provenance')
    frame = pd.read_csv(path, sep='\t', dtype={'BinID': str, 'Clone_ID': str, 'Chromosome': str})
    columns = {'BinID', 'Clone_ID', 'Chromosome', 'Start', 'End', 'CN_Score'}
    if set(frame.columns) != columns or frame.empty or frame.isna().any().any():
        raise ValueError('Complete nonempty clone/bin table required')
    if frame.duplicated(['BinID', 'Clone_ID']).any():
        raise ValueError('Duplicate clone/bin pair')
    values = frame[['Start', 'End', 'CN_Score']].to_numpy(float)
    if not np.isfinite(values).all() or not np.equal(values[:, :2], np.floor(values[:, :2])).all():
        raise ValueError('Nonfinite values or noninteger intervals')
    frame[['Start', 'End']] = frame[['Start', 'End']].astype('int64')
    frame['CN_Score'] = frame['CN_Score'].astype(float)
    if (frame.Start < 0).any() or (frame.End <= frame.Start).any():
        raise ValueError('Invalid genomic interval')
    frame['Chromosome'] = frame.Chromosome.str.replace(r'^chr', '', regex=True)
    autosomes = 22 if meta['genome_build'] == 'GRCh38' else 19
    if not frame.Chromosome.isin([str(x) for x in range(1, autosomes + 1)] + ['X', 'Y']).all():
        raise ValueError('Unsupported chromosome')
    if (frame.groupby('BinID')[['Chromosome', 'Start', 'End']].nunique() > 1).any().any():
        raise ValueError('Inconsistent bin coordinates')
    matrix = frame.pivot(index='BinID', columns='Clone_ID', values='CN_Score')
    if matrix.isna().any().any():
        raise ValueError('Missing clone/bin values; refusing neutral imputation')
    bins = frame[['BinID', 'Chromosome', 'Start', 'End']].drop_duplicates().sort_values(['Chromosome', 'Start'])
    if bins.duplicated(['Chromosome', 'Start', 'End']).any():
        raise ValueError('Duplicate genomic bins')
    for _, group in bins.groupby('Chromosome'):
        if (group.Start.to_numpy()[1:] < np.maximum.accumulate(group.End.to_numpy())[:-1]).any():
            raise ValueError('Overlapping genomic bins')
    if truth:
        # Native metrics infer normal clones from their names. Require this
        # exclusion to be explicit so arbitrary clone names never hide truth.
        normal = meta.get('normal_clone_ids')
        native_normal = {c for c in matrix.columns if 'normal' in c.lower()}
        if not isinstance(normal, list) or len(set(normal)) != len(normal) or set(normal) != native_normal:
            raise ValueError('normal_clone_ids must explicitly match native normal-name exclusions')
        if len(normal) == len(matrix.columns):
            raise ValueError('At least one non-normal DNA clone required')
    return meta, frame


def evaluate_clone_profiles(root, predictions, truth_manifest, output, *, bin_size=100000, gt_log2_threshold=.09):
    import pandas as pd
    if not predictions or any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]*', n) or n == 'GT' for n in predictions):
        raise ValueError('Nonempty predictions with valid nonreserved method names required')
    if isinstance(bin_size, bool) or not isinstance(bin_size, int) or bin_size <= 0:
        raise ValueError('Positive integer bin size required')
    if not np.isfinite(gt_log2_threshold) or gt_log2_threshold <= 0:
        raise ValueError('Positive finite DNA event threshold required')
    tm, truth = _read_profile(truth_manifest, truth=True)
    frames = {'GT': truth}
    provenance = {'GT': {'manifest_sha256': file_hash(truth_manifest), 'metadata': tm}}
    for name, manifest in predictions.items():
        pm, frame = _read_profile(manifest)
        if any(pm[key] != tm[key] for key in ('dataset_id', 'patient_id', 'genome_build')):
            raise ValueError('Prediction/truth sample or genome mismatch')
        frames[name] = frame
        provenance[name] = {'manifest_sha256': file_hash(manifest), 'metadata': pm}
    upstream(root)
    prefix = 'st_cnabench.evaluate.'
    from .benchmark_genomes import reference_bins, align_clones_to_reference
    ref, genome_reference = reference_bins(root, tm['genome_build'], bin_size)
    published = [(name, row['metadata']) for name, row in provenance.items()
                 if row['metadata'].get('published_reference_type') or
                 row['metadata'].get('prediction_origin') == 'published_figure_clonal_profile']
    if published:
        from .benchmark_published_clones import DATASET, PATIENT, HASHES, published_clone_profiles
        if bin_size != 100000:
            raise ValueError('Published CRC profiles require pinned 100kb bins')
        original, _ = published_clone_profiles(root, ref)
        for name, meta in published:
            method = 'GT' if name == 'GT' else meta.get('source_method_display')
            if (meta.get('dataset_id') != DATASET or meta.get('patient_id') != PATIENT
                    or meta.get('source_tables') != HASHES or method not in original):
                raise ValueError('Published CRC source identity mismatch')
            cols = ['BinID', 'Clone_ID', 'Chromosome', 'Start', 'End', 'CN_Score']
            pd.testing.assert_frame_equal(frames[name][cols].sort_values(cols[:2]).reset_index(drop=True),
                original[method][cols].sort_values(cols[:2]).reset_index(drop=True), check_dtype=False,
                check_exact=False, atol=1e-12, rtol=1e-12)
    sizes = ref.groupby('Chromosome', observed=True).End.max().to_dict()
    mapper = importlib.import_module(prefix + 'utils.binning').map_to_bin
    coverage = {}
    for name, frame in frames.items():
        if any(int(row.End) > sizes[str(row.Chromosome)] for row in frame.itertuples()):
            raise ValueError('Interval exceeds reference chromosome size')
        coverage[name] = {}
        for clone, rows in frame.groupby('Clone_ID'):
            values = mapper(rows[['Chromosome', 'Start', 'End', 'CN_Score']].rename(columns={'CN_Score': 'Value'}), ref)
            coverage[name][clone] = {'input_intervals': len(rows), 'covered_bins': int(values.notna().sum())}
    native = importlib.import_module(prefix + 'tasks.subclone_detection_in_slice.mapping')
    aligned = (native.run_clonal_mapping(frames, bin_size=bin_size) if tm['genome_build'] == 'GRCh38'
               else align_clones_to_reference(frames, ref))
    if set(aligned) != set(frames) or any(f.empty or f.CN_Score.isna().any() for f in aligned.values()):
        raise ValueError('Native mapping lost profiles or retained missing scores')
    n_bins = aligned['GT'].BinID.nunique()
    if n_bins < 2:
        raise ValueError('At least two shared genomic bins required for correlation')
    for clones in coverage.values():
        for row in clones.values():
            row.update(shared_bins=int(n_bins), retained_bin_fraction=n_bins / row['covered_bins'])
    # Only the genomic view is requested: empty label columns identify methods
    # without fabricating spot labels or triggering cellular/spatial scoring.
    labels = pd.DataFrame(columns=[name + '_Preds' for name in predictions])
    metrics = importlib.import_module(prefix + 'tasks.subclone_detection_in_slice.metrics')
    native_scores = metrics.run_metrics(labels, aligned, gt_log2_threshold=gt_log2_threshold)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    results, unscored = {}, {}
    for name in predictions:
        key = name + '_Preds'
        pcc, f1 = native_scores[7][key], native_scores[9][key]
        pcc.to_csv(output / f'{name}.pcc.tsv', sep='\t', index_label='GT_Clone_ID')
        f1.to_csv(output / f'{name}.max_f1.tsv', sep='\t', index_label='GT_Clone_ID')
        rows = []
        for clone in pcc.index:
            valid = pcc.loc[clone].dropna()
            rows.append({'truth_clone': str(clone), 'best_pcc': valid.max() if len(valid) else None,
                         'best_pcc_prediction': str(valid.idxmax()) if len(valid) else None,
                         'best_max_f1': f1.loc[clone].max(),
                         'best_max_f1_prediction': str(f1.loc[clone].idxmax()),
                         'undefined_pcc_pairs': int(pcc.loc[clone].isna().sum())})
        undefined = int(pcc.isna().sum().sum())
        if undefined:
            unscored[name] = f'{undefined} clone pairs have undefined PCC (for example constant profiles)'
        results[name] = {'native_mean_best_pcc': native_scores[8][key],
                         'native_mean_best_max_f1': native_scores[10][key], 'per_truth_clone': rows,
                         'n_truth_clones': len(pcc), 'n_predicted_clones': len(pcc.columns),
                         'n_truth_clones_with_defined_pcc': int(pcc.notna().any(axis=1).sum())}
    for name, frame in aligned.items():
        frame.to_csv(output / f'{name}.aligned.tsv', sep='\t', index=False)
    record = {'status': 'partial' if unscored else 'completed', 'task': 'subclone_genomic_profile',
              'parent_task': 'subclone_detection_in_slice', 'upstream_commit': BENCH_COMMIT,
              'bin_size': bin_size, 'gt_log2_threshold': gt_log2_threshold,
              'genome_reference': genome_reference,
              'n_shared_bins': int(n_bins), 'coverage': coverage, 'profiles': provenance,
              'metrics': results, 'unscored_methods': unscored,
              'limitations': ['Best matching allows reuse of a predicted clone; it is not one-to-one assignment accuracy.',
                  'Maximum F1 uses truth-optimized threshold sweeps, not a deployment threshold.',
                  'Native mean PCC skips undefined pairs; counts and null scores remain explicit.',
                  'Native binning averages overlapping interval values without overlap-length weighting.',
                  'Common bins depend on every included clone and method; coverage must accompany scores.',
                  'This genomic view does not score spot assignments, clone abundance or historical WGD.']}
    record = json.loads(pd.Series([record]).to_json(orient='values'))[0]
    write_json(output / 'result.json', record)
    return record
