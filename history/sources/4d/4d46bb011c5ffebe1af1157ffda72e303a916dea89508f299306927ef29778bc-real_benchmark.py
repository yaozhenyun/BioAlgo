"""Real-data bridge to pinned ST-CNABench; no LLM-generated metric values.

Sample-level RNA profiles are compared with matched sample-level DNA. This
module never promotes bulk DNA to spot labels, absolute copy or WGD truth.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import re
import sys

import numpy as np

from .datasets import BENCH_COMMIT
from .evaluators import validate_bundle
from .paths import resolve_artifact
from .util import write_json


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def upstream(root):
    root = Path(root).resolve()
    provenance = json.loads((root / 'data/st_cnabench/upstream.json').read_text())
    if provenance['commit'] != BENCH_COMMIT:
        raise ValueError('Unapproved upstream revision')
    source = root / 'external' / ('ST-CNABench-' + BENCH_COMMIT)
    for entry in provenance['files']:
        if entry['path'].endswith('.py'):
            path = source / entry['path']
            if not path.resolve().is_relative_to(source.resolve()) or file_hash(path) != entry['sha256']:
                raise ValueError('Pinned upstream source changed: ' + entry['path'])
    sys.path.insert(0, str(source / 'src'))
    loaded = sys.modules.get('st_cnabench')
    if loaded and not Path(loaded.__file__).resolve().is_relative_to(source):
        raise ValueError('Different ST-CNABench already imported')
    return source


def _export_binned_profile(observation, prediction, output, *, patient_id, section_id, minimum_call_fraction):
    """Aggregate compact bins without constructing a real spot-by-gene prediction."""
    import pandas as pd
    from .observations import ObservationReader
    from .artifact_storage import open_array_manifest
    from .binning import validate_bin_axes, BIN_AXIS_KEYS
    if not patient_id or not section_id or not 0 < minimum_call_fraction <= 1:
        raise ValueError('Patient, section and valid call-fraction threshold required')
    with ObservationReader(observation) as source, open_array_manifest(prediction) as (pm, stored):
        om=source.manifest
        if not om.get('real_data'):
            raise ValueError('Real benchmark export requires real-data observations')
        if (pm.get('observation_id')!=om['id'] or pm.get('genome_build')!=om['genome_build']
                or pm.get('signal_units')!='log2_relative_expression'
                or pm.get('interval_convention')!='0-based-half-open'):
            raise ValueError('Prediction observation identity/build or signal convention mismatch')
        axes={key:stored[key] for key in ('spot_ids','section_ids','gene_ids','chromosomes','starts','ends')}
        for key,value in axes.items():
            if not np.array_equal(value,source.axes[key]):
                raise ValueError('Prediction axes differ: '+key)
        axes.update({key:stored[key] for key in BIN_AXIS_KEYS})
        mapping=validate_bin_axes(axes,pm.get('genes_per_bin',25))
        values,called=stored['relative_cna'],stored['callable_mask']
        n,b=source.shape[0],len(axes['bin_ids'])
        if values.shape!=(n,b) or called.shape!=(n,b) or called.dtype!=bool or not np.isfinite(values[called]).all():
            raise ValueError('Invalid compact bin prediction')
        eligible=(source.axes['section_ids'].astype(str)==section_id)&~source.axes['reference_mask']
        if not eligible.any():
            raise ValueError('No non-calibration spots in requested section')
        sums=np.zeros(b,np.float64);denominator=np.zeros(b,np.int64)
        gene_denominator=np.zeros(source.shape[1],np.int64)
        members=[np.flatnonzero(mapping==index) for index in range(b)]
        for start in range(0,n,128):
            stop=min(start+128,n);rows=eligible[start:stop]
            if not rows.any():continue
            observed=source.read_mask(start,stop)[rows]
            # A called bin is available in a spot only when at least one member was assayed.
            available=np.column_stack([observed[:,columns].any(axis=1) for columns in members])
            calls=called[start:stop][rows]&available
            gene_denominator+=(called[start:stop][rows][:,mapping]&observed).sum(axis=0)
            denominator+=calls.sum(axis=0)
            sums+=np.where(calls,values[start:stop][rows],0).sum(axis=0,dtype=np.float64)
        keep=denominator/eligible.sum()>=minimum_call_fraction
        if not keep.any():raise ValueError('No bins pass predeclared call coverage')
        means=np.divide(sums,denominator,out=np.full_like(sums,np.nan),where=denominator>0)
        frame=pd.DataFrame({'Chromosome':axes['bin_chromosomes'].astype(str),'Start':axes['bin_starts'],
            'End':axes['bin_ends'],'ID':axes['bin_ids'].astype(str),'CN_Score':means,
            'N_Called':denominator,'N_Eligible':int(eligible.sum()),'N_Genes':axes['bin_gene_counts']}).loc[keep]
        output=Path(output);output.mkdir(parents=True,exist_ok=False)
        frame.to_csv(output/'profile.tsv',sep='\t',index=False)
        covered_genes=(gene_denominator/eligible.sum()>=minimum_call_fraction)&keep[mapping]
        gene_coverage=pd.DataFrame({'ID':axes['gene_ids'].astype(str),'N_Called':gene_denominator,
            'N_Eligible':int(eligible.sum()),'BinID':axes['bin_ids'][mapping]}).loc[covered_genes]
        gene_coverage.to_csv(output/'gene_coverage.tsv',sep='\t',index=False)
        metadata={'dataset_id':om['id'],'patient_id':patient_id,'section_id':section_id,
            'genome_build':om['genome_build'],'interval_convention':'0-based-half-open',
            'signal_units':pm['signal_units'],'profile':'profile.tsv','sha256':file_hash(output/'profile.tsv'),
            'prediction_manifest_sha256':file_hash(prediction),'observation_manifest_sha256':file_hash(observation),
            'aggregation':'unweighted mean of callable bin log2 signals in eligible spots with assayed member genes',
            'minimum_call_fraction':minimum_call_fraction,'genes_total':source.shape[1],
            'genes_retained':int(covered_genes.sum()),'spots_eligible':int(eligible.sum()),
            'bins_total':b,'bins_retained':int(keep.sum()),'output_resolution':'bin',
            'genes_per_bin':pm.get('genes_per_bin',25),'binning_policy':pm.get('binning_policy'),
            'gene_coverage_file':'gene_coverage.tsv','gene_coverage_sha256':file_hash(output/'gene_coverage.tsv'),
            'genes_with_profile_call_coverage':int(covered_genes.sum()),
            'gene_coverage_scope':'Original gene support call counts only; no independent gene signal predictions',
            'limitations':['Patient identity is supplied provenance and requires source pairing review.',
                'Non-calibration spots are not independently established tumor cells.',
                'Bin intervals span their member genes; membership is disjoint but coordinate spans may overlap.',
                'Output bins do not establish gene-level independent accuracy, absolute copy or historical WGD.']}
        write_json(output/'profile.json',metadata)
        return metadata


def export_profile(observation, prediction, output, *, patient_id, section_id, minimum_call_fraction=0.5):
    """Export one section's non-calibration mean profile, without DNA input."""
    observation_path = resolve_artifact(observation)
    if observation_path.is_dir():
        observation_path /= 'manifest.json'
    prediction_path = resolve_artifact(prediction)
    if prediction_path.is_dir():
        prediction_path /= 'manifest.json'
    from .binning import is_binned_prediction
    if is_binned_prediction(json.loads(prediction_path.read_text())):
        return _export_binned_profile(observation_path, prediction_path, output, patient_id=patient_id,
            section_id=section_id, minimum_call_fraction=minimum_call_fraction)
    # Output storage follows the declared prediction contract, independently
    # of whether the source counts were NPZ or a sparse H5AD view.
    if (json.loads(prediction_path.read_text()).get('prediction_format') == 'bioalgo_relative_cna_v1'
            or json.loads(observation_path.read_text()).get('storage_format', 'npz') != 'npz'):
        from .sparse_predictions import export_sparse_profile
        return export_sparse_profile(observation_path, prediction_path, output, patient_id=patient_id,
                                     section_id=section_id, minimum_call_fraction=minimum_call_fraction)
    import pandas as pd
    if not patient_id or not section_id or not 0 < minimum_call_fraction <= 1:
        raise ValueError('Patient, section and valid call-fraction threshold required')
    om, obs, pm, pred, _, _ = validate_bundle(observation, prediction)
    if not om.get('real_data'):
        raise ValueError('Real benchmark export requires real-data observations')
    selected = (obs['section_ids'].astype(str) == section_id) & ~obs['reference_mask']
    if not selected.any():
        raise ValueError('No non-calibration spots in requested section')
    calls = pred['callable_mask'][selected] & obs.get('count_mask', np.ones_like(pred['callable_mask']))[selected]
    denominator = calls.sum(axis=0)
    keep = denominator / selected.sum() >= minimum_call_fraction
    sums = np.where(calls, pred['relative_cna'][selected], 0).sum(axis=0)
    means = np.divide(sums, denominator, out=np.full_like(sums, np.nan), where=denominator > 0)
    frame = pd.DataFrame({'Chromosome': obs['chromosomes'].astype(str), 'Start': obs['starts'],
                          'End': obs['ends'], 'ID': obs['gene_ids'].astype(str), 'CN_Score': means,
                          'N_Called': denominator, 'N_Eligible': int(selected.sum())})
    frame = frame.loc[keep]
    if frame.empty:
        raise ValueError('No genes pass predeclared call coverage')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    profile = output / 'profile.tsv'
    frame.to_csv(profile, sep='\t', index=False)
    metadata = {'dataset_id': om['id'], 'patient_id': patient_id, 'section_id': section_id,
                'genome_build': om['genome_build'], 'interval_convention': '0-based-half-open',
                'signal_units': pm['signal_units'], 'profile': 'profile.tsv', 'sha256': file_hash(profile),
                'prediction_manifest_sha256': file_hash(resolve_artifact(prediction)),
                'observation_manifest_sha256': file_hash(resolve_artifact(observation)),
                'aggregation': 'unweighted mean of callable log2 signals in selected non-calibration spots',
                'minimum_call_fraction': minimum_call_fraction, 'genes_total': len(keep),
                'genes_retained': int(keep.sum()), 'spots_eligible': int(selected.sum()),
                'limitations': ['Patient identity is supplied provenance and requires source pairing review.',
                               'Non-calibration spots are not independently established tumor cells.',
                               'RNA signal concordance does not establish absolute copy or historical WGD.']}
    write_json(output / 'profile.json', metadata)
    return metadata


def checked_artifact(manifest_path, field):
    manifest_path = Path(manifest_path).resolve()
    metadata = json.loads(manifest_path.read_text())
    path = (manifest_path.parent / metadata[field]).resolve()
    if not path.is_relative_to(manifest_path.parent):
        raise ValueError('Artifact must remain inside its provenance directory')
    if file_hash(path) != metadata['sha256']:
        raise ValueError('Artifact hash mismatch')
    return metadata, path


def checked_facets_truth(truth_manifest, *, require_minor=True, supported_builds=('GRCh38',)):
    tm, truth_path = checked_artifact(truth_manifest, 'facets_vcf')
    if tm.get('kind') != 'matched_bulk_dna' or tm.get('genome_build') not in supported_builds:
        raise ValueError('Requires matched bulk DNA truth on a supported genome: ' + ', '.join(supported_builds))
    if not tm.get('pairing_source') or not tm.get('patient_id') or not tm.get('dataset_id'):
        raise ValueError('Missing sample pairing provenance')
    if tm.get('interval_convention') != '1-based-inclusive':
        raise ValueError('FACETS VCF coordinate convention must be explicit')
    if tm['genome_build'] == 'GRCh37':
        references = [line.split('=', 1)[1].strip() for line in truth_path.read_text().splitlines() if line.startswith('##reference=')]
        if len(references) != 1 or references[0] not in {'hg19', 'GRCh37', 'GRCh37.p13'}:
            raise ValueError('GRCh37 truth requires an explicit matching VCF reference header')
    records = 0
    for line in truth_path.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        columns = line.split('\t')
        if len(columns) < 8:
            raise ValueError('Malformed FACETS record')
        info = dict(item.split('=', 1) for item in columns[7].split(';') if '=' in item)
        required = ('END', 'TCN_EM', 'LCN_EM') if require_minor else ('END', 'TCN_EM')
        if any(info.get(k) in (None, '.') for k in required):
            raise ValueError('Incomplete FACETS truth; cannot silently impute diploid state')
        start, end, total = int(columns[1]), int(info['END']), int(info['TCN_EM'])
        minor = int(info['LCN_EM']) if info.get('LCN_EM') not in (None, '.') else None
        if start < 1 or end < start or total < 0 or (minor is not None and (minor < 0 or minor > total)):
            raise ValueError('Invalid FACETS interval or copy state')
        records += 1
    if not records:
        raise ValueError('Empty FACETS truth')
    return tm, truth_path


def _thresholds(scores):
    unique = np.unique(scores)
    losses, gains = unique[unique < 0], unique[unique > 0]
    if len(losses) > 200:
        losses = losses[np.round(np.linspace(0, len(losses) - 1, 200)).astype(int)]
    elif len(losses) == 0:
        losses = np.array([-1.0])
    if len(gains) > 200:
        gains = gains[np.round(np.linspace(0, len(gains) - 1, 200)).astype(int)]
    elif len(gains) == 0:
        gains = np.array([1.0])
    return np.append(losses, 0.0), np.insert(gains, 0, 0.0)


def _f1(true_positive, denominator):
    return np.divide(2.0 * true_positive, denominator,
        out=np.zeros(denominator.shape, dtype=np.float64), where=denominator != 0)


def _max_f1_sweep(gt_events, pred_scores, *, fallback):
    """Evaluate the identical grid and select its first optimum in native order."""
    truth, prediction = np.asarray(gt_events), np.asarray(pred_scores)
    if (truth.ndim != 1 or prediction.shape != truth.shape or not len(truth)
            or prediction.dtype != np.dtype(np.float64) or not np.isfinite(prediction).all()
            or truth.dtype.kind not in 'fiub' or not np.isin(truth, (-1, 0, 1)).all()):
        return fallback(gt_events, pred_scores)

    loss_thresholds, gain_thresholds = _thresholds(prediction)
    order = np.argsort(prediction, kind='stable')
    scores, labels = prediction[order], truth[order]
    prefix = np.empty((3, len(truth) + 1), dtype=np.int64)
    prefix[:, 0] = 0
    for index, value in enumerate((-1, 0, 1)):
        np.cumsum(labels == value, dtype=np.int64, out=prefix[index, 1:])
    loss_n, neutral_n, gain_n = prefix[:, -1]

    # Native comparisons are strict. The region between them is neutral and
    # includes both threshold values when those values occur in the data.
    left = np.searchsorted(scores, loss_thresholds, side='left')
    right = np.searchsorted(scores, gain_thresholds, side='right')
    predicted_loss, predicted_gain = left, len(truth) - right
    loss_tp = prefix[0, left]
    gain_tp = gain_n - prefix[2, right]
    neutral_tp = prefix[1, right][None, :] - prefix[1, left][:, None]
    loss_denom, gain_denom = loss_n + predicted_loss, gain_n + predicted_gain
    neutral_denom = neutral_n + right[None, :] - left[:, None]

    # sklearn's macro average uses the union of actual and predicted classes.
    # Keep numeric class order and select the first row-major maximum.
    classes = ((loss_denom > 0)[:, None].astype(np.int64)
               + (neutral_denom > 0) + (gain_denom > 0)[None, :])
    scores_by_threshold = ((_f1(loss_tp, loss_denom)[:, None]
                            + _f1(neutral_tp, neutral_denom))
                           + _f1(gain_tp, gain_denom)[None, :]) / classes
    i, j = np.unravel_index(np.argmax(scores_by_threshold), scores_by_threshold.shape)
    return {
        'Max_Macro_F1': scores_by_threshold[i, j],
        'Opt_Gain_Threshold': gain_thresholds[j],
        'Gain_Sensitivity': gain_tp[j] / gain_n if gain_n else np.nan,
        'Gain_Precision': gain_tp[j] / predicted_gain[j] if predicted_gain[j] else np.nan,
        'Opt_Loss_Threshold': loss_thresholds[i],
        'Loss_Sensitivity': loss_tp[i] / loss_n if loss_n else np.nan,
        'Loss_Precision': loss_tp[i] / predicted_loss[i] if predicted_loss[i] else np.nan,
    }


def _development_metric_runner(native):
    """Leave the native module untouched and keep the original runner as fallback."""
    from importlib.metadata import version, PackageNotFoundError
    from types import FunctionType

    versions = {'numpy': '2.5.3', 'pandas': '3.0.6', 'scikit_learn': '1.9.1'}
    fallback = native.__globals__['calc_max_f1_sweep']
    try:
        if (
            file_hash(native.__code__.co_filename) != 'e3c027ab141d102c302e264577b9469c84351aa4b3ba644e6b8f6f38f31121ac'
            or file_hash(fallback.__code__.co_filename) != '94901a5f221e592b4ad9f22925b2ca23504d676076ef28e4354dbe4d45066703'
            or version('scikit-learn') != versions['scikit_learn']
            or version('pandas') != versions['pandas']
            or np.__version__ != versions['numpy']
        ):
            return native
    except (OSError, PackageNotFoundError):
        return native

    def sweep(gt_events, pred_scores):
        return _max_f1_sweep(gt_events, pred_scores, fallback=fallback)

    scoped = dict(native.__globals__, calc_max_f1_sweep=sweep)
    return FunctionType(native.__code__, scoped, native.__name__, native.__defaults__, native.__closure__)


def evaluate_cna_profile(root, profiles, truth_manifest, output, *, bin_size=100000):
    """Use upstream FACETS loading, common-bin mapping and exact official metrics.

    `profiles` is {method_name: exported_profile_manifest}. All methods are
    aligned together, retaining the official intersection policy and reporting
    its denominators explicitly. No threshold from this evaluation is promoted
    to a frozen deployment threshold.
    """
    return _evaluate_cna_profile(root, profiles, truth_manifest, output, bin_size=bin_size,
                                 accelerate_f1_sweep=False)


def evaluate_supplemental_profile(root, profiles, truth_manifest, output, *, bin_size=100000):
    """Use the verified threshold-sweep implementation for supplemental development."""
    return _evaluate_cna_profile(root, profiles, truth_manifest, output, bin_size=bin_size,
                                 accelerate_f1_sweep=True)


def _evaluate_cna_profile(root, profiles, truth_manifest, output, *, bin_size, accelerate_f1_sweep):
    import pandas as pd
    if not profiles or not isinstance(bin_size, int) or bin_size <= 0:
        raise ValueError('Profiles and positive integer bin size required')
    if any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]*', name) or name == 'GT' for name in profiles):
        raise ValueError('Invalid or reserved method name')
    tm, truth_path = checked_facets_truth(truth_manifest, require_minor=False, supported_builds=('GRCh38', 'GRCh37'))
    source = upstream(root)
    GTLoader = importlib.import_module('st_cnabench.evaluate.loaders.gt').GTLoader
    mapping = importlib.import_module('st_cnabench.evaluate.tasks.cna_profile.mapping').run_mapping
    metrics = importlib.import_module('st_cnabench.evaluate.tasks.cna_profile.metrics').run_metrics
    binning = importlib.import_module('st_cnabench.evaluate.utils.binning').map_to_bin
    grch37 = tm['genome_build'] == 'GRCh37'
    if grch37:
        from .benchmark_grch37 import reference_bins, chromosome_info, load_total_copy, align_total_copy
        bins, reference = reference_bins(root, bin_size)
        chrom_info, _ = chromosome_info(root)
    else:
        bins = importlib.import_module('st_cnabench.evaluate.utils.genomics').generate_ref_bins(bin_size=bin_size)
        reference = {'genome_build': 'GRCh38', 'implementation': 'Pinned native hg38 reference'}
    frames, provenance = {}, {}
    for name, manifest in profiles.items():
        meta, path = checked_artifact(manifest, 'profile')
        if any(meta.get(key) != tm.get(key) for key in ('dataset_id', 'patient_id', 'genome_build')):
            raise ValueError('Prediction and truth sample/build mismatch')
        if tm.get('section_id') and meta.get('section_id') != tm['section_id']:
            raise ValueError('Prediction and truth section mismatch')
        if meta.get('interval_convention') != '0-based-half-open' or meta.get('signal_units') != 'log2_relative_expression':
            raise ValueError('Unsupported profile coordinates/units')
        frame = pd.read_csv(path, sep='\t', dtype={'Chromosome': str})
        if frame.empty or not np.isfinite(frame[['Start', 'End', 'CN_Score']].to_numpy()).all():
            raise ValueError('Empty or nonfinite profile')
        if (frame['Start'] < 0).any() or (frame['End'] <= frame['Start']).any():
            raise ValueError('Invalid profile intervals')
        frame['Chromosome'] = frame['Chromosome'].str.replace(r'^chr', '', regex=True)
        if grch37 and any(row.Chromosome not in chrom_info or row.End > chrom_info[row.Chromosome]['len'] for row in frame.itertuples()):
            raise ValueError('Profile interval outside canonical GRCh37 reference')
        frames[name], provenance[name] = frame, meta
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    loader = GTLoader('cna_profile', 'GT', str(truth_path.parent), str(output))
    gt = load_total_copy(truth_path, chrom_info) if grch37 else loader.extract_cna_profile(str(truth_path))
    # Native loading invents diploid minor-copy defaults for missing LCN. That
    # field has no role in total-copy scoring and must not escape as LOH truth.
    gt = gt.drop(columns=['LOH_Status'], errors='ignore')
    gt.to_csv(output / 'GT_cna_profile_GT.tsv', sep='\t', index=False)
    gt_count = int(binning(gt[['Chromosome', 'Start', 'End', 'GT_Score']].rename(columns={'GT_Score': 'Value'}), bins).notna().sum())
    individual_counts = {name: int(binning(frame[['Chromosome', 'Start', 'End', 'CN_Score']].rename(columns={'CN_Score': 'Value'}), bins).notna().sum()) for name, frame in frames.items()}
    aligned = align_total_copy(gt, frames, bins) if grch37 else mapping({'CN_Profile': {'GT': gt, **frames}}, bin_size=bin_size)
    if len(aligned['CN_Profile']) < 2:
        raise ValueError('Fewer than two common bins; no valid correlation comparison')
    aligned['CN_Profile'].to_csv(output / 'aligned_cn.tsv', sep='\t', index=False)
    if accelerate_f1_sweep:
        metrics = _development_metric_runner(metrics)
    scores = metrics(aligned, save_dir=str(output))
    record = {'status': 'completed', 'task': 'cna_profile', 'scope': 'sample-level RNA/DNA concordance',
              'upstream_commit': BENCH_COMMIT, 'upstream_directory': str(source),
              'truth_manifest_sha256': file_hash(truth_manifest), 'truth': tm,
              'profiles': provenance, 'bin_size': bin_size, 'truth_bins': gt_count,
              'reference': reference,
              'method_bins': individual_counts, 'common_bins': len(aligned['CN_Profile']),
              'common_truth_coverage': len(aligned['CN_Profile']) / gt_count if gt_count else 0,
              'metrics': json.loads(scores.to_json(orient='records')),
              'threshold_policy': 'Official maximum F1 is an evaluation oracle, not a deployable threshold.',
              'focal_policy': 'Pinned native Focal_T1/T2 sensitivity counts aligned bins at the global oracle thresholds; not event-level recovery or an event-count-weighted multi-dataset summary.',
              'coordinate_policy': ('GRCh37 extension: inclusive FACETS POS/END explicitly converted to [POS-1,END); native metric and bin-aggregation semantics retained.' if grch37 else 'Exact pinned upstream FACETS POS handling retained; no silent boundary correction.'),
              'minor_copy_policy': 'Total-copy track requires TCN only; missing minor states are not imputed or emitted as LOH truth. CN-LOH keeps its stricter complete-state gate.',
              'unsupported': {'LOH': 'Relative RNA profiles only; use benchmark cn-loh with allele-aware predictions',
                              'spot_CNA_accuracy': 'Bulk DNA is not spot-level truth',
                              'WGD_accuracy': 'No historical WGD truth'}}
    write_json(output / 'result.json', record)
    return record
