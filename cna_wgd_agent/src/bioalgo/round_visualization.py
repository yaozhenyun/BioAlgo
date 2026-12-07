"""Evaluator-owned, memory-bounded figures and an isolated interpretation role.

Raw truth is read only here, after scoring. Neither candidate input nor the
model's interpretation packet contains truth arrays. Rendering never executes
candidate code and does not participate in scientific acceptance.
"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from .util import jsonable, redact, sha256, write_json
from .visualization_contract import (CONTRACT_VERSION, NARRATIVE_SECTIONS, FIGURE_TITLES, STYLE,
    reference_mode, case_key, selected_cases, coverage_summary, interpretation_prompt)


# Include clone panels in both the measured and interpretation galleries.
from .subclone_partition import TITLE as PARTITION_TITLE
FIGURE_TITLES = {**FIGURE_TITLES, 'subclone_partition': PARTITION_TITLE}

VISUALIZATION_PROMPT = (
    'Read report_context.json and submit visualization.md with submit_visualization. '
    'Explain the current simulated and real-data results against ground truth, fixed CopyKAT '
    'and the incumbent frozen BEFORE this round. Refer to actual figure IDs. Distinguish '
    'sampled visual summaries from the full-domain evaluator metrics. Bulk DNA has only '
    'patient-level truth; do not invent spot truth or H&E labels. Search merit is a fixed '
    'ranking, not qualification. Report unavailable plots, failed cases and limitations. '
    'You receive figure metadata and measured values, not image pixels: do not claim pixel-level inspection or visual patterns unsupported by this evidence. '
    'Distinguish a figure existing from numerical conclusions. '
    'The deterministic plots already exist and remain available if your interpretation fails.')

MAX_SPOTS = 256
MAX_GENES = 512
MAX_AXIS_BYTES = 32 * 1024 * 1024
MAX_STREAM_ROW_BYTES = 32 * 1024 * 1024
METRICS = ('PCC', 'Gain_AUC', 'Loss_AUC', 'Macro_AUC')


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': STYLE['font_family'], 'font.size': STYLE['font_size']})
    return plt


def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and np.isfinite(value)


def _indices(size, limit):
    return np.unique(np.linspace(0, size - 1, min(size, limit), dtype=int))


def _array_file(manifest):
    from .artifact_storage import array_archive_paths
    meta, arrays, _ = array_archive_paths(manifest)
    return meta, arrays


def _header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version in {(2, 0), (3, 0)}:
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError('Unsupported NPY header')
    if dtype.hasobject:
        raise ValueError('Object arrays are not permitted')
    return shape, fortran, dtype


def _small_array(archive, key):
    """Read one metadata axis without loading unrelated counts or truth arrays."""
    with zipfile.ZipFile(archive) as z, z.open(key + '.npy') as stream:
        shape, _, dtype = _header(stream)
        if int(np.prod(shape, dtype=object)) * dtype.itemsize > MAX_AXIS_BYTES:
            raise ValueError('Metadata axis exceeds renderer memory bound')
    with np.load(archive, allow_pickle=False) as data:
        return data[key]


def _sample_matrix(archive, key, rows, cols, expected_shape):
    """Stream compressed C-order rows; never materialize a full spot/gene matrix."""
    with zipfile.ZipFile(archive) as z, z.open(key + '.npy') as stream:
        shape, fortran, dtype = _header(stream)
        if tuple(shape) != tuple(expected_shape) or len(shape) != 2 or fortran:
            raise ValueError('Matrix shape/order differs from bounded renderer contract')
        width = shape[1] * dtype.itemsize
        if width > MAX_STREAM_ROW_BYTES:
            raise ValueError('Matrix row exceeds renderer memory bound')
        result = np.empty((len(rows), len(cols)), dtype=dtype)
        selected = {int(row): i for i, row in enumerate(rows)}
        for row in range(int(rows[-1]) + 1):
            # ZipExtFile.read() can return a short final row in a damaged file.
            raw = stream.read(width)
            if len(raw) != width:
                raise ValueError('Truncated matrix')
            if row in selected:
                result[selected[row]] = np.frombuffer(raw, dtype=dtype)[cols]
        return result


def _slug(value):
    return re.sub(r'[^A-Za-z0-9_.-]', '-', str(value))[:100] or 'case'


def _save_figure(figure, output, stem, title, caption):
    plt = _plt()
    figure.tight_layout()
    filename = stem + '.png'
    figure.savefig(output / filename, dpi=110, metadata={'Software': 'bioalgo deterministic renderer'})
    plt.close(figure)
    return {'id': stem, 'file': filename, 'title': title, 'caption': caption,
            'sha256': sha256(output / filename)}


def _metrics_table(row):
    result = {}
    for method in ('candidate', 'CopyKAT'):
        result[method] = {name: float(row.get(method, {}).get(name))
                          if _finite(row.get(method, {}).get(name)) else None for name in METRICS}
    result['full_coverage'] = float(row['full_coverage']) if _finite(row.get('full_coverage')) else None
    result['domain_coverage'] = float(row['domain_coverage']) if _finite(row.get('domain_coverage')) else None
    if row.get('domain_sha256'):
        result['domain_sha256'] = str(row['domain_sha256'])
    for key in ('callability', 'profile_coverage'):
        if isinstance(row.get(key), dict):
            result[key] = {k:v for k,v in row[key].items() if v is None or isinstance(v,(bool,int,float))}
    for key in ('negative_rmse', 'negative_altered_fraction'):
        result[key] = float(row[key]) if _finite(row.get(key)) else None
    for key in ('spots_eligible', 'spots_retained', 'genes_retained', 'bins',
                'fixed_domain_entries', 'eligible_entries', 'candidate_called_entries'):
        if isinstance(row.get(key), int):
            result[key] = row[key]
    return result


def _observation_view(manifest):
    meta, arrays = _array_file(manifest)
    axes = {key: _small_array(arrays, key) for key in
            ('spot_ids', 'gene_ids', 'chromosomes', 'starts', 'ends')}
    n, g = len(axes['spot_ids']), len(axes['gene_ids'])
    if n < 1 or g < 1:
        raise ValueError('Invalid observation axes')
    with zipfile.ZipFile(arrays) as archive:
        names = set(archive.namelist())
    axes['coordinates'] = (_small_array(arrays, 'coordinates') if 'coordinates.npy' in names
                           else np.full((n, 2), np.nan))
    if axes['coordinates'].shape != (n, 2):
        raise ValueError('Invalid coordinate shape')
    valid = np.isfinite(axes['coordinates']).all(axis=1)
    if 'spatial_valid_mask.npy' in names:
        declared = _small_array(arrays, 'spatial_valid_mask')
        if declared.dtype != bool or declared.shape != (n,):
            raise ValueError('Invalid spatial validity mask')
        valid &= declared
    elif meta.get('source_quality_policy') == 'rna_only_spatial_unverified':
        valid[:] = False  # Undeclared placeholder coordinates are never placed.
    axes['spatial_valid_mask'] = valid
    from .binning import _chromosome_key
    rank={chrom:index for index,chrom in enumerate(sorted(set(axes['chromosomes'].astype(str)),key=_chromosome_key))}
    chromosome_rank=np.asarray([rank[str(chrom)] for chrom in axes['chromosomes']],dtype=np.int64)
    genomic_order=np.lexsort((axes['gene_ids'].astype(str),axes['ends'],axes['starts'],chromosome_rank))
    rows, cols = _indices(n, MAX_SPOTS), genomic_order[_indices(g, MAX_GENES)]
    return meta, arrays, axes, rows, cols


def _prediction_view(manifest, axes, rows, cols, *, baseline=False):
    from .artifact_storage import array_archive_paths
    meta, arrays, axes_file = array_archive_paths(manifest)
    for key in ('spot_ids', 'gene_ids', 'chromosomes', 'starts'):
        if not np.array_equal(_small_array(axes_file or arrays, key), axes[key]):
            raise ValueError('Prediction axes differ: ' + key)
    from .binning import is_binned_prediction, validate_bin_axes, BIN_AXIS_KEYS
    shape = (len(axes['spot_ids']), len(axes['gene_ids']))
    if not baseline and is_binned_prediction(meta):
        bin_axes = {key: _small_array(axes_file or arrays, key) for key in BIN_AXIS_KEYS}
        genomic = {key: axes[key] for key in ('gene_ids', 'chromosomes', 'starts', 'ends')}
        validate_bin_axes({**genomic, **bin_axes}, meta.get('genes_per_bin', 25))
        cols = bin_axes['gene_to_bin'][cols]
        shape = (len(axes['spot_ids']), len(bin_axes['bin_ids']))
    values = _sample_matrix(arrays, 'scores' if baseline else 'relative_cna', rows, cols, shape).astype(float)
    mask = _sample_matrix(arrays, 'callable_mask', rows, cols, shape)
    if mask.dtype != bool or not np.isfinite(values[mask]).all():
        raise ValueError('Invalid callable prediction values')
    values[~mask] = np.nan
    return values


def _genome_labels(ax, axes, cols):
    chromosomes = axes['chromosomes'][cols].astype(str)
    transitions = np.r_[0, np.flatnonzero(chromosomes[1:] != chromosomes[:-1]) + 1]
    ax.set_xticks(transitions)
    ax.set_xticklabels(chromosomes[transitions], fontsize=7, rotation=90, ha='center')
    ax.set_xlabel('Chromosome (natural genomic order; fixed reference-position subset)')


def _native_baseline_view(binding, axes, rows, cols):
    """Stream an existing official gene-by-cell TSV into the bounded display."""
    path = Path(binding['path'])
    if sha256(path) != binding['sha256']:
        raise ValueError('Official CopyKAT display source changed')
    wanted_genes = {str(axes['gene_ids'][c]): i for i,c in enumerate(cols)}
    result = np.full((len(rows), len(cols)), np.nan)
    with path.open(encoding='utf-8', newline='') as stream:
        def lines():
            while True:
                line = stream.readline(MAX_STREAM_ROW_BYTES + 1)
                if len(line.encode('utf-8')) > MAX_STREAM_ROW_BYTES:
                    raise ValueError('Official CopyKAT TSV row exceeds display bound')
                if not line: break
                yield line
        reader = csv.reader(lines(), delimiter='\t')
        header = next(reader)
        if len(header) != len(set(header)) or 'ensembl_gene_id' not in header:
            raise ValueError('Invalid official CopyKAT header')
        gene_column = header.index('ensembl_gene_id')
        positions = {name:i for i,name in enumerate(header)}
        selected_spots = [(i,positions[str(axes['spot_ids'][r])]) for i,r in enumerate(rows)
                          if str(axes['spot_ids'][r]) in positions]
        seen = set()
        for values in reader:
            if len(values) != len(header): raise ValueError('Invalid official CopyKAT TSV row')
            gene = values[gene_column]
            if gene not in wanted_genes: continue
            if gene in seen: raise ValueError('Duplicate official CopyKAT gene')
            seen.add(gene)
            for i,j in selected_spots:
                value = float(values[j])
                if not np.isfinite(value): raise ValueError('Nonfinite official CopyKAT score')
                result[i,wanted_genes[gene]] = value
    return result


def _case_matrices(case, case_id, kind, output, previous=None, previous_directory=None):
    _, _, axes, rows, cols = _observation_view(case['observation_manifest'])
    layers, states = [], {}
    errors = {}
    def layer(key, label, unit, loader):
        try:
            values = loader()
            states[key] = 'rendered'
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            values = np.full((len(rows), len(cols)), np.nan)
            states[key] = 'unavailable'
            errors[key] = type(exc).__name__ + ': ' + redact(exc)[:400]
        layers.append((key, label, values, unit))
    if kind == 'simulation':
        def truth_values():
            _, actual = _array_file(case['truth_manifest'])
            return _sample_matrix(actual, 'relative_signal', rows, cols,
                                  (len(axes['spot_ids']), len(axes['gene_ids']))).astype(float)
        layer('truth', 'Simulation ground truth', 'log2 relative signal', truth_values)
    prediction = case.get('prediction') or case.get('application', {}).get('prediction')
    from .binning import is_binned_prediction
    prediction_meta = {}
    prediction_error = None
    try:
        prediction_meta = json.loads(Path(prediction).read_text()) if prediction else {}
        binned = bool(prediction and is_binned_prediction(prediction_meta))
    except (OSError, ValueError, KeyError) as exc:
        binned = False
        prediction_error = exc
    def candidate_values():
        if prediction_error is not None: raise prediction_error
        if not prediction: raise ValueError('Current prediction unavailable')
        return _prediction_view(prediction, axes, rows, cols)
    if case.get('status') != 'baseline_only_no_candidate':
        layer('current', 'Current candidate (bin25 reference sampling)' if binned else 'Current candidate',
              'log2 relative RNA CNA', candidate_values)
    display = None
    if prediction and states.get('current') == 'rendered':
        values = next(v for key,_,v,_ in layers if key == 'current')
        display_file = case_id + '-candidate-display.npz'
        np.savez_compressed(output / display_file, candidate=values, spot_ids=axes['spot_ids'][rows],
                            gene_ids=axes['gene_ids'][cols], rows=rows, cols=cols)
        display = {'file': display_file, 'sha256': sha256(output / display_file)}
        if binned:
            display.update(output_resolution='bin', genes_per_bin=prediction_meta.get('genes_per_bin', 25),
                           display_space='bounded_gene_reference_sampling')
    if previous:
        def incumbent_values():
            reference = previous['candidate_display']
            prior_file = (previous_directory / reference['file']).resolve()
            if not prior_file.is_relative_to(previous_directory) or sha256(prior_file) != reference['sha256']:
                raise ValueError('Incumbent display integrity failure')
            with np.load(prior_file, allow_pickle=False) as prior:
                if (not np.array_equal(prior['spot_ids'], axes['spot_ids'][rows]) or
                        not np.array_equal(prior['gene_ids'], axes['gene_ids'][cols])):
                    raise ValueError('Incumbent display domain differs')
                return prior['candidate'].copy()
        layer('incumbent', 'Pre-round incumbent', 'log2 relative RNA CNA', incumbent_values)
    def baseline_values():
        if case.get('baseline'): return _prediction_view(case['baseline'], axes, rows, cols, baseline=True)
        if case.get('baseline_raw'): return _native_baseline_view(case['baseline_raw'], axes, rows, cols)
        raise ValueError('Fixed CopyKAT per-spot source unavailable')
    layer('CopyKAT', 'Fixed CopyKAT', 'native logFT-relative score (not log2)', baseline_values)
    plt = _plt()
    fig, plots = plt.subplots(len(layers), 1, figsize=(12, 2.6 * len(layers)), squeeze=False)
    fig.suptitle(str(case.get('id', case_id)), fontsize=11)
    clipping = {}
    cmap = plt.get_cmap(STYLE['colormap']).with_extremes(bad=STYLE['missing_color'])
    for ax, (key, label, values, unit) in zip(plots[:, 0], layers):
        lo, hi = STYLE['log2_range' if unit.startswith('log2 ') else 'copykat_native_range']
        finite = values[np.isfinite(values)]
        clipping[key] = {'range':[lo,hi], 'unit':unit, 'finite_values':int(finite.size),
                         'clipped_values':int(((finite < lo) | (finite > hi)).sum())}
        image = ax.imshow(np.ma.masked_invalid(values), aspect='auto', cmap=cmap, vmin=lo, vmax=hi,
                          interpolation='nearest')
        ax.set_title(label + ' | ' + unit + (' | unavailable' if states[key] != 'rendered' else ''), fontsize=10)
        ax.set_ylabel('Displayed spots'); _genome_labels(ax, axes, cols)
        fig.colorbar(image, ax=ax, fraction=.02, pad=.01)
    sampling = {'spots_displayed':len(rows), 'spots_total':len(axes['spot_ids']),
                'genes_displayed':len(cols), 'genes_total':len(axes['gene_ids']),
                'selection':STYLE['sampling'], 'panel_states':states, 'panel_diagnostics':errors,
                'color_scales':clipping, 'family_states':{},
                'spatial_valid_total':int(axes['spatial_valid_mask'].sum())}
    caption = (f"Display: {len(rows)}/{sampling['spots_total']} spots and {len(cols)}/{sampling['genes_total']} genomic reference positions. "
               'Candidate and simulation truth share a fixed log2 range; CopyKAT uses separate native units/color range. '
               'Gray means unavailable/missing calls, never biological zero. Fixed ranges apply across rounds; clipping counts are in the manifest. '
               'Figures are sampled; all metrics use the full frozen domain.')
    if binned:
        sampling.update(output_resolution='bin', genes_per_bin=prediction_meta.get('genes_per_bin',25),
                        display_space='bounded_gene_reference_sampling')
        caption += ' Bin25 output: displayed genomic reference positions sample their containing bin; repeats are not independent gene predictions.'
    figures = []
    try:
        figures.append(_save_figure(fig, output, case_id+'-genome', FIGURE_TITLES['cna_heatmap'], caption))
        figures[-1]['type'] = 'cna_heatmap'
        sampling['family_states']['cna_heatmap'] = 'rendered' if all(v == 'rendered' for v in states.values()) else 'unavailable'
    except (OSError, ValueError, KeyError) as exc:
        plt.close(fig)
        sampling['family_states']['cna_heatmap'] = 'render_failed'
        sampling['panel_diagnostics']['cna_heatmap'] = redact(exc)[:400]
    valid = axes['spatial_valid_mask'][rows]
    sampling['spatial_spots_displayed'] = int(valid.sum())
    try:
        if valid.any():
            fig, plots = plt.subplots(1,len(layers),figsize=(4.4*len(layers),4),squeeze=False)
            fig.suptitle(str(case.get('id',case_id)),fontsize=11)
            coords = axes['coordinates'][rows][valid]
            for ax, (key,label,values,unit) in zip(plots[0],layers):
                count = np.isfinite(values).sum(axis=1)
                burden = np.divide(np.nansum(np.abs(values),axis=1),count,out=np.full(len(rows),np.nan),where=count>0)
                lo,hi = STYLE['spatial_log2_range' if unit.startswith('log2 ') else 'spatial_copykat_range']
                ax.scatter(coords[:,0],coords[:,1],s=10,color=STYLE['missing_color'])
                scatter = ax.scatter(coords[:,0],coords[:,1],c=np.ma.masked_invalid(burden[valid]),s=10,cmap='viridis',vmin=lo,vmax=hi)
                ax.set_aspect('equal');ax.invert_yaxis();ax.set_title(label+(' | unavailable' if states[key]!='rendered' else ''),fontsize=10)
                ax.set_xlabel('Spatial x');ax.set_ylabel('Spatial y')
                fig.colorbar(scatter,ax=ax,label='Mean absolute displayed-position signal\n'+unit,fraction=.05)
                sampling['color_scales'][key]['spatial_range'] = [lo,hi]
                sampling['color_scales'][key]['spatial_clipped_spots'] = int((burden[valid] > hi).sum())
            figures.append(_save_figure(fig,output,case_id+'-spatial',FIGURE_TITLES['spatial'],caption+
                ' Only valid coordinates are placed; invalid-coordinate RNA rows remain in the heatmap. '+
                ('Simulated spot truth is available.' if kind=='simulation' else 'Real-data maps show predictions only. Bulk DNA cannot establish per-spot truth.')))
            figures[-1]['type']='spatial'
            sampling['family_states']['spatial']='rendered' if all(v=='rendered' for v in states.values()) else 'unavailable'
        else:
            sampling['family_states']['spatial']='unavailable'
            sampling['spatial_reason']='No valid coordinates in bounded display; RNA heatmap is retained.'
    except (OSError, ValueError, KeyError) as exc:
        plt.close(fig)
        sampling['family_states']['spatial'] = 'render_failed'
        sampling['panel_diagnostics']['spatial'] = redact(exc)[:400]
    sampling['family_states']['he_image']='not_applicable' if kind=='simulation' else 'unavailable'
    if kind=='real':
        image_observation=case.get('histology_observation_manifest',case['observation_manifest'])
        from .copykat_capabilities import multimodal_arrays
        try:
            image_data=multimodal_arrays(image_observation,axes)
            if bool(image_data['image_available']):
                pixels=image_data['image_coordinates'][rows]
                image_valid=valid & np.isfinite(pixels).all(axis=1)
                if 'image_mask' in image_data: image_valid &= np.asarray(image_data['image_mask'],dtype=bool)[rows]
                sampling['he_registered_spots_displayed']=int(image_valid.sum())
                fig,plots=plt.subplots(1,len(layers)+1,figsize=(4.4*(len(layers)+1),4),squeeze=False)
                fig.suptitle(str(case.get('id',case_id)),fontsize=11)
                for ax in plots[0]:ax.imshow(image_data['image_rgb']);ax.set_axis_off()
                plots[0][0].set_title('Source H&E image',fontsize=10)
                for ax,(key,label,values,unit) in zip(plots[0][1:],layers):
                    count=np.isfinite(values).sum(axis=1)
                    burden=np.divide(np.nansum(np.abs(values),axis=1),count,out=np.full(len(rows),np.nan),where=count>0)
                    lo,hi=STYLE['spatial_log2_range' if unit.startswith('log2 ') else 'spatial_copykat_range']
                    ax.scatter(pixels[image_valid,0],pixels[image_valid,1],s=10,color=STYLE['missing_color'])
                    scatter=ax.scatter(pixels[image_valid,0],pixels[image_valid,1],c=np.ma.masked_invalid(burden[image_valid]),s=10,cmap='viridis',vmin=lo,vmax=hi,alpha=.8)
                    ax.set_title(label+(' | unavailable' if states[key]!='rendered' or not image_valid.any() else ''),fontsize=10);fig.colorbar(scatter,ax=ax,fraction=.035,label=unit)
                figures.append(_save_figure(fig,output,case_id+'-he',FIGURE_TITLES['he_image'],
                    'Actual source H&E with verified registration, bounded thumbnail. Overlays are not H&E annotations or spatial DNA ground truth. '+
                    'Only measured paired with/without-image comparisons establish benefit; same-unit fixed spatial color ranges apply.'))
                figures[-1]['type']='he_image';sampling['histology']='actual_source_verified'
                sampling['family_states']['he_image']='rendered' if image_valid.any() and all(v=='rendered' for v in states.values()) else 'unavailable'
            else:
                sampling['histology']='absent_or_withheld';sampling['family_states']['he_image']='not_applicable'
        except (OSError,ValueError,KeyError) as exc:
            sampling['histology']='unavailable: '+redact(exc)[:600]
            sampling['family_states']['he_image']='render_failed'
            plt.close(fig)
    return figures,sampling,display


def _real_dna(case, case_id, output):
    source = case.get('aligned_cn_tsv')
    if not source:
        return [], 'No scored aligned patient-DNA table supplied; no DNA panel was invented.'
    path = Path(source)
    binding=case.get('aligned_cn_binding')
    if binding and (Path(binding['path']).resolve()!=path.resolve() or sha256(path)!=binding['sha256']):
        raise ValueError('Scored DNA display source changed')
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError('DNA profile exceeds renderer table bound')
    with path.open(encoding='utf-8', newline='') as stream:
        total = sum(1 for _ in csv.DictReader(stream, delimiter='\t'))
    if not total:
        raise ValueError('Empty scored DNA profile')
    chosen = _indices(total, 4000)
    selected = set(chosen.tolist())
    with path.open(encoding='utf-8', newline='') as stream:
        records = [row for index, row in enumerate(csv.DictReader(stream, delimiter='\t')) if index in selected]
    keys = [('GT_Score', 'Bulk DNA reference', 'Frozen evaluator GT_Score units'),
            ('Candidate_CN_Score', 'Current candidate', 'log2 relative RNA CNA'),
            ('CopyKAT_CN_Score', 'Fixed CopyKAT', 'native logFT-relative score (not log2)')]
    keys = [item for item in keys if item[0] in records[0]]
    if not keys:
        raise ValueError('No recognized scored genomic profile columns')
    plt = _plt()
    fig, plots = plt.subplots(len(keys), 1, figsize=(12, 2.6 * len(keys)), sharex=True, squeeze=False)
    fig.suptitle(str(case.get('id', case_id)), fontsize=11)
    plots = plots[:, 0]
    chromosomes = np.array([row['Chromosome'] for row in records])
    transitions = np.r_[0, np.flatnonzero(chromosomes[1:] != chromosomes[:-1]) + 1]
    for ax, (key, label, unit) in zip(plots, keys):
        values = [float(row[key]) if row.get(key, '').strip() else np.nan for row in records]
        ax.plot(chosen, values, lw=.8)
        ax.set_title(label + ' | ' + unit, fontsize=10)
        ax.set_ylabel('Score')
    plots[-1].set_xticks(chosen[transitions])
    plots[-1].set_xticklabels(chromosomes[transitions], fontsize=7, rotation=90, ha='center')
    plots[-1].set_xlabel(str(case.get('dna_axis_label', 'Chromosome (frozen 100-kb bin order; display may be subsampled)')))
    caption = ('Patient-level matched genomic profile only; DNA truth is provisional where declared by the source. '
               'Different score units have separate y axes. No spatial DNA truth or absolute RNA copy-number validation is implied.')
    figure = _save_figure(fig, output, case_id + '-dna', FIGURE_TITLES['bulk_dna'], caption + ' ' + str(case.get('dna_domain_description', '')))
    figure['type'] = 'bulk_dna'
    return [figure], None


def _metric_figure(cases, previous, output):
    plt = _plt()
    figures = []
    previous = {row['id']: row for row in previous}
    for offset in range(0, len(cases), 16):
        subset = cases[offset:offset + 16]
        fig, axes = plt.subplots(2, 2, figsize=(14, max(7, len(subset) * .4)), squeeze=False)
        for ax, metric in zip(axes.flat, METRICS):
            x = np.arange(len(subset))
            for method, delta, color, label in [('candidate', -.2, '#147D92', 'Current candidate'),
                                                ('CopyKAT', 0, '#D08328', 'Fixed CopyKAT'),
                                                ('incumbent', .2, '#8C62AA', 'Pre-round incumbent')]:
                if (method == 'candidate' and all(c['measurement_status'] == 'baseline_only_no_candidate' for c in subset)
                        or method == 'incumbent' and not previous):
                    continue
                values = []
                for case in subset:
                    source = previous.get(case['id'], {}).get('metrics', {}) if method == 'incumbent' else case['metrics']
                    value = source.get('candidate' if method == 'incumbent' else method, {}).get(metric)
                    values.append(float(value) if _finite(value) else np.nan)
                ax.scatter(values, x + delta, s=20, color=color, label=label)
            ax.set_yticks(x); ax.set_yticklabels([r['id'] for r in subset], fontsize=7)
            ax.set_title(metric + ' | full evaluator domain')
            ax.set_xlim((-1.02, 1.02) if metric == 'PCC' else (-.02, 1.02))
            ax.grid(axis='x', alpha=.2)
        axes.flat[0].legend(fontsize=7, loc='best')
        figures.append(_save_figure(fig, output, f'metrics-{offset // 16 + 1:03}', FIGURE_TITLES['accuracy'],
            'Missing/undefined measurements are omitted from points but retained in the table. Incumbent identity was fixed before the round; no retrospective best selection.'))
    for figure in figures: figure['type'] = 'accuracy'
    return figures


def _html_document(title, body):
    return ('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            '<title>' + html.escape(title) + '</title><style>body{font:15px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#172b3a}'
            'img{max-width:100%;height:auto}figure{margin:20px 0;border:1px solid #ddd;padding:12px}figcaption{color:#445;font-size:13px}'
            'table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:6px;text-align:left}pre{white-space:pre-wrap}'
            'details{border-top:1px solid #ddd;padding:12px 0}summary{cursor:pointer;font-weight:600}'
            '.notice{padding:14px;background:#f3f6f8}h2{margin-top:36px}</style></head><body>' + body + '</body></html>')



def _detail_case_indices(inputs, limit):
    """Select identities before looking at scores; retain every case's metrics."""
    if limit == 'contract':
        return selected_cases(inputs)
    if limit is None:
        return set(range(len(inputs)))
    if type(limit) is not int or limit < 0:
        raise ValueError('Detail case limit must be a nonnegative integer or None')
    if len(inputs) <= limit:
        return set(range(len(inputs)))
    real = [index for index, (kind, _) in enumerate(inputs) if kind == 'real']
    simulation = [index for index, (kind, _) in enumerate(inputs) if kind == 'simulation']
    real_budget = min(len(real), (limit + 1) // 2 if simulation else limit)
    simulation_budget = min(len(simulation), limit - real_budget)
    real_budget = min(len(real), limit - simulation_budget)
    chosen = set(real[int(i)] for i in _indices(len(real), real_budget)) if real_budget else set()
    # Evenly spread across family/scenario/reference groups, then fill with
    # additional seeds. Neither failures nor favorable metrics affect selection.
    groups = {}
    for index in simulation:
        case = inputs[index][1]
        key = (str(case.get('family', 'unknown')), str(case.get('scenario', 'unknown')),
               'inferred' if case.get('reference_free_observation') else str(case.get('reference_mode', 'supplied')))
        groups.setdefault(key, []).append(index)
    queues = [groups[key] for key in sorted(groups)]
    while simulation_budget and queues:
        for at in _indices(len(queues), min(simulation_budget, len(queues))):
            chosen.add(queues[int(at)].pop(0))
            simulation_budget -= 1
        queues = [queue for queue in queues if queue]
    return chosen


def _required_entry(case_id, family, status, reason=None, figures=(), *, selected=True):
    return {'case_id':case_id,'type':family,'title':FIGURE_TITLES[family], 'status':status,
            'reason':reason, 'figure_ids':[f['id'] for f in figures if f.get('type')==family],
            'required_for_selected_detail':selected}


def _coverage_figures(cases, output):
    figures=[];plt=_plt()
    keys=('full_coverage','domain_coverage','negative_rmse','negative_altered_fraction')
    for offset in range(0,len(cases),16):
        subset=cases[offset:offset+16]
        fig,axes=plt.subplots(2,2,figsize=(14,max(7,len(subset)*.4)),squeeze=False)
        for ax,key in zip(axes.flat,keys):
            values=[c['metrics'].get(key) if _finite(c['metrics'].get(key)) else np.nan for c in subset]
            ax.scatter(values,np.arange(len(subset)),s=20,color='#147D92')
            ax.set_yticks(np.arange(len(subset)));ax.set_yticklabels([c['id'] for c in subset],fontsize=7)
            ax.set_title(key+' | full evaluator domain');ax.grid(axis='x',alpha=.2)
            if key!='negative_rmse':ax.set_xlim(-.02,1.02)
        figure=_save_figure(fig,output,f'coverage-{offset//16+1:03}',FIGURE_TITLES['coverage_negative_controls'],
            'Exact measured callability/coverage and negative-control values where defined. Undefined values remain missing, never zero; all rows are retained in the manifest.')
        figure['type']='coverage_negative_controls';figures.append(figure)
    return figures


def _paired_figures(cases, output):
    groups={};duplicates=set()
    for case in cases:
        mode=case.get('paired_mode')
        if mode not in {'with_he','without_he'}:continue
        key=case.get('pair_id') or case['id'].replace('-with_he','').replace('-without_he','')
        group=groups.setdefault(key,{})
        if mode in group:duplicates.add(key)
        else:group[mode]=case
    figures=[];rows=[];required=[];plt=_plt()
    for index,(identity,arms) in enumerate(sorted(groups.items())):
        provenance={mode:{key:case.get(key) for key in ('id','patient_id','region_id','section_id','data_group','measurement_phase','pairing_domain_id','paired_inputs_verified','metric_domain_description')} for mode,case in arms.items()}
        domains={mode:case.get('pairing_domain_id') or case.get('metrics',{}).get('domain_sha256') for mode,case in arms.items()}
        row={'id':identity,'pairing_provenance':provenance,'pairing_domains':domains,
             'with_he':arms.get('with_he',{}).get('metrics',{}).get('candidate',{}),
             'without_he':arms.get('without_he',{}).get('metrics',{}).get('candidate',{})}
        shared=[key for key in METRICS if _finite(row['with_he'].get(key)) and _finite(row['without_he'].get(key))]
        a=arms.get('with_he',{});b=arms.get('without_he',{})
        same_identity=all(a.get(key)==b.get(key) for key in ('patient_id','region_id','section_id','data_group','measurement_phase'))
        a_description=a.get('metric_domain_description');b_description=b.get('metric_domain_description')
        descriptions_match=not (a_description and b_description and a_description!=b_description)
        domain_verified=(len(arms)==2 and bool(domains.get('with_he')) and domains.get('with_he')==domains.get('without_he')
            and a.get('paired_inputs_verified') is True and b.get('paired_inputs_verified') is True and same_identity and descriptions_match)
        row['shared_finite_metrics']=shared;row['pairing_domain_verified']=domain_verified
        row['paired_measurement_available']=bool(shared) and domain_verified and identity not in duplicates
        row['metric_domain_description']=a_description if domain_verified else None
        row['delta']={key:row['with_he'][key]-row['without_he'][key] if row['paired_measurement_available'] and key in shared else None for key in METRICS}
        reasons=[]
        if identity in duplicates:reasons.append('Duplicate measurement arm; no pair selected.')
        if len(arms)!=2:reasons.append('Both measured H&E arms are required.')
        if not shared:reasons.append('No shared finite comparable metric.')
        if not domain_verified:reasons.append('Matching evaluator-bound pairing domains, identities and phase were not verified.')
        row['unavailable_reason']=' '.join(reasons) or None
        rows.append(row)
        if not row['paired_measurement_available']:
            required.append(_required_entry(identity,'he_paired','unavailable',row['unavailable_reason']))
            continue
        fig,axes=plt.subplots(1,2,figsize=(12,4),squeeze=False)
        for arm,color in [('without_he','#147D92'),('with_he','#D08328')]:
            vals=[row[arm].get(key) if _finite(row[arm].get(key)) else np.nan for key in METRICS]
            axes[0,0].plot(range(len(METRICS)),vals,'o-',label=arm,color=color)
        axes[0,0].set_ylim(-1.02,1.02);axes[0,0].legend();axes[0,0].set_title('Actual paired candidate measurements')
        axes[0,1].axhline(0,color='#777',lw=.8)
        axes[0,1].scatter(range(len(METRICS)),[row['delta'][key] if row['delta'][key] is not None else np.nan for key in METRICS])
        axes[0,1].set_ylim(-2.02,2.02);axes[0,1].set_title('with H&E minus without H&E')
        for ax in axes.flat:ax.set_xticks(range(len(METRICS)));ax.set_xticklabels(METRICS,fontsize=8)
        fig.suptitle(identity)
        figure=_save_figure(fig,output,f'he-paired-{index:03}',FIGURE_TITLES['he_paired'],
            'Exact existing evaluator measurements with matching bound domains and paired inputs; visual differences alone do not establish H&E benefit. '
            'Only shared finite metrics have deltas; undefined measurements remain absent. '+str(row.get('metric_domain_description') or ''))
        figure['type']='he_paired';figures.append(figure)
        required.append(_required_entry(identity,'he_paired','rendered',figures=[figure]))
    if not groups:required.append(_required_entry('report','he_paired','not_applicable','No actual paired H&E measurements declared.'))
    return figures,rows,required


def _report_gallery(context, *, asset_prefix=''):
    sections=['<nav>'+ ' | '.join('<a href="#'+key+'">'+html.escape(title)+'</a>' for key,title in FIGURE_TITLES.items())+'</nav>']
    inventory=context.get('figure_inventory',[])
    for family,title in FIGURE_TITLES.items():
        sections.append('<section id="'+family+'"><h2>'+html.escape(title)+'</h2>')
        matches=[f for f in inventory if f.get('type')==family]
        for figure in matches:sections.append(_figure_html({**figure,'file':asset_prefix+figure['file']}))
        if not matches:sections.append('<p class="notice">No rendered figure in this family. See explicit availability below.</p>')
        statuses=[r for r in context.get('required_figures',[]) if r['type']==family and r['status']!='rendered']
        for entry in statuses:
            sections.append('<p class="notice">'+html.escape(entry['case_id'])+' — '+html.escape(entry['status'])+': '+html.escape(str(entry.get('reason') or 'See manifest'))+'</p>')
        sections.append('</section>')
    return ''.join(sections)


def render_round_report(output, *, candidate_id, simulation_rows=(), real_cases=(), feedback=None,
                        incumbent_id=None, incumbent_report=None, qualification_status='not_qualified',
                        search_merit=None, detail_case_limit='contract', parent_id=None, parent_partitions=None, wgd_partition_cases=()):
    """Render fixed evidence families; completeness is separate from science."""
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    if incumbent_id==candidate_id:raise ValueError('Pre-round incumbent cannot be the current candidate')
    previous=[];previous_directory=None
    if incumbent_report:
        previous_path=Path(incumbent_report['manifest'] if isinstance(incumbent_report,dict) else incumbent_report)
        if isinstance(incumbent_report,dict) and incumbent_report.get('manifest_sha256') and sha256(previous_path)!=incumbent_report['manifest_sha256']:
            raise ValueError('Incumbent report integrity failure')
        previous_meta=json.loads(previous_path.read_text(encoding='utf-8'))
        if previous_meta['candidate_id']!=incumbent_id:raise ValueError('Incumbent report identity does not match frozen pre-round incumbent')
        previous=previous_meta['cases'];previous_directory=previous_path.resolve().parent
    previous_by_id={r['id']:r for r in previous}
    cases=[];all_figures=[];required=[]
    inputs=[('simulation',row) for row in simulation_rows]+[('real',row) for row in real_cases]
    detailed_indices=_detail_case_indices(inputs,detail_case_limit)
    contract_indices=selected_cases(inputs)
    for ordinal,(kind,original) in enumerate(inputs):
        case=dict(original);identity=case_key(case);case_id=f'{ordinal:03}-{_slug(identity)}'
        record={'id':identity,'kind':kind,'metrics':_metrics_table(case.get('metrics',case)),
            'figures':[],'warnings':[],'detail_selected':ordinal in detailed_indices,'detail_required':ordinal in contract_indices,
            'measurement_status':case.get('status','failed' if case.get('failure') else 'measured'),
            'truth_scope':'simulated spot/gene signal' if kind=='simulation' else 'patient-level bulk DNA only; source-specific reference limitations apply'}
        for key in ('patient_id','region_id','section_id','data_group','paired_mode','pair_id','metric_domain_description','dna_domain_description','profile_metrics','metrics_only','measurement_phase','pairing_domain_id','paired_inputs_verified'):
            if key in case:record[key]=case[key]
        if case.get('description'):record['description']=str(case['description'])[:4000]
        if kind=='simulation':
            record.update(seed=case.get('seed','unknown'),family=str(case.get('family','unknown')),scenario=str(case.get('scenario','unknown')),reference_mode=reference_mode(case))
        if case.get('failure'):record['warnings'].append(str(case['failure'])[:2000])
        family_states={}
        if ordinal not in detailed_indices:
            record['display_sampling']={'scope':'Detailed figures omitted by declared identity coverage policy; all metrics and raw evidence retained'}
        elif kind=='real' and case.get('patient_aggregate') is True:
            record['display_sampling']={'scope':'patient aggregate only; no spatial truth or artificial aggregate spot map'}
            family_states.update(cna_heatmap='not_applicable',spatial='not_applicable',he_image='not_applicable')
        else:
            try:
                figures,sampling,display=_case_matrices(case,case_id,kind,output,previous=previous_by_id.get(identity),previous_directory=previous_directory)
                record['figures'].extend(figures);record['display_sampling']=sampling
                family_states.update(sampling['family_states'])
                if display:record['candidate_display']=display
            except (OSError,ValueError,KeyError,zipfile.BadZipFile) as exc:
                record['warnings'].append('Prediction/spatial figure unavailable: '+redact(exc)[:1000])
                family_states.update(cna_heatmap='render_failed',spatial='render_failed',he_image='render_failed' if kind=='real' else 'not_applicable')
        if kind=='real' and case.get('metrics_only'):
            family_states['bulk_dna']='not_applicable'
        elif kind=='real' and ordinal in detailed_indices:
            try:
                figures,warning=_real_dna(case,case_id,output)
                record['figures'].extend(figures)
                family_states['bulk_dna']='rendered' if figures else 'unavailable'
                if warning:record['warnings'].append(warning)
            except (OSError,ValueError,KeyError) as exc:
                family_states['bulk_dna']='render_failed';record['warnings'].append('Patient DNA figure unavailable: '+redact(exc)[:1000])
        elif kind=='simulation':family_states['bulk_dna']='not_applicable'
        for family in ('cna_heatmap','spatial','bulk_dna','he_image'):
            selected=ordinal in detailed_indices
            state=family_states.get(family,'unavailable')
            reason=None
            if not selected:reason='Not selected by fixed detail coverage policy; full metrics retained.'
            elif state=='not_applicable':reason='No such modality/domain for this case; patient aggregates have no artificial spot map.'
            elif state!='rendered':reason='Required source/panel unavailable or render failed; see case availability and diagnostics.'
            required.append(_required_entry(identity,family,state,reason,record['figures'],selected=selected or ordinal in contract_indices))
        cases.append(record);all_figures.extend(record['figures'])
    from .subclone_partition import render_cases
    partition_inputs = inputs + list(wgd_partition_cases)
    detail_ids = {case_key(inputs[i][1]) for i in detailed_indices}
    if detail_case_limit == 'contract':
        detail_ids = None
    elif detail_case_limit is None:
        detail_ids.update(case_key(case) for _,case in wgd_partition_cases)
    partitions = render_cases(output, partition_inputs, parent_partitions, candidate_id=candidate_id,
                              parent_id=parent_id, selected_ids=detail_ids)
    by_case = {(case['kind'],case['id']):case for case in cases}
    wgd_case_records = []
    for partition in partitions['cases']:
        owner = by_case.get((partition['kind'],partition['id']))
        if owner is not None:
            owner['figures'].extend(partition['figures'])
        elif partition['kind'] == 'wgd':
            wgd_case_records.append(partition)
    all_figures.extend(partitions['figure_inventory'])
    required.extend(partitions['required_figures'])
    def global_family(family, make):
        try:
            figures=make()
            required.append(_required_entry('all-cases',family,'rendered' if figures else 'unavailable',None if figures else 'No measured case rows available.',figures))
            return figures
        except (OSError,ValueError,KeyError) as exc:
            required.append(_required_entry('all-cases',family,'render_failed','Renderer failed: '+type(exc).__name__))
            _plt().close('all')
            return []
    metric_figures=global_family('accuracy',lambda:_metric_figure(cases,previous,output))
    coverage_figures=global_family('coverage_negative_controls',lambda:_coverage_figures(cases,output))
    try:
        paired_figures,paired_rows,paired_required=_paired_figures(cases,output)
    except (OSError,ValueError,KeyError) as exc:
        paired_figures=[];paired_rows=[]
        paired_required=[_required_entry('all-cases','he_paired','render_failed','Renderer failed: '+type(exc).__name__)]
        _plt().close('all')
    all_figures.extend(metric_figures+coverage_figures+paired_figures);required.extend(paired_required)
    limits=['Bulk DNA provides no per-spot CNA truth; public benchmark selection data are not independent validation.',
        'Relative RNA log2 signal does not by itself validate absolute copy number; CopyKAT native scores have different units.',
        'Pre-round incumbent is fixed before measurement; search ranking and presentation completeness never substitute for scientific qualification.',
        'Deterministic figures survive model interpretation failures. Undefined measurements are not zero.']
    from collections import Counter
    completeness='incomplete' if any(r['required_for_selected_detail'] and r['status'] in {'unavailable','render_failed'} for r in required) else 'complete'
    measured={'simulation':[{key:c[key] for key in ('id','family','scenario','seed','reference_mode','metrics','measurement_status') if key in c} for c in cases if c['kind']=='simulation'],
        'real':[{k:c[k] for k in ('id','patient_id','data_group','paired_mode','metric_domain_description','dna_domain_description','profile_metrics','metrics','measurement_status','measurement_phase') if k in c} for c in cases if c['kind']=='real'],
        'paired_he':paired_rows,
        'coverage_and_negative_controls':{'rows':[{'id':c['id'],**{k:v for k,v in c['metrics'].items() if k not in ('candidate','CopyKAT')}} for c in cases],
            'gate_checks':{k:v for k,v in (feedback or {}).get('gates',{}).get('checks',{}).items() if any(w in k.lower() for w in ('coverage','negative','callab'))}}}
    coverage=coverage_summary(cases)
    if detail_case_limit != 'contract':
        coverage['detail_selection']='Explicit detail override '+str(detail_case_limit)+'; selected identities are recorded. Default contract coverage remains required for completeness; all metric rows retained.'
    context={'schema_version':2,'figure_contract_version':CONTRACT_VERSION,'candidate_id':candidate_id,
        'parent_id':parent_id,'pre_round_incumbent_id':incumbent_id,'qualification_status':qualification_status,'search_merit':search_merit,
        'visualization_status':completeness,'cases':cases+wgd_case_records,'metric_figures':metric_figures,
        'figure_inventory':all_figures,'required_figures':required,
        'required_figure_status_counts':dict(Counter(r['status'] for r in required)),
        'coverage_summary':coverage,'measured_summary':measured,'limitations':limits,
        'gates':(feedback or {}).get('gates',{}).get('checks',{}),'style_policy':STYLE,
        'narrative_sections':list(NARRATIVE_SECTIONS),
        'render_policy':{'detail_case_limit':detail_case_limit,'detailed_cases':len(detailed_indices),
            'all_case_metrics_preserved':True,'selection':'identity/group order only, independent of scores',
            'detail_status':'full' if len(detailed_indices)==len(inputs) else 'sampled',
            'full_detail_option':'render_round_report(detail_case_limit=None)'}}
    write_json(output/'manifest.json',context)
    sections=['<h1>Round results: '+html.escape(str(candidate_id))+'</h1>',
        '<p class="notice">Pre-round incumbent: '+html.escape(str(incumbent_id or 'none (seed)'))+
        ' · Qualification: '+html.escape(str(qualification_status))+' · Visualization: '+completeness+
        ' · Fixed search merit (ranking only): '+html.escape(str(search_merit))+'</p>',
        '<ul>'+''.join('<li>'+html.escape(item)+'</li>' for item in limits)+'</ul>',
        '<p>'+html.escape(context['coverage_summary']['detail_selection'])+'</p>',_report_gallery(context),'<h2>All measured case rows</h2>']
    for case in cases:
        sections.append('<details><summary>'+html.escape(case['id'])+' · '+case['kind']+'</summary><p>'+html.escape(case['truth_scope'])+'</p>')
        if case.get('description'):sections.append('<p>'+html.escape(case['description'])+'</p>')
        if case['measurement_status']=='baseline_only_no_candidate':sections.append('<p>Frozen CopyKAT baseline only. No new algorithm was executed.</p>')
        if case.get('measurement_phase'):sections.append('<p>Measurement phase: '+html.escape(str(case['measurement_phase']))+'</p>')
        if case.get('metric_domain_description'):sections.append('<p>'+html.escape(case['metric_domain_description'])+'</p>')
        if case.get('profile_metrics'):
            sections.append('<p>Separate genomic-profile domain measurements: '+html.escape(json.dumps(case['profile_metrics']))+'</p>')
        sections.append('<table><tr><th>Method</th>'+''.join('<th>'+k+'</th>' for k in METRICS)+'</tr>')
        for method in ('candidate','CopyKAT','incumbent'):
            if method=='candidate' and case['measurement_status']=='baseline_only_no_candidate':continue
            values=previous_by_id.get(case['id'],{}).get('metrics',{}).get('candidate') if method=='incumbent' else case['metrics'].get(method)
            if values is None:continue
            sections.append('<tr><td>'+method+'</td>'+''.join('<td>'+(f'{values[k]:.6g}' if _finite(values.get(k)) else 'undefined / unavailable')+'</td>' for k in METRICS)+'</tr>')
        sections.append('</table><p>Evaluation coverage and denominators: '+html.escape(json.dumps({k:v for k,v in case['metrics'].items() if k not in ('candidate','CopyKAT')}))+'</p>')
        sections.extend('<p class="notice">'+html.escape(w)+'</p>' for w in case['warnings']);sections.append('</details>')
    if not cases:sections.append('<p>No measured case outputs are available. No predictions or truth were fabricated.</p>')
    (output/'index.html').write_text(_html_document('Bioalgo round '+str(candidate_id),''.join(sections)),encoding='utf-8')
    initial_files=_report_initial_files(_worker_report_context(context))
    return {'status':'completed','visualization_status':completeness,'figure_contract_version':CONTRACT_VERSION,
        'candidate_id':candidate_id,'index_html':str(output/'index.html'),'manifest':str(output/'manifest.json'),
        'manifest_sha256':sha256(output/'manifest.json'),'figures':len(all_figures),'case_count':len(context['cases']),
        'worker_initial_files':initial_files}


def _figure_html(figure):
    return ('<figure id="' + html.escape(figure['id'], quote=True) + '"><h3>' + html.escape(figure['title']) +
            '</h3><img loading="lazy" decoding="async" src="' + html.escape(figure['file'], quote=True) + '" alt="' + html.escape(figure['title'], quote=True) +
            '"><figcaption>' + html.escape(figure['caption']) + '</figcaption></figure>')


def _worker_report_context(context):
    """Lossless numeric/status ledgers, with no repeated private/path diagnostics.

    Full manifest presentation data remain immutable. Detail summaries reference
    each metric row exactly once; trimming prose never drops measured accuracy.
    """
    measured=dict(context.get('measured_summary',{}))
    measured['simulation']=[{key:case[key] for key in ('id','family','scenario','seed','reference_mode','metrics','measurement_status') if key in case}
        for case in context.get('cases',[]) if case.get('kind')=='simulation']
    if 'real' not in measured:
        measured['real']=[{key:case[key] for key in ('id','patient_id','data_group','paired_mode','metric_domain_description','dna_domain_description','profile_metrics','metrics','measurement_status','measurement_phase') if key in case}
            for case in context.get('cases',[]) if case.get('kind')=='real']
    coverage=dict(measured.get('coverage_and_negative_controls',{}))
    coverage.pop('rows',None)
    coverage.update(metric_sources=['/measured_summary/simulation/*/metrics','/measured_summary/real/*/metrics'],
        scope='Every coverage, callability and negative-control value is stored with its complete accuracy row; undefined values remain null.')
    measured['coverage_and_negative_controls']=coverage
    metric_refs={(kind,row['id']):f'/measured_summary/{kind}/{index}/metrics'
        for kind in ('simulation','real') for index,row in enumerate(measured.get(kind,[]))}
    cases=[]
    for case in context.get('cases',[]):
        sampling={key:value for key,value in case.get('display_sampling',{}).items() if key not in {'panel_diagnostics','color_scales','selection'}}
        if str(sampling.get('histology','')).startswith('unavailable:'):sampling['histology']='unavailable; local diagnostic withheld'
        cases.append({key:case[key] for key in ('id','kind','measurement_status','truth_scope','family','scenario','seed','reference_mode','detail_selected','patient_id','data_group','paired_mode','pair_id','measurement_phase','pairing_domain_id','paired_inputs_verified') if key in case} | {
            'metric_ref':metric_refs.get((case['kind'],case['id'])), 'figure_ids':[figure['id'] for figure in case.get('figures',[])],
            'description':case.get('description'),'display_sampling':sampling,'unavailable_artifact_count':len(case.get('warnings',[]))})
    required=context.get('required_figures',[])
    identities=sorted({row['case_id'] for row in required});identity_index={value:index for index,value in enumerate(identities)}
    types=list(FIGURE_TITLES)
    types.extend(sorted({row['type'] for row in required}-set(types)))
    type_index={value:index for index,value in enumerate(types)}
    statuses=['rendered','unavailable','not_applicable','render_failed'];status_index={value:index for index,value in enumerate(statuses)}
    status_ledger={'columns':['case_index','type_index','status_index','required_for_selected_detail'],
        'case_ids':identities,'types':types,'statuses':statuses,
        'rows':[[identity_index[row['case_id']],type_index[row['type']],status_index[row['status']],row['required_for_selected_detail']] for row in required]}
    result={key:value for key,value in context.items() if key not in {'cases','measured_summary','required_figures','figure_inventory','metric_figures'}}
    from .visualization_narrative import NARRATIVE_CONTRACT_VERSION
    result['narrative_contract_version'] = NARRATIVE_CONTRACT_VERSION
    result.update(cases=cases,measured_summary=measured,required_figure_status_ledger=status_ledger,
        figure_inventory=[{key:figure[key] for key in ('id','type')} for figure in context.get('figure_inventory',[])],
        figure_titles=FIGURE_TITLES,metric_figure_ids=[figure['id'] for figure in context.get('metric_figures',[])])
    return result


def _bounded_interpretation_context(context, limit=240000):
    """Keep all real cases; round-robin simulation families/scenarios/modalities.

    Normal 132-case campaigns fit after redundant captions/file hashes are
    removed. This fallback cannot silently select only the first family or hide
    real data when unusually verbose context exceeds a single bounded file.
    """
    from collections import defaultdict, deque
    # Full accuracy is independent of which detailed cases fit the reading packet.
    context = dict(context)
    measured = dict(context.get('measured_summary', {}))
    measured.setdefault('simulation', [{key:case[key] for key in ('id','family','scenario','seed','reference_mode','metrics','measurement_status') if key in case}
        for case in context.get('cases', []) if case.get('kind') == 'simulation'])
    context['measured_summary'] = measured
    dump = lambda value: json.dumps(jsonable(value), ensure_ascii=True, separators=(',',':'), allow_nan=False)
    packet = dump(context)
    if len(packet.encode('utf-8')) <= limit:
        return packet
    cases = context['cases']
    selected = [i for i, case in enumerate(cases) if case['kind'] == 'real']
    groups = defaultdict(deque)
    for index, case in enumerate(cases):
        if case['kind'] != 'real':
            groups[(case.get('family'), case.get('scenario'), case.get('reference_mode'))].append(index)
    notice = {'n_cases_total': len(cases),
              'interpretation_subset_notice': 'Bounded balanced simulation subset with all real case summaries; full HTML/manifest retain every case.'}
    def document(indices):
        return {**context, **notice, 'n_cases_included': len(indices), 'cases': [cases[i] for i in sorted(indices)]}
    packet = dump(document(selected))
    if len(packet.encode('utf-8')) > limit:
        raise ValueError('Real-case interpretation summaries alone exceed bounded role context')
    active = deque(groups[key] for key in sorted(groups, key=lambda key: (str(key[1]), str(key[0]), str(key[2]))))
    while active:
        group = active.popleft()
        index = group.popleft()
        trial = dump(document(selected + [index]))
        if len(trial.encode('utf-8')) <= limit:
            selected.append(index); packet = trial
        if group:
            active.append(group)
    return packet


def attach_visualization_interpretation(report, output, *, text=None, status='completed', reason=None):
    """Embed immutable evidence images directly without changing sealed assets."""
    output=Path(output).resolve();source=Path(report['index_html']).resolve()
    if output==source.parent or output.is_relative_to(source.parent):raise ValueError('Interpretation must be outside the immutable render directory')
    manifest=Path(report['manifest']).resolve()
    if manifest.parent!=source.parent or sha256(manifest)!=report['manifest_sha256']:
        raise ValueError('Render manifest integrity failure')
    context=json.loads(manifest.read_text(encoding='utf-8'))
    inventory=context.get('figure_inventory',context.get('metric_figures',[])+[f for c in context.get('cases',[]) for f in c.get('figures',[])])
    for figure in inventory:
        path=(source.parent/figure['file']).resolve()
        if not path.is_relative_to(source.parent) or sha256(path)!=figure['sha256']:
            raise ValueError('Render image integrity failure')
    output.mkdir(parents=True,exist_ok=False)
    narrative=text if isinstance(text,str) and text.strip() else 'Model interpretation unavailable. The deterministic figures and measured metric tables remain available.'
    (output/'visualization.md').write_text(narrative,encoding='utf-8')
    import os
    relative=Path(os.path.relpath(source,output)).as_posix()
    prefix=Path(os.path.relpath(source.parent,output)).as_posix()+'/'
    body=('<h1>Visualization interpretation</h1><p><a href="'+html.escape(relative,quote=True)+'">Open measured figures and full metric tables</a></p>'
        '<p class="notice">Model-authored interpretation; does not modify metrics or qualification. Visualization status: '+html.escape(context.get('visualization_status','legacy_unchecked'))+'</p>'
        '<pre>'+html.escape(narrative)+'</pre>'+_report_gallery({**context,'figure_inventory':inventory},asset_prefix=prefix))
    (output/'index.html').write_text(_html_document('Visualization interpretation',body),encoding='utf-8')
    result={'status':status,'visualization_status':context.get('visualization_status','legacy_unchecked'),
        'index_html':str(output/'index.html'),'figures_index':str(source),'embedded_figures':len(inventory),
        'render_manifest_sha256':report['manifest_sha256'],'reason':reason}
    write_json(output/'manifest.json',result);return result


def _report_initial_files(context):
    """Preserve every metric/case in hash-bound pages under the file ceiling."""
    from .feedback_paging import feedback_initial_files
    files=feedback_initial_files(context,name='evidence/report_context.json',
        page_paths=(('cases',),('measured_summary','simulation'),('measured_summary','real')))
    files['report_context.json']=files.pop('evidence/report_context.json')
    return files


def restore_report_context(files):
    """Restore immutable source facts for host validation, never model writes."""
    import re
    from .feedback_paging import restore_feedback
    if 'report_context.json' not in files or any(name!='report_context.json' and
            not re.fullmatch(r'evidence/report_context\.part-\d{5}\.json',name) for name in files):
        raise ValueError('Visualization agent requires only read-only report_context.json and bound evidence pages')
    source=dict(files);source['evidence/report_context.json']=source.pop('report_context.json')
    result=restore_feedback(source,name='evidence/report_context.json')
    if not isinstance(result,dict):raise ValueError('Report context must be an object')
    return result
