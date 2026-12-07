"""Evaluator-side spatial clone partitions from saved predictions and simulation truth."""
from collections import Counter
from hashlib import sha256 as bytes_hash
from pathlib import Path
import colorsys
import json
import re
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment

from .artifact_storage import array_archive_paths
from .util import sha256
from .visualization_contract import case_key, selected_cases

TITLE = 'Spatial subclone partitions'
ROLES = ('ground_truth', 'candidate', 'parent')
NAMES = ('Ground truth', 'Candidate', 'Parent')
MIXED, NORMAL, UNASSIGNED = -3, -2, -1
ABSENT = {MIXED: 'mixed', NORMAL: 'normal', UNASSIGNED: 'unassigned'}
GREYS = {MIXED: '#dbb68c', NORMAL: '#989fa9', UNASSIGNED: '#d1d5db'}
ERRORS = (ValueError, KeyError, OSError, zipfile.BadZipFile, TypeError)


def wgd_inputs(result):
    result = result or {}
    applications = {r['case_id']: r['application'] for r in result.get('results', [])}
    return [('wgd', dict(case, id='wgd-'+case['id'], application=applications.get(case['id'], {})))
            for case in result.get('panel', {}).get('cases', [])
            if case.get('stratum') == 'distributional']


def build_inputs(batch, real_cases, real, wgd):
    rows = list((batch or {}).get('rows', [])) + [
        dict(row, id='reference-free-'+str(row.get('id', i)),
             observation_manifest=row['reference_free_observation'])
        for i, row in enumerate((real or {}).get('reference_capability', {}).get('rows', []))]
    return [('simulation', row) for row in rows] + [('real', row) for row in real_cases] + wgd_inputs(wgd)


def sources(cases):
    """Small evaluator-only source index for future comparisons with the actual code parent."""
    result = {}
    for kind, case in cases:
        app = case.get('application') or {}
        prediction = case.get('prediction') or app.get('prediction')
        observation = case.get('observation_manifest')
        if prediction and observation:
            try:
                binding = {'prediction': str(prediction), 'observation_sha256': sha256(observation),
                           'prediction_manifest_sha256': case.get('prediction_manifest_sha256') or sha256(prediction)}
            except OSError:
                continue
            result[(kind, case_key(case))] = binding
    return result


def parent_outputs(parent_id, records, source_index):
    record = next((r for r in records if r['id'] == parent_id), None)
    return source_index.get((parent_id, record['code']['sha256']), {}) if record else {}


def _axis(path, name):
    from .round_visualization import _small_array
    return _small_array(path, name)


def _members(path):
    with zipfile.ZipFile(path) as archive:
        return {name[:-4] for name in archive.namelist() if name.endswith('.npy')}


def _align(ids, values, target):
    ids = np.asarray(ids).astype(str)
    if ids.ndim != 1 or len(set(ids)) != len(ids) or values.shape != ids.shape:
        raise ValueError('Invalid or duplicate spot IDs in label source')
    lookup = dict(zip(ids, values))
    if set(lookup) != set(target):
        raise ValueError('Label and observation spot domains differ')
    return np.array([lookup[s] for s in target], dtype=np.int64)


def _prediction(path, target, digest, expected=None):
    if not path:
        raise ValueError('No measured prediction on this input')
    if expected and expected != sha256(path):
        raise ValueError('Prediction manifest binding differs')
    meta, archive, axes = array_archive_paths(path)
    if meta.get('observation_manifest_sha256') != digest:
        raise ValueError('Prediction was measured on a different observation')
    if 'clone_labels' not in _members(archive) or 'clone_labels' in (meta.get('unsupported_fields') or []):
        raise ValueError('No spot-level clone assignments in this prediction')
    values = _axis(archive, 'clone_labels')
    if values.dtype.kind not in 'iu' or (values < -1).any():
        raise ValueError('Invalid candidate clone labels')
    return _align(_axis(axes or archive, 'spot_ids'), values, target)


def _observed_membership(binding):
    """Verify and compare observed spot assignments independent of row and clone naming."""
    from .clone_split_probe import partition_signature

    path = binding['prediction']
    if sha256(path) != binding['prediction_manifest_sha256']:
        raise ValueError('Prediction manifest changed')
    meta, arrays, axes = array_archive_paths(path)
    if meta.get('observation_manifest_sha256') != binding['observation_sha256']:
        raise ValueError('Prediction uses another observation')
    if 'clone_labels' in (meta.get('unsupported_fields') or []) or 'clone_labels' not in _members(arrays):
        raise ValueError('Missing clone assignments')
    ids = _axis(axes or arrays, 'spot_ids').astype(str)
    labels = _axis(arrays, 'clone_labels')
    if labels.dtype.kind not in 'iu' or (labels < -1).any():
        raise ValueError('Invalid clone labels')
    ordered = sorted(ids.tolist())
    aligned = _align(ids, labels, ordered)
    return ordered, partition_signature(aligned)['partition_sha256']


def membership_comparison(parent, candidate):
    """Check the parent lane's readout-only experiment on saved development outputs."""
    domains = {}
    for key in sorted(parent.keys() | candidate.keys()):
        scope, _ = key
        counts = domains.setdefault(scope, {'cases': 0, 'unchanged': 0, 'changed': 0, 'unpaired': 0})
        counts['cases'] += 1
        before, after = parent.get(key), candidate.get(key)
        if not before or not after or before.get('observation_sha256') != after.get('observation_sha256'):
            counts['unpaired'] += 1
            continue
        try:
            parent_axis, parent_labels = _observed_membership(before)
            current_axis, current_labels = _observed_membership(after)
            if parent_axis != current_axis:
                raise ValueError('Different spot domains')
        except ERRORS:
            counts['unpaired'] += 1
            continue
        counts['unchanged' if current_labels == parent_labels else 'changed'] += 1
    return {'scope': 'Observed development predictions only, ignoring permutations of clone IDs; '
                     'unavailable pairs provide no evidence of frozen membership.',
            'domains': domains, 'used_for_acceptance': False}


def _truth(case, kind, target, observation):
    if kind not in ('simulation', 'wgd') or not case.get('truth_manifest'):
        raise ValueError('No spot-level clone ground truth')
    manifest = case['truth_manifest']
    expected = case.get('truth_manifest_sha256') or case.get('truth_sha256')
    if expected and sha256(manifest) != expected:
        raise ValueError('Simulation truth binding differs')
    meta, archive, _ = array_archive_paths(manifest)
    if meta.get('origin') != 'simulation' or meta.get('observation_id') != observation.get('id'):
        raise ValueError('Simulation truth does not match observation')
    clone = _axis(archive, 'clone_labels')
    pure = _axis(archive, 'pure_mask')
    if clone.dtype.kind not in 'iu' or pure.dtype.kind != 'b' or pure.shape != clone.shape:
        raise ValueError('Invalid simulation clone or purity labels')
    values = np.where(pure, np.where(clone == 0, NORMAL, clone), MIXED)
    return _align(_axis(archive, 'spot_ids'), values, target)


def _display_ids(panel, valid):
    """One-to-one maximum-overlap colors are for display, never a qualification match."""
    mappings, reference, next_color = {}, None, 0
    for role in ROLES:
        if role not in panel:
            continue
        arr = panel[role]
        labels = sorted(int(v) for v in np.unique(arr[valid]) if v >= 0)
        mapping = {}
        if reference and labels:
            ref, existing = reference
            both = valid & (arr >= 0) & (ref >= 0)
            counts = Counter(zip(arr[both].tolist(), ref[both].tolist()))
            overlap = np.array([[counts[a, b] for b in existing] for a in labels])
            for i, j in zip(*linear_sum_assignment(-overlap)):
                if overlap[i, j] > 0:
                    mapping[labels[i]] = existing[list(existing)[j]]
        for label in labels:
            if label not in mapping:
                mapping[label] = next_color
                next_color += 1
        if reference is None and mapping:
            reference = arr, mapping
        mappings[role] = mapping
    return mappings


def _map_positions(xy, sections, valid):
    placed = np.array(xy, dtype=float)
    centers = []
    offset = 0.
    groups = sorted(set(sections[valid]))
    gap = max((float(np.ptp(xy[valid & (sections == s), 0])) for s in groups), default=1.) * .12 + 1e-6
    for s in groups:
        idx = valid & (sections == s)
        sub = xy[idx] - np.min(xy[idx], axis=0)
        width = float(np.ptp(sub[:, 0]))
        placed[idx] = sub + [offset, 0.]
        centers.append((offset+width/2, str(s)))
        offset += width + gap
    return placed, centers


def _color(i):
    return colorsys.hsv_to_rgb((.59+i*.61803398875) % 1, .72, .79)


def render_case(output, kind, case, parent, *, candidate_id, parent_id):
    from .round_visualization import _plt, _save_figure
    identity = case_key(case)
    obs = case['observation_manifest']
    meta, archive, _ = array_archive_paths(obs)
    digest = sha256(obs)
    ids = _axis(archive, 'spot_ids').astype(str)
    if ids.ndim != 1 or len(set(ids)) != len(ids):
        raise ValueError('Observation spot IDs must be unique')
    fields = _members(archive)
    xy = _axis(archive, 'coordinates')
    if xy.shape != (len(ids), 2):
        raise ValueError('Missing spatial coordinates')
    valid = np.isfinite(xy).all(axis=1)
    if 'spatial_valid_mask' in fields:
        mask = _axis(archive, 'spatial_valid_mask')
        if mask.shape != valid.shape or mask.dtype.kind != 'b':
            raise ValueError('Invalid spatial mask')
        valid &= mask
    elif meta.get('source_quality_policy') == 'rna_only_spatial_unverified':
        valid[:] = False
    if not valid.any():
        raise ValueError('No verified spatial coordinates')
    sections = _axis(archive, 'section_ids') if 'section_ids' in fields else np.repeat('1', len(ids))
    if sections.shape != ids.shape:
        raise ValueError('Invalid section axis')
    xy, centers = _map_positions(xy, sections, valid)
    app = case.get('application') or {}
    def parent_labels():
        if not parent_id:
            raise ValueError('No parent code for this candidate')
        if not parent or parent.get('observation_sha256') != digest:
            raise ValueError('Parent code has no measured output on this input')
        return _prediction(parent['prediction'], ids, digest, parent.get('prediction_manifest_sha256'))
    loaders = (lambda: _truth(case, kind, ids, meta),
               lambda: _prediction(case.get('prediction') or app.get('prediction'), ids, digest,
                                   case.get('prediction_manifest_sha256')), parent_labels)
    panel, reasons = {}, {}
    for role, load in zip(ROLES, loaders):
        try:
            panel[role] = load()
        except ERRORS as exc:
            reasons[role] = str(exc) if type(exc) is ValueError else 'Label source unavailable'
    if not panel:
        raise ValueError('No spot-level partition available')
    mappings = _display_ids(panel, valid)
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.8), sharex=True, sharey=True)
    fig.suptitle(str(identity), fontsize=11)
    from matplotlib.lines import Line2D
    for ax, role, title in zip(axes.flat, ROLES, NAMES):
        if role == 'candidate':
            title += ' · '+str(candidate_id)
        if role == 'parent' and parent_id:
            title += ' · '+str(parent_id)
        ax.set_title(title, fontsize=10)
        ax.set_aspect('equal', adjustable='box')
        ax.tick_params(left=False, bottom=False, labelbottom=False, labelleft=False)
        if role not in panel:
            ax.text(.5, .5, reasons[role], transform=ax.transAxes, ha='center', va='center',
                    wrap=True, fontsize=8, color='#525863')
            continue
        arr = panel[role]
        colors = {label: _color(color) for label, color in mappings[role].items()}
        handles = []
        for label in sorted(np.unique(arr[valid])):
            mask = valid & (arr == label)
            color = GREYS[int(label)] if label < 0 else colors[int(label)]
            ax.scatter(xy[mask, 0], xy[mask, 1], c=[color], s=10 if len(ids)<800 else 3, linewidths=0)
            name = ABSENT[int(label)] if label < 0 else str(label)
            handles.append(Line2D([], [], linestyle='', marker='o', markersize=5, color=color, label=name))
        if len(handles) <= 12:
            ax.legend(handles=handles, ncol=min(len(handles), 5), fontsize=7, loc='upper center',
                      bbox_to_anchor=(.5, -.085), frameon=False, borderaxespad=0)
        ax.set_xlabel(f'{int(valid.sum())} plotted spots · {len(colors)} clone labels',
                      fontsize=8, labelpad=4)
        if len(centers)>1:
            # Section identifiers sit inside the top margin; counts and legend each have a line below.
            ax.margins(y=.15)
            for i, (x, _) in enumerate(centers):
                ax.text(x, .98, f'S{i+1}', transform=ax.get_xaxis_transform(), ha='center',
                        va='top', fontsize=7, color='#394350')
    tag = re.sub(r'[^A-Za-z0-9_-]', '-', identity)[:80]
    stem = f'clones-{tag}-'+bytes_hash((kind+'|'+identity).encode()).hexdigest()[:10]
    caption = ('Same spot IDs and coordinates across panels. Sections are translated side by side. '
               'Numbers are source clone labels. Colors are aligned by maximum shared membership for display only. '
               'Normal and mixed simulation spots and unassigned predictions have separate neutral colors. '
               'Simulation lineage labels can include lineages without distinguishable CNA events.')
    try:
        figure = _save_figure(fig, output, stem, TITLE, caption)
    finally:
        plt.close(fig)
    figure.update(type='subclone_partition', case_id=identity, candidate_id=candidate_id, parent_id=parent_id,
                  panel_states={r:'rendered' if r in panel else 'unavailable' for r in ROLES},
                  panel_reasons=reasons, observation_sha256=digest, spot_count=len(ids),
                  plotted_spots=int(valid.sum()), sections=[s for _, s in centers],
                  color_alignment={r:{str(label):color for label,color in m.items()} for r,m in mappings.items()})
    return figure


def render_cases(output_dir, candidates, parent_cases, *, candidate_id, parent_id, selected_ids=None):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if isinstance(parent_cases, dict):
        parent_sources = parent_cases
    else:
        parent_sources = sources(parent_cases or [])
    cases, inventory, required = [], [], []
    normal = [(k,c) for k,c in candidates if k != 'wgd']
    selected = {(normal[i][0],case_key(normal[i][1])) for i in selected_cases(normal)}
    # The first fixed-seed world per simulator family and reference condition.
    by_mode = {}
    for k,c in sorted(((k,c) for k,c in candidates if k == 'wgd'), key=lambda item:case_key(item[1])):
        by_mode.setdefault((c.get('family'),c.get('reference_mode')),case_key(c))
    selected |= {('wgd',i) for i in by_mode.values()}
    for kind, case in candidates:
        identity = case_key(case)
        if ((selected_ids is None and (kind,identity) not in selected) or
                (selected_ids is not None and identity not in selected_ids) or
                case.get('patient_aggregate') or case.get('metrics_only') or not case.get('observation_manifest')):
            continue
        try:
            figure = render_case(output, kind, case, parent_sources.get((kind,identity)),
                                 candidate_id=candidate_id, parent_id=parent_id)
            figs, state, reason = [figure], 'rendered', None
            inventory.append(figure)
        except ERRORS as exc:
            figs, state, reason = [], 'unavailable', str(exc)
        cases.append({'id':identity,'kind':kind,'figures':figs, 'detail_selected':True,
                      'truth_scope':'simulation clone membership' if kind in ('wgd','simulation') else 'no spot clone truth',
                      **{k:case[k] for k in ('reference_mode','wgd_regime','family','seed','scenario','patient_id','region_id','data_group','paired_mode') if k in case}})
        required.append({'case_id':identity,'type':'subclone_partition','title':TITLE,'status':state,
                         'required_for_selected_detail':False,'figure_ids':[f['id'] for f in figs],'reason':reason})
    return {'cases':cases,'figure_inventory':inventory,'required_figures':required}

