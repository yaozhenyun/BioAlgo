"""Optional-reference and actual-histology inputs, with paired frozen evidence.

Candidate inputs never use evaluation truth. Development diagnostics compare
released-world labels with saved candidate masks after scoring.
Legacy observations and frozen baselines are immutable. Views retain all RNA
rows/genes and the observation identity; only the declared modality is withheld.
"""
from contextlib import contextmanager
from threading import RLock
from pathlib import Path
from .artifact_storage import copy_npz_members, deduplicate_artifact
import gzip
import hashlib
import shutil
import zipfile

import numpy as np

from .paths import resolve_artifact
from .observations import local_file
from .util import read_json, sha256, write_json, redact

MAX_IMAGE_EDGE = 2048
MAX_SOURCE_PIXELS = 300_000_000


_IMAGE_LIMIT_LOCK = RLock()


@contextmanager
def _source_image_limit():
    """Pillow's global pixel ceiling must not race between parallel cases."""
    from PIL import Image
    with _IMAGE_LIMIT_LOCK:
        old_limit = Image.MAX_IMAGE_PIXELS
        try:
            Image.MAX_IMAGE_PIXELS = MAX_SOURCE_PIXELS
            yield
        finally:
            Image.MAX_IMAGE_PIXELS = old_limit


def absent_image_arrays(n, coordinates=None):
    coordinates = np.zeros((n, 2), dtype=float) if coordinates is None else np.asarray(coordinates, dtype=float)
    if coordinates.shape != (n, 2) or not np.isfinite(coordinates).all():
        raise ValueError('Finite aligned coordinates required')
    return {'coordinates': coordinates, 'image_available': np.asarray(False),
            'image_rgb': np.empty((0, 0, 3), dtype=np.uint8),
            'image_coordinates': np.zeros((n, 2), dtype=float), 'image_mask': np.zeros(n, dtype=bool),
            'spatial_valid_mask': np.ones(n, dtype=bool)}


def _source_path(item, base):
    value = item.get('name', item.get('path'))
    if not value:
        raise ValueError('Image provenance source needs a path')
    path = resolve_artifact(value, base=base).resolve()
    if sha256(path) != item.get('sha256'):
        raise ValueError('Image or coordinate provenance source changed')
    return path


def _checked_npz_path(observation):
    observation = Path(observation)
    meta = read_json(observation)
    path = local_file(observation.parent, meta['arrays_file'])
    if meta.get('arrays_sha256') and sha256(path) != meta['arrays_sha256']:
        raise ValueError('Observation arrays changed')
    return path


def _equal_npz_members(left, right, *, ignored=()):
    """Compare decompressed NPY bytes in bounded blocks, ignoring ZIP metadata."""
    ignored = {name + '.npy' for name in ignored}
    with zipfile.ZipFile(left) as a, zipfile.ZipFile(right) as b:
        names = a.namelist()
        if len(names) != len(set(names)) or sorted(names) != sorted(b.namelist()):
            raise ValueError('Paired view array inventory differs')
        for name in names:
            if name in ignored:
                continue
            if a.getinfo(name).file_size != b.getinfo(name).file_size:
                raise ValueError('Paired view changed array size: ' + name)
            with a.open(name) as sa, b.open(name) as sb:
                while True:
                    block_a, block_b = sa.read(1024 * 1024), sb.read(1024 * 1024)
                    if block_a != block_b:
                        raise ValueError('Paired view changed array: ' + name)
                    if not block_a:
                        break


def inspect_image_alignment(observation, *, coordinates=None, spot_ids=None):
    """Verify source-bound pixel coordinates and calibration; do not guess one.

    P2 native ST pixel_x/pixel_y uses the original JPEG coordinate system. P6
    Visium uses barcode-linked full-resolution pixels and source scalefactors.
    A generic transformed view requires an explicitly bound alignment receipt.
    """
    from PIL import Image
    import pandas as pd
    observation = Path(observation).resolve()
    meta = read_json(observation)
    if meta.get('origin') != 'real' or meta.get('morphology_kind') != 'actual_he':
        raise ValueError('Only actual real H&E can establish image capability')
    image_path = resolve_artifact(meta['image_path'], base=observation.parent).resolve()
    digest = sha256(image_path)
    if meta.get('image_sha256') and meta['image_sha256'] != digest:
        raise ValueError('H&E image changed')
    if coordinates is None or spot_ids is None:
        with np.load(_checked_npz_path(observation), allow_pickle=False) as axes:
            coordinates, spot_ids = axes['coordinates'].copy(), axes['spot_ids'].astype(str)
    coordinates = np.asarray(coordinates, float)
    spot_ids = np.asarray(spot_ids).astype(str)
    if coordinates.shape != (len(spot_ids), 2) or not np.isfinite(coordinates).all():
        raise ValueError('Image coordinates do not align to spots')
    # Read dimensions without allocating the source raster.
    with _source_image_limit():
        with Image.open(image_path) as im:
            width, height = im.size
            if width * height > MAX_SOURCE_PIXELS:
                raise ValueError('Source H&E exceeds explicit pixel budget')
    receipt = meta.get('image_alignment')
    if receipt:
        # Every prepared view retains source verification, which is cheap to
        # inspect and prevents a free-form "aligned=True" from qualifying.
        source = resolve_artifact(receipt['source_observation'], base=observation.parent).resolve()
        if sha256(source) != receipt['source_observation_sha256'] or source == observation:
            raise ValueError('Invalid H&E alignment source binding')
        verified = inspect_image_alignment(source, coordinates=coordinates, spot_ids=spot_ids)
        if verified['image_sha256'] != digest or verified['transform'] != receipt['transform']:
            raise ValueError('Prepared H&E view differs from verified registration')
        return {**verified, 'image_path': str(image_path)}
    source_files = meta.get('source_files', {})
    image_sources = [(name, item) for name, item in source_files.items()
                     if any(token in name.lower() for token in ('.jpg', '.jpeg', 'tissue_hires_image'))]
    image_bound = False
    bindings = {}
    for name, item in image_sources:
        path = _source_path(item, observation.parent)
        bindings[str(path)] = item['sha256']
        if path.suffix == '.gz':
            hasher = hashlib.sha256()
            with gzip.open(path, 'rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    hasher.update(block)
            image_bound |= hasher.hexdigest() == digest
        else:
            image_bound |= item['sha256'] == digest
    if not image_bound:
        raise ValueError('Actual H&E lacks a matching hashed acquisition source')
    positions = [(name, item) for name, item in source_files.items()
                 if 'tissue_positions' in name or 'spot_data-selection' in name]
    if len(positions) != 1:
        raise ValueError('One source coordinate table required for image registration')
    name, item = positions[0]
    path = _source_path(item, observation.parent)
    bindings[str(path)] = item['sha256']
    if 'spot_data-selection' in name:
        table = pd.read_csv(path, sep='\t')
        if not {'x', 'y', 'pixel_x', 'pixel_y'} <= set(table):
            raise ValueError('ST source pixel coordinates missing')
        ids = table.x.astype(int).astype(str) + 'x' + table.y.astype(int).astype(str)
        table = table.assign(spot_id=ids).set_index('spot_id')
        expected = table.loc[spot_ids, ['pixel_x', 'pixel_y']].to_numpy(float)
        if meta.get('coordinate_units') != 'source_full_resolution_image_pixel':
            raise ValueError('Native ST image coordinate units not explicit')
        transform = np.eye(3)
        basis = 'Source ST pixel_x/pixel_y joined by exact x/y spot identifier to unmodified source JPEG'
    else:
        if 'positions_list' in name:
            table = pd.read_csv(path, header=None, names=['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row_in_fullres', 'pxl_col_in_fullres'])
        else:
            table = pd.read_csv(path)
        table = table.set_index('barcode')
        expected = table.loc[spot_ids, ['pxl_col_in_fullres', 'pxl_row_in_fullres']].to_numpy(float)
        scales = [(key, value) for key, value in source_files.items() if 'scalefactors' in key]
        if len(scales) != 1:
            raise ValueError('Source image scale calibration missing')
        scale_path = _source_path(scales[0][1], observation.parent)
        bindings[str(scale_path)] = scales[0][1]['sha256']
        import json
        with (gzip.open(scale_path, 'rt') if scale_path.suffix == '.gz' else scale_path.open()) as stream:
            scale = float(json.load(stream)['tissue_hires_scalef'])
        if not np.isfinite(scale) or scale <= 0 or scale != meta.get('coordinate_to_hires_scale'):
            raise ValueError('Manifest scale differs from source image calibration')
        transform = np.diag([scale, scale, 1.])
        basis = 'Source Visium full-resolution barcode coordinates and hashed tissue_hires_scalef'
    if not table.index.is_unique or not np.array_equal(expected, coordinates):
        raise ValueError('Source H&E coordinates differ from observation spot alignment')
    pixels = np.c_[coordinates, np.ones(len(coordinates))] @ transform.T
    pixels = pixels[:, :2] / pixels[:, 2:]
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    if not inside.all():
        raise ValueError('Source spot coordinates outside actual H&E image; registration unresolved')
    return {'status': 'verified', 'morphology_kind': 'actual_he', 'image_path': str(image_path),
            'image_sha256': digest, 'source_size': [width, height], 'transform': transform.tolist(),
            'basis': basis, 'source_files': bindings, 'n_aligned_spots': len(spot_ids)}


def multimodal_arrays(observation, arrays):
    """Export a bounded real RGB raster and aligned pixels, or explicit absence."""
    meta = read_json(observation)
    result = absent_image_arrays(len(arrays['spot_ids']), arrays['coordinates'])
    if 'spatial_valid_mask' in arrays:
        valid = np.asarray(arrays['spatial_valid_mask'])
        if valid.dtype != bool or valid.shape != (len(arrays['spot_ids']),):
            raise ValueError('Spatial validity mask must be boolean with one value per row')
        if not valid.all() and (meta.get('source_quality_policy') != 'rna_only_spatial_unverified'
                                or meta.get('morphology_kind') != 'absent'):
            raise ValueError('Unavailable coordinates require declared spatial uncertainty and absent image')
        result['spatial_valid_mask'] = valid.copy()
    elif meta.get('source_quality_policy') == 'rna_only_spatial_unverified':
        raise ValueError('Unverified spatial input requires an explicit validity mask')
    if meta.get('morphology_kind') != 'actual_he':
        return result
    verified = inspect_image_alignment(observation, coordinates=arrays['coordinates'], spot_ids=arrays['spot_ids'])
    from PIL import Image
    with _source_image_limit():
        with Image.open(verified['image_path']) as im:
            # JPEG draft decoding avoids allocating the 252M-pixel P2 original.
            im.draft('RGB', (MAX_IMAGE_EDGE, MAX_IMAGE_EDGE))
            im.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
            rgb = np.asarray(im.convert('RGB'), dtype=np.uint8).copy()
    width, height = verified['source_size']
    transform = np.diag([rgb.shape[1] / width, rgb.shape[0] / height, 1.]) @ np.asarray(verified['transform'])
    pixels = np.c_[arrays['coordinates'], np.ones(len(arrays['spot_ids']))] @ transform.T
    result.update(image_available=np.asarray(True), image_rgb=rgb, image_coordinates=pixels[:, :2] / pixels[:, 2:],
                  image_mask=np.ones(len(arrays['spot_ids']), dtype=bool))
    return result


def prepare_capability_view(observation, output, *, reference_mode='supplied', with_image=False):
    """Fresh exact-RNA NPZ view; use explicit upstream dense conversion for CSR."""
    observation, output = Path(observation).resolve(), Path(output).resolve()
    if reference_mode not in {'supplied', 'inferred'}:
        raise ValueError('reference_mode must be supplied or inferred')
    meta = read_json(observation)
    if meta.get('storage_format', 'npz') != 'npz':
        raise ValueError('Capability views require explicit prior NPZ conversion; no implicit densification')
    arrays_path = local_file(observation.parent, meta['arrays_file'])
    if meta.get('arrays_sha256') and sha256(arrays_path) != meta['arrays_sha256']:
        raise ValueError('Capability source arrays changed')
    image = inspect_image_alignment(observation) if with_image else None
    output.mkdir(parents=True, exist_ok=False)
    target = output / 'observations.npz'
    if reference_mode == 'inferred':
        with np.load(arrays_path, allow_pickle=False) as saved:
            keys = [key for key in saved.files if key != 'reference_mask']
            n = len(saved['spot_ids'])
        copy_npz_members(arrays_path, target, keys, extra={'reference_mask': np.zeros(n, dtype=bool)})
    else:
        # Independent copy protects the original from any later accidental edit.
        shutil.copyfile(arrays_path, target)
    deduplicate_artifact(target)
    result = dict(meta, arrays_file=target.name, arrays_sha256=sha256(target))
    result.pop('image_alignment', None)
    if image:
        result.update(image_path=image['image_path'], image_sha256=image['image_sha256'],
                      image_alignment={**image, 'source_observation': str(observation),
                                       'source_observation_sha256': sha256(observation)})
    else:
        result.update(morphology_kind='absent', image_path=None, image_sha256=None)
    if reference_mode == 'inferred':
        result.update(reference_ids=[], reference_provenance='All supplied reference flags withheld by paired capability protocol',
                      information_tier='rna_reference_free')
    result['source_files'] = {name: dict(item) for name, item in meta.get('source_files', {}).items()}
    for item in result['source_files'].values():
        for key in ('name', 'path'):
            if item.get(key):
                item[key] = str(resolve_artifact(item[key], base=observation.parent).resolve())
    result['source_files']['capability_source'] = {'name': str(observation), 'sha256': sha256(observation)}
    path = write_json(output / 'manifest.json', result)
    write_json(output / 'capability-view.json', {'source_observation': str(observation),
        'source_observation_sha256': sha256(observation), 'source_arrays_sha256': sha256(arrays_path),
        'manifest_sha256': sha256(path), 'arrays_sha256': sha256(target), 'reference_mode': reference_mode,
        'with_image': with_image, 'image': image, 'truth_used': False})
    return str(path)


def prepare_capability_views(observation, output, *, include_image=True):
    output = Path(output)
    views = {}
    for mode in ('supplied', 'inferred'):
        views[mode + '_rna'] = prepare_capability_view(observation, output / (mode + '_rna'), reference_mode=mode)
        if include_image:
            views[mode + '_he'] = prepare_capability_view(observation, output / (mode + '_he'), reference_mode=mode, with_image=True)
    return views


def verify_image_pair(with_image, without_image):
    """Check exact RNA, references and coordinates, with no synthetic image pass."""
    left, right = map(lambda p: Path(p).resolve(), (with_image, without_image))
    lm, rm = read_json(left), read_json(right)
    if lm.get('morphology_kind') != 'actual_he' or rm.get('morphology_kind') != 'absent':
        raise ValueError('A paired actual-H&E and explicitly withheld-image view is required')
    evidence = inspect_image_alignment(left)
    if lm.get('storage_format', 'npz') != 'npz' or rm.get('storage_format', 'npz') != 'npz' or lm['id'] != rm['id']:
        raise ValueError('Image ablation requires identical explicit dense observation identities')
    a, b = _checked_npz_path(left), _checked_npz_path(right)
    if sha256(a) != sha256(b):
        _equal_npz_members(a, b)
    return {'paired_inputs_verified': True, 'morphology_kind': 'actual_he',
            'with_he_manifest_sha256': sha256(left), 'without_he_manifest_sha256': sha256(right), 'image': evidence}


def development_reference_assignment(row):
    """Count selected labels using verified, post-inference development evidence."""
    from .artifact_storage import open_array_manifest

    binding = row.get('reference_free_binding', {})
    if row.get('failure') or not isinstance(binding, dict) or binding.get('status') != 'verified':
        return None
    try:
        prediction = row['prediction']
        truth = row['truth_manifest']
        if sha256(prediction) != row['prediction_manifest_sha256'] or (
                sha256(truth) != binding['truth_manifest_sha256']):
            return None
        with open_array_manifest(truth) as (meta, actual):
            if meta.get('split') != 'development':
                return None
            truth_observation = meta['observation_id']
            truth_spots = actual['spot_ids']
            tumor = actual['tumor_label']
            pure = actual['pure_mask']
        with open_array_manifest(prediction) as (meta, pred):
            if meta.get('observation_id') != truth_observation:
                return None
            chosen = pred['normal_reference_mask']
            spots = pred['spot_ids']
        if (spots.ndim != 1 or not np.array_equal(spots, truth_spots)
                or any(a.dtype != bool or a.shape != spots.shape for a in (chosen, tumor, pure))):
            return None
        return {
            'selected': int(np.count_nonzero(chosen)),
            'tumor_labeled': int(np.count_nonzero(chosen & tumor)),
            'pure_tumor_labeled': int(np.count_nonzero(chosen & tumor & pure)),
        }
    except (OSError, ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile):
        return None


_REFERENCE_COUNTS = ('selected', 'tumor_labeled', 'pure_tumor_labeled')


def _reference_assignment_summary(rows):
    from .copykat_protocol import FAMILIES, SCENARIOS

    measured = [row for row in rows if row.get('development_reference_assignment') is not None]
    if not measured:
        return None
    seeds = {row['seed'] for row in measured}
    expected = {(seed, family, scenario) for seed in seeds for family in FAMILIES for scenario in SCENARIOS}
    observed = {(row['seed'], row['family'], row['scenario']) for row in measured}
    if observed != expected or len(observed) != len(measured):
        return None
    counts = [row['development_reference_assignment'] for row in measured]
    if any(not isinstance(item, dict) or set(item) != set(_REFERENCE_COUNTS)
                         or any(type(item[key]) is not int for key in _REFERENCE_COUNTS)
                         or not 0 <= item['pure_tumor_labeled'] <= item['tumor_labeled'] <= item['selected']
                         for item in counts):
        return None
    return {
        'cases': len(counts),
        'empty_cases': sum(item['selected'] == 0 for item in counts),
        'cases_with_tumor_labeled': sum(item['tumor_labeled'] > 0 for item in counts),
        **{key: sum(item[key] for item in counts) for key in _REFERENCE_COUNTS},
    }


def evaluate_reference_free(root, panel, candidate, output, *, image, limits, timeout, deadline=None, max_workers=1):
    """Accuracy on the SAME frozen simulated worlds after hiding reference flags.

    Scoring uses original eligibility masks and truth only outside candidate
    execution, so removing calibration cannot change the benchmark denominator.
    The original fixed CopyKAT baseline is retained; no baseline is refitted.
    """
    from .autonomous_runtime import Journal
    from .copykat_native import score_simulation
    from .real_execution import apply_candidate
    from .campaign_evidence import mechanism_diagnostics
    from .reference_free_evidence import bind_reference_world, scoring_rules_sha256
    rules_sha256 = scoring_rules_sha256()
    output = Path(output)
    journal = Journal(output / 'cases')
    from .parallel_cases import bounded_map
    def run_case(case):
        case_timeout = deadline.execution_timeout(timeout) if deadline is not None else timeout
        def execute(out, case=case):
            view = prepare_capability_view(case['observation_manifest'], out / 'input', reference_mode='inferred')
            app = apply_candidate(view, candidate, out / 'application', image=image, timeout=case_timeout, execution_limits=limits)
            row = {'id': case['id'], 'family': case['family'], 'scenario': case['scenario'], 'seed': case['seed'],
                   'observation_manifest': case['observation_manifest'], 'reference_free_observation': view,
                   'truth_manifest': case['truth_manifest'], 'baseline': case['baseline'], 'application': app,
                   'mechanism_diagnostics': mechanism_diagnostics(app),
                   'view_manifest_sha256': sha256(view), 'source_observation_sha256': sha256(case['observation_manifest'])}
            if app['status'] != 'completed':
                row['failure'] = app.get('reason', app['status'])
            else:
                try:
                    row['prediction'] = app['prediction']
                    row.update(score_simulation(case['observation_manifest'], case['truth_manifest'], app['prediction'], case['baseline']))
                except (ValueError, KeyError) as exc:
                    row['failure'] = redact(exc)
            receipt_path = Path(view).parent / 'capability-view.json'
            view_receipt = {}
            try:
                if receipt_path.is_file() and receipt_path.stat().st_size <= 1048576:
                    view_receipt = read_json(receipt_path)
            except (OSError, ValueError):
                pass  # Missing diagnostic provenance cannot create a new science gate.
            row['reference_free_binding'] = bind_reference_world(
                row, case.get('reference_free_provenance'), rules_sha256, candidate, view_receipt)
            if panel.get('split') == 'development':
                assignment = development_reference_assignment(row)
                if assignment is not None:
                    row['development_reference_assignment'] = assignment
            return row
        return journal.stage(case['id'], {'candidate': candidate, 'case': case, 'image': image,
                                               'limits': limits, 'timeout': case_timeout, 'reference_mode': 'inferred'}, execute)
    rows = bounded_map(panel['cases'], run_case, max_workers=max_workers, deadline=deadline,
                       progress=lambda partial: write_json(output / 'rows.json', partial))
    result = summarize_reference_rows(rows, [case['id'] for case in panel['cases']])
    write_json(output / 'result.json', result)
    return result


def summarize_reference_rows(rows, expected_ids):
    from .copykat_multimodal import POLICY
    from .copykat_protocol import NEGATIVE_SCENARIOS
    finite = lambda v: type(v) in (float, int) and np.isfinite(v)
    positive = [r for r in rows if r['scenario'] not in NEGATIVE_SCENARIOS]
    negative = [r for r in rows if r['scenario'] in NEGATIVE_SCENARIOS]
    checks = {'complete_cases': bool(rows) and len(rows) == len(expected_ids) and
                  len(set(expected_ids)) == len(expected_ids) and sorted(r.get('id', '') for r in rows) == sorted(expected_ids),
        'execution': all(not r.get('failure') and r['application']['status'] == 'completed' for r in rows),
        'coverage': bool(rows) and all(finite(r.get('full_coverage')) and r['full_coverage'] >= POLICY['reference_free_coverage_min'] for r in rows),
        'positive_accuracy': bool(positive) and all(finite(r.get('candidate', {}).get(metric)) and r['candidate'][metric] >= minimum
            for r in positive for metric, minimum in [('PCC', POLICY['reference_free_pcc_min']), ('Macro_AUC', POLICY['reference_free_macro_auc_min'])]),
        'negative_controls': bool(negative) and all(finite(r.get('negative_rmse')) and r['negative_rmse'] <= POLICY['negative_log2_rmse_max']
            and finite(r.get('negative_altered_fraction')) and r['negative_altered_fraction'] <= POLICY['negative_altered_fraction_max'] for r in negative)}
    result = {'status': 'passed' if all(checks.values()) else 'failed', 'checks': checks, 'rows': rows,
              'summary': {'planned': len(expected_ids), 'measured': len(rows), 'reference_mode': 'inferred',
                          'scope': 'Original fixed scoring domain after hiding all supplied normal references; no simulated image requirement'}}
    if checks['complete_cases'] and checks['execution']:
        assignment = _reference_assignment_summary(rows)
        if assignment is not None:
            result['summary']['development_reference_assignment'] = assignment
    return result


def recompute_reference_free(root, panel, saved, output, *, candidate, image, limits, timeout):
    """Recompute capability from exact withheld-reference inputs and Docker jobs."""
    from .autonomous_release import bound_file
    from .copykat_release import check_bounded_application
    from .copykat_native import score_simulation
    expected = {case['id']: case for case in panel['cases']}
    saved_rows = saved.get('rows', [])
    if (len(saved_rows) != len(expected) or sorted(r.get('id', '') for r in saved_rows) != sorted(expected)):
        raise ValueError('Reference-free capability case inventory differs from frozen panel')
    rows = []
    for old in saved_rows:
        case = expected[old['id']]
        original = Path(case['observation_manifest']).resolve()
        view = Path(old['reference_free_observation']).resolve()
        if (sha256(view) != old['view_manifest_sha256'] or sha256(original) != old['source_observation_sha256']
                or any(old.get(key) != case[key] for key in ('family', 'scenario', 'seed', 'observation_manifest', 'truth_manifest', 'baseline'))):
            raise ValueError('Reference-free capability source or view binding changed')
        om, vm = read_json(original), read_json(view)
        if (om['id'] != vm['id'] or vm.get('morphology_kind') != 'absent' or vm.get('information_tier') != 'rna_reference_free'
                or vm.get('image_path') or vm.get('image_alignment')):
            raise ValueError('Reference-free view identity or modality differs')
        a_path, b_path = _checked_npz_path(original), _checked_npz_path(view)
        with np.load(a_path, allow_pickle=False) as a, np.load(b_path, allow_pickle=False) as b:
            if b['reference_mask'].any() or a['reference_mask'].shape != b['reference_mask'].shape:
                raise ValueError('Reference-free view retained supplied reference labels or changed shape')
        _equal_npz_members(a_path, b_path, ignored=('reference_mask',))
        app = old['application']
        check_bounded_application(app, {'candidate': candidate, 'image': image, 'execution_limits': limits,
            'timeout_seconds': timeout, 'observation_manifest': bound_file(view)})
        recomputed = score_simulation(original, case['truth_manifest'], app['prediction'], case['baseline'])
        row = {**old, **recomputed, 'prediction': app['prediction']}
        rows.append(row)
    result = summarize_reference_rows(rows, list(expected))
    write_json(Path(output) / 'result.json', result)
    return result
