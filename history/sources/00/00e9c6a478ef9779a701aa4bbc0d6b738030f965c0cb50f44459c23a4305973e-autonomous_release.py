"""Verify unchanged delivery bytes by rerunning one fixed, evaluated observation.

No model calls or candidate edits occur here. The ordinary Docker executor owns
isolation; this gate binds its terminal evidence and compares arrays, not ZIP
container bytes (which may include different timestamps/compression metadata).
"""
from pathlib import Path
import hashlib
import json

import numpy as np

from .paths import resolve_artifact
from .autonomous_semantics import ATOL
from .util import read_json, sha256, stable_hash, write_json

INPUT_KEYS = {'counts', 'chromosomes', 'starts', 'ends', 'spot_ids',
              'section_ids', 'gene_ids', 'reference_mask', 'count_mask'}
OUTPUT_KEYS = {'relative_cna', 'callable_mask', 'tumor_score', 'clone_labels',
               'clone_ids', 'clone_profiles', 'wgd_score', 'wgd_section_ids', 'wgd_clone_ids', 'normal_reference_mask'}
CONTINUOUS_OUTPUT_KEYS = {'relative_cna', 'tumor_score', 'clone_profiles', 'wgd_score'}


def bound_file(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256(path)}


def checked_file(binding):
    path = Path(binding['path']).resolve()
    if not path.is_file() or sha256(path) != binding['sha256']:
        raise ValueError('Release verification artifact changed: ' + str(path))
    return path


def arrays_path(manifest):
    from .artifact_storage import array_archive_paths
    _, path, _ = array_archive_paths(manifest)
    return path


def equal_array(left, right, *, atol=0):
    return (left.dtype == right.dtype and left.shape == right.shape and
            (np.allclose(left, right, atol=atol, rtol=0, equal_nan=True)
             if atol and left.dtype.kind in 'fc' else
             np.array_equal(left, right, equal_nan=left.dtype.kind in 'fc')))


def compare_archives(left, right, keys=None, *, atol=0):
    from contextlib import contextmanager
    from .artifact_storage import open_array_manifest

    @contextmanager
    def open_arrays(path):
        if Path(path).suffix == '.json':
            with open_array_manifest(path) as (_, data):
                yield data
        else:
            with np.load(path, allow_pickle=False) as data:
                yield data

    with open_arrays(left) as a, open_arrays(right) as b:
        if len(a.files) != len(set(a.files)) or len(b.files) != len(set(b.files)):
            raise ValueError('Duplicate NPZ array members')
        names = set(a.files) if keys is None else set(keys)
        if keys is None and names != set(b.files):
            raise ValueError('Release verification output key mismatch')
        if not names <= set(a.files) or not names <= set(b.files):
            raise ValueError('Release verification missing required arrays')
        for name in names:
            if not equal_array(a[name], b[name], atol=atol if name in CONTINUOUS_OUTPUT_KEYS else 0):
                raise ValueError('Release verification array mismatch: ' + name)
        return sorted(names)


def prepare_release_inputs(candidate, model_generated_sha256, validation,
                           validation_receipt, final_release, *, image,
                           execution_limits, timeout_seconds):
    """Use the first frozen validation seed and CNA scenario, never best score."""
    from .execution import validate_execution_limits
    execution_limits = validate_execution_limits(execution_limits)
    selection = {'seed': validation['seeds'][0], 'scenario': 'cna'}
    rows = [row for row in validation['rows'] if row['candidate'] == candidate['id']
            and all(row[k] == v for k, v in selection.items())]
    if len(rows) != 1 or rows[0].get('failure') or not rows[0].get('prediction'):
        raise ValueError('Fixed release verification observation lacks a successful original execution')
    row = rows[0]
    return {'candidate': candidate, 'model_generated_sha256': model_generated_sha256,
        'packaged_candidate': {'path': str(Path(final_release) / 'candidate.py'),
                              'sha256': candidate['code_sha256']},
        'validation_receipt': bound_file(validation_receipt), 'selection': selection,
        'original_row_sha256': stable_hash(row),
        'observation_manifest': bound_file(row['observation_manifest']),
        'original_prediction': bound_file(row['prediction']), 'image': image,
        'execution_limits': execution_limits, 'timeout_seconds': timeout_seconds,
        'comparison_policy': {'absolute_tolerance': ATOL, 'relative_tolerance': 0,
                              'mask_ids_dtype_shape_and_inputs': 'exact'}}


def check_stage_receipt(path):
    path = Path(path).resolve()
    receipt = read_json(path)
    for relative, digest in receipt['files'].items():
        artifact = (path.parent / relative).resolve()
        if not artifact.is_relative_to(path.parent) or not artifact.is_file() or sha256(artifact) != digest:
            raise ValueError('Release verification stage artifact changed: ' + relative)
    return receipt


def original_row(inputs):
    receipt = check_stage_receipt(checked_file(inputs['validation_receipt']))
    validation = receipt['result']
    if inputs['selection'] != {'seed': validation['seeds'][0], 'scenario': 'cna'}:
        raise ValueError('Release verification selection changed')
    rows = [r for r in validation['rows'] if r['candidate'] == inputs['candidate']['id']
            and all(r[k] == v for k, v in inputs['selection'].items())]
    if len(rows) != 1 or rows[0].get('failure') or stable_hash(rows[0]) != inputs['original_row_sha256']:
        raise ValueError('Frozen release verification row changed')
    row = rows[0]
    if (bound_file(row['observation_manifest']) != inputs['observation_manifest'] or
            bound_file(row['prediction']) != inputs['original_prediction']):
        raise ValueError('Release verification original input/output identity mismatch')
    return row


def check_application(app, inputs):
    """Require the executor's persisted successful Docker evidence, not a flag."""
    candidate = inputs['candidate']
    from .binning import BIN_LAYOUT, build_gene_bins, validate_resolution
    resolution = candidate.get('output_resolution', 'gene')
    genes_per_bin = candidate.get('genes_per_bin', 25)
    validate_resolution(resolution, genes_per_bin, io_contract=candidate['io_contract'])
    if (app.get('output_resolution', 'gene') != resolution
            or (resolution == 'bin' and app.get('genes_per_bin') != genes_per_bin)):
        raise ValueError('Release verification output resolution differs')
    if (app.get('status') != 'completed' or app.get('candidate_sha256') != candidate['code_sha256']
            or app.get('image') != inputs['image'] or app.get('execution_limits') != inputs['execution_limits']
            or app.get('api_calls') != 0 or app.get('candidate_origin') != candidate['origin']
            or candidate.get('io_contract') not in {'npz_v1', 'npz_multimodal_v2'}
            or app.get('io_contract') != candidate['io_contract'] or app.get('candidate_arguments') != candidate['arguments']
            or app.get('observation_manifest_sha256') != inputs['observation_manifest']['sha256']):
        raise ValueError('Release verification application identity/status mismatch')
    job = app['job']
    spec = job['spec']
    env = spec['environment']
    if job.get('fingerprint') != hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest():
        raise ValueError('Release verification job fingerprint mismatch')
    if (job.get('status') != 'completed' or job.get('exit_code') != 0 or env.get('kind') != 'docker'
            or env.get('image') != inputs['image']
            or any(env.get(k) != v for k, v in inputs['execution_limits'].items())
            or spec.get('timeout') != inputs['timeout_seconds']):
        raise ValueError('Release verification requires a successful frozen Docker job')
    command = job['command']
    for flag, value in [('--network', 'none'), ('--cap-drop', 'ALL'),
                        ('--security-opt', 'no-new-privileges'),
                        ('--memory', inputs['execution_limits']['memory_limit']),
                        ('--cpus', str(inputs['execution_limits']['cpu_limit'])), ('--pids-limit', '64')]:
        if flag not in command or command[command.index(flag) + 1] != value:
            raise ValueError('Release verification Docker boundary mismatch: ' + flag)
    if '--read-only' not in command or '--user' not in command or command[command.index('--user') + 1].split(':')[0] == '0':
        raise ValueError('Release verification Docker write/user boundary mismatch')
    workspace, output = Path(spec['workspace']), Path(job['output_dir'])
    mounts = [command[i + 1] for i, value in enumerate(command) if value == '--mount']
    if ('--pull=never' not in command or mounts != [f'type=bind,source={workspace},target=/work,readonly',
            f'type=bind,source={output},target=/output'] or inputs['image'] not in command):
        raise ValueError('Release verification Docker mount/image boundary mismatch')
    saved_job = output.parent / 'job.json'
    if read_json(saved_job) != job:
        raise ValueError('Release verification saved job differs from application')
    source = workspace / 'candidate.py'
    if (sha256(source) != candidate['code_sha256'] or spec['script'] != 'candidate.py'
            or spec['args'] != ['--input', '{workspace}/input.npz', '--output', '{output}/predictions.npz', *candidate['arguments']]):
        raise ValueError('Release verification executed different candidate or arguments')
    if {p.name for p in workspace.iterdir()} != {'candidate.py', 'input.npz'}:
        raise ValueError('Release verification candidate workspace contains unexpected inputs')
    expected = {item['path']: item['sha256'] for item in spec['source_files']}
    if expected != {name: sha256(workspace / name) for name in ('candidate.py', 'input.npz')}:
        raise ValueError('Release verification source inventory mismatch')
    if app['input_sha256'] != sha256(workspace / 'input.npz'):
        raise ValueError('Release verification exported input changed')
    multimodal = {}
    if candidate['io_contract'] == 'npz_multimodal_v2':
        from .copykat_capabilities import multimodal_arrays
        with np.load(arrays_path(checked_file(inputs['observation_manifest'])), allow_pickle=False) as obs:
            multimodal = multimodal_arrays(checked_file(inputs['observation_manifest']), obs)
    bin_axes = {}
    if resolution == 'bin':
        with np.load(arrays_path(checked_file(inputs['observation_manifest'])), allow_pickle=False) as obs:
            bin_axes = build_gene_bins(obs, genes_per_bin)
    with np.load(workspace / 'input.npz', allow_pickle=False) as inp:
        if set(inp.files) != INPUT_KEYS | set(multimodal) | set(bin_axes):
            raise ValueError('Release verification exposed unexpected input fields')
        if any(inp[key].dtype != value.dtype or inp[key].shape != value.shape
               or not np.array_equal(inp[key], value) for key, value in multimodal.items()):
            raise ValueError('Release verification H&E/coordinates/spatial mask differ from frozen observation')
        if any(not equal_array(inp[key], value) for key, value in bin_axes.items()):
            raise ValueError('Release verification bin axes differ from frozen genomic policy')
    compare_archives(arrays_path(checked_file(inputs['observation_manifest'])), workspace / 'input.npz', INPUT_KEYS)
    raw = output / 'predictions.npz'
    matches = [a for a in job['artifacts'] if resolve_artifact(a['path']).resolve() == raw.resolve()]
    if len(matches) != 1 or sha256(raw) != matches[0]['sha256']:
        raise ValueError('Release verification raw output hash mismatch')
    with np.load(raw, allow_pickle=False) as data:
        recognized = (set(data.files) & OUTPUT_KEYS) | {'relative_cna', 'callable_mask'}
    compare_archives(raw, app['prediction'], recognized)
    from .artifact_storage import AXIS_KEYS, SHARED_LAYOUT
    prediction_meta = read_json(app['prediction'])
    if prediction_meta.get('output_resolution', 'gene') != resolution:
        raise ValueError('Release verification canonical resolution differs')
    if prediction_meta.get('prediction_layout') in {SHARED_LAYOUT, BIN_LAYOUT}:
        compare_archives(checked_file(inputs['observation_manifest']), app['prediction'], AXIS_KEYS)
    if resolution == 'bin':
        if prediction_meta.get('genes_per_bin') != genes_per_bin:
            raise ValueError('Release verification canonical bin size differs')
        from .artifact_storage import open_array_manifest
        with open_array_manifest(app['prediction']) as (_, prediction):
            if any(not equal_array(prediction[key], value) for key, value in bin_axes.items()):
                raise ValueError('Release verification canonical bin mapping differs')
    return raw


def validate_verification(result, *, package=None):
    inputs = result['inputs']
    if inputs['comparison_policy'] != {'absolute_tolerance': ATOL, 'relative_tolerance': 0,
                                      'mask_ids_dtype_shape_and_inputs': 'exact'}:
        raise ValueError('Release verification comparison policy changed')
    candidate = inputs['candidate']
    if (result.get('status') != 'verified' or candidate['code_sha256'] != inputs['model_generated_sha256']
            or result['source_candidate']['sha256'] != candidate['code_sha256']
            or bound_file(candidate['code_artifact']) != result['source_candidate']
            or inputs['packaged_candidate']['sha256'] != candidate['code_sha256']):
        raise ValueError('Release verification model/package source identity mismatch')
    packaged = Path(package) / 'candidate.py' if package else Path(inputs['packaged_candidate']['path'])
    if sha256(packaged) != candidate['code_sha256']:
        raise ValueError('Release verification packaged source changed')
    row = original_row(inputs)
    raw_original = check_application(row['application'], inputs)
    raw_replay = check_application(result['application'], inputs)
    output_keys = compare_archives(raw_original, raw_replay, atol=ATOL)
    # Canonical prediction must preserve every candidate-emitted recognized array.
    compare_archives(row['prediction'], result['application']['prediction'], atol=ATOL)
    if candidate.get('output_resolution', 'gene') == 'bin':
        from .artifact_storage import open_array_manifest
        from .binning import project_gene_block, is_binned_prediction
        from .observations import ObservationReader
        positive = positive_called = 0
        with ObservationReader(checked_file(inputs['observation_manifest'])) as obs, open_array_manifest(row['prediction']) as (meta, pred):
            called, signals = pred['callable_mask'], pred['relative_cna']
            shape = (obs.shape[0], len(pred['bin_ids'])) if is_binned_prediction(meta) else obs.shape
            if (called.dtype.kind != 'b' or called.shape != shape or signals.shape != shape
                    or not called.any() or not np.isfinite(signals[called]).all()):
                raise ValueError('Release verification requires a nonempty valid prediction on observed counts')
            genes = np.arange(obs.shape[1])
            block_size = max(1, min(128, 4_000_000 // max(1, len(genes))))
            for start in range(0, obs.shape[0], block_size):
                end = min(start + block_size, obs.shape[0])
                mask = obs.read_mask(start, end)
                observed_positive = (obs.read_counts(start, end).toarray() > 0) & mask
                _, calls = project_gene_block(meta, pred, np.arange(start, end), genes, count_mask=mask)
                positive += int(observed_positive.sum())
                positive_called += int((observed_positive & calls).sum())
            if not positive or not positive_called:
                raise ValueError('Release verification requires a nonempty valid prediction on observed counts')
            comparison = {'equality': 'same_arrays_with_numeric_tolerance', 'absolute_tolerance': ATOL,
                'relative_tolerance': 0, 'input_keys': sorted(INPUT_KEYS),
                'output_keys': output_keys, 'shape': list(shape), 'observed_positive_entries': positive,
                'observed_positive_called_entries': positive_called, 'called_entries': int(called.sum())}
            if is_binned_prediction(meta):
                comparison.update(output_resolution='bin', genes_per_bin=meta['genes_per_bin'],
                                  called_entry_unit='spot_bin', observed_positive_entry_unit='spot_gene')
    else:
        with np.load(arrays_path(checked_file(inputs['observation_manifest'])), allow_pickle=False) as obs:
            positive_domain = (obs['counts'] > 0) & obs['count_mask']
            positive = int(np.count_nonzero(positive_domain))
            shape = obs['counts'].shape
        with np.load(raw_original, allow_pickle=False) as pred:
            called = pred['callable_mask']
            signals = pred['relative_cna']
            if (called.dtype.kind != 'b' or called.shape != shape or signals.shape != shape
                    or not positive or not called.any() or not (positive_domain & called).any()
                    or not np.isfinite(signals[called]).all()):
                raise ValueError('Release verification requires a nonempty valid prediction on observed counts')
            comparison = {'equality': 'same_arrays_with_numeric_tolerance', 'absolute_tolerance': ATOL,
                'relative_tolerance': 0, 'input_keys': sorted(INPUT_KEYS),
                'output_keys': output_keys, 'shape': list(shape), 'observed_positive_entries': positive,
                'observed_positive_called_entries': int((positive_domain & called).sum()),
                'called_entries': int(called.sum())}
    if result.get('comparison') is not None and result['comparison'] != comparison:
        raise ValueError('Release verification comparison receipt changed')
    return comparison


def verify_staged_release(inputs, staged_release, out):
    from .real_execution import apply_candidate
    out = Path(out)
    write_json(out / 'inputs.json', inputs)
    # Validate original evidence before spending a further candidate execution.
    row = original_row(inputs)
    validate_verification({'status': 'verified', 'inputs': inputs,
        'source_candidate': bound_file(inputs['candidate']['code_artifact']),
        'application': row['application']}, package=staged_release)
    if sha256(Path(staged_release) / 'candidate.py') != inputs['model_generated_sha256']:
        raise ValueError('Staged release does not match model source')
    application_path = out / 'application/application.json'
    if application_path.exists():
        # A persisted incomplete/failed application is not permission to launch
        # another copy. Journal additionally refuses every unresolved job state.
        app = read_json(application_path)
        if app.get('status') != 'completed':
            raise RuntimeError('Release verification application incomplete or failed; retained without relaunch')
    else:
        if (out / 'application').exists():
            raise RuntimeError('Release verification application directory lacks a completion record')
        package_candidate = dict(inputs['candidate'], code_artifact=str(Path(staged_release) / 'candidate.py'))
        app = apply_candidate(inputs['observation_manifest']['path'], package_candidate, out / 'application',
            image=inputs['image'], timeout=inputs['timeout_seconds'], execution_limits=inputs['execution_limits'])
    result = {'status': 'verified', 'inputs': inputs,
        'source_candidate': bound_file(inputs['candidate']['code_artifact']), 'application': app}
    result['comparison'] = validate_verification(result, package=staged_release)
    return result


def verify_release_receipt(receipt_path, expected_inputs=None, *, package=None):
    receipt = check_stage_receipt(receipt_path)
    result = receipt['result']
    if receipt['inputs_sha256'] != stable_hash(result['inputs']) or (expected_inputs is not None and result['inputs'] != expected_inputs):
        raise ValueError('Release verification inputs changed')
    validate_verification(result, package=package)
    return result


def validate_published_release(release_path):
    release_path = Path(release_path)
    release = read_json(release_path)
    reference = release.get('verification')
    if not isinstance(reference, dict):
        raise ValueError('Published release lacks mandatory execution verification')
    receipt = Path(reference['receipt']).resolve()
    expected_stage = f"round-{release['rounds']:03d}-release-verification"
    if (reference['stage'] != expected_stage or receipt != release_path.parent.parent / 'stages' / expected_stage / 'complete.json'
            or sha256(receipt) != reference['sha256']):
        raise ValueError('Published release verification receipt changed')
    result = verify_release_receipt(receipt, package=release_path.parent)
    if result['inputs']['candidate']['code_sha256'] != release['candidate_sha256']:
        raise ValueError('Published release candidate differs from verification')
    return result
