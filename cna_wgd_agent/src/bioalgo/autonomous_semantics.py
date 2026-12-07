"""Truth-free, Docker-only input semantics checks on bounded simulations.

This is a correctness gate, not a measure of biological performance. The
transport is deliberately allowed to reorder genomic columns: canonical
ObservationReader inputs are sorted, while candidate input contracts expose
coordinates and must preserve the relationship between values and those axes.
"""
from __future__ import annotations

from pathlib import Path
import math
import re
import shutil
from types import SimpleNamespace
import zipfile

import numpy as np
from scipy import sparse

from .execution import EnvironmentRegistry, EnvironmentSpec, JobRunner, UnresolvedJobError
from .observations import ObservationReader, local_file
from .real_execution import candidate_input_issue, project_path, validate_candidates
from .sparse_predictions import BlockPredictionReader, FILES
from .util import read_json, redact, sha256, stable_hash, write_json


MAX_ENTRIES = 1_000_000
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
ATOL = 1e-6
AXES = ('chromosomes', 'starts', 'ends', 'spot_ids', 'section_ids', 'gene_ids', 'reference_mask')
GENE_AXES = ('chromosomes', 'starts', 'ends', 'gene_ids')


def reference_edge_probes(original):
    """Change supplied-reference availability without fabricating biology.

    These probes test completion and output validity only. A reference-free
    method may return valid calls, while another method may explicitly abstain.
    The single reference must already be supplied and have observed depth.
    """
    positive_depth = ((original['counts'] > 0) & original['count_mask']).any(axis=1)
    eligible = np.flatnonzero(original['reference_mask'] & positive_depth)
    if not len(eligible):
        raise ValueError('Reference scarcity audit source needs a positive-depth supplied reference')
    single = int(eligible[0])
    cases = {}
    for name in ('no-reference', 'single-reference'):
        arrays = {key: value.copy() for key, value in original.items()}
        arrays['reference_mask'][:] = False
        if name == 'single-reference':
            arrays['reference_mask'][single] = True
        cases[name] = arrays
    return cases, {
        'single_reference_row': single,
        'source_reference_spots': int(original['reference_mask'].sum()),
        'source_positive_depth_reference_spots': len(eligible),
        'scope': 'RNA-only reference scarcity robustness; no accuracy claim',
        'truth_used': False, 'accuracy_evaluated': False}


def _reference_output_check(arrays, prediction):
    """Accept valid inference or an explicit all-uncallable result."""
    positive_depth = ((arrays['counts'] > 0) & arrays['count_mask']).any(axis=1)
    check = {
        'status': 'failed', 'reference_spots': int(arrays['reference_mask'].sum()),
        'positive_depth_reference_spots': int((arrays['reference_mask'] & positive_depth).sum()),
        'called_entries': None, 'called_unassayed_entries': None,
        'called_entries_in_zero_depth_rows': None,
        'behaviour': 'execution_or_schema_failure'}
    if prediction is None:
        return check
    # _read_prediction has already checked schema, shape, boolean masks and
    # finite real values at called entries for each supported transport.
    _, calls = prediction
    called = int(calls.sum())
    missing = int(calls[~arrays['count_mask']].sum())
    zero_depth = int(calls[~positive_depth].sum())
    valid = missing == 0 and zero_depth == 0
    check.update(status='passed' if valid else 'failed', called_entries=called,
                 called_unassayed_entries=missing,
                 called_entries_in_zero_depth_rows=zero_depth,
                 behaviour=('valid_inference' if called else 'explicit_abstention')
                           if valid else 'invalid_output')
    return check


def tied_coordinate_probes(original):
    """Create legal RNA-only tied-coordinate inputs and a tie-reversing order.

    These are input-semantics fixtures, not simulated biological truth. Every
    count and mask entry is preserved. Opaque unique IDs track columns only.
    """
    groups = []
    for chromosome in np.unique(original['chromosomes']):
        indices = np.flatnonzero(original['chromosomes'] == chromosome)
        groups.extend((int(indices[i]), int(indices[i + 1])) for i in range(0, len(indices) - 1, 2))
    if not groups:
        # Even a two-gene, two-chromosome source can seed a valid artificial
        # same-chromosome probe; there is no biological truth attached to it.
        groups = [(0, 1)]
    starts = {key: value.copy() for key, value in original.items()}
    starts['gene_ids'] = np.asarray(['feature-' + stable_hash(['opaque', i])[:16]
                                     for i in range(original['counts'].shape[1])])
    order = np.arange(original['counts'].shape[1])
    for first, second in groups:
        start = int(original['starts'][first])
        span = max(2, int(max(original['ends'][first], original['ends'][second])) - start)
        starts['chromosomes'][second] = starts['chromosomes'][first]
        starts['starts'][[first, second]] = start
        starts['ends'][first], starts['ends'][second] = start + max(1, span // 2), start + span
        order[first], order[second] = order[second], order[first]
    intervals = {key: value.copy() for key, value in starts.items()}
    for first, second in groups:
        intervals['ends'][first] = intervals['ends'][second]
    cases = {'tied-starts': starts, 'tied-intervals': intervals}
    for name, arrays in list(cases.items()):
        transformed = {key: value.copy() for key, value in arrays.items()}
        for key in ('counts', 'count_mask'):
            transformed[key] = transformed[key][:, order]
        for key in GENE_AXES:
            transformed[key] = transformed[key][order]
        cases[name + '-permuted'] = transformed
    return cases, order, {'pairs': [list(pair) for pair in groups],
                          'scope': 'Synthetic coordinate ties; preserved RNA counts and masks; no biological labels',
                          'opaque_gene_ids': True}


def _bounded_npz(path, *, counts=False):
    """Reject large/unexpected archives before numpy eagerly allocates arrays."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or sum(i.file_size for i in archive.infolist()) > MAX_ARCHIVE_BYTES:
            raise ValueError('Audit NPZ exceeds archive size limit or has duplicate members')
        headers = {}
        for info in archive.infolist():
            if not info.filename.endswith('.npy'):
                raise ValueError('Audit NPZ may contain only numeric or string NPY arrays')
            with archive.open(info) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError('Unsupported audit NPY version')
                expected_bytes = math.prod(shape) * dtype.itemsize
                if (dtype.hasobject or expected_bytes > MAX_ARCHIVE_BYTES
                        or expected_bytes != info.file_size - stream.tell()):
                    raise ValueError('Audit NPY declared size differs from bounded member data')
                headers[info.filename] = shape
        if counts:
            shape = headers['counts.npy']
            if len(shape) != 2 or min(shape) < 2 or int(shape[0]) * int(shape[1]) > MAX_ENTRIES:
                raise ValueError('Audit requires 2D counts with at least two rows/genes and at most one million entries')


def _load_simulation(path):
    meta = read_json(path)
    if meta.get('origin') != 'simulation' or meta.get('real_data') or meta.get('storage_format', 'npz') != 'npz':
        raise ValueError('Semantics audit is restricted to small NPZ simulations; real data is never densified')
    arrays_path = local_file(path.parent, meta['arrays_file'])
    _bounded_npz(arrays_path, counts=True)
    evidence = {str(path): sha256(path), str(arrays_path): sha256(arrays_path)}
    with ObservationReader(path) as observation:
        if (meta.get('count_mask_kind') == 'all_assayed' and 'count_mask' in observation.axes
                and not observation.axes['count_mask'].all()):
            raise ValueError('All-assayed declaration conflicts with stored missing-count mask')
        arrays = {key: observation.axes[key].copy() for key in AXES}
        # read_counts validates integer counts and range. This explicit dense
        # conversion is permitted only after the simulation and size gates.
        arrays['counts'] = observation.read_counts(0, observation.shape[0]).toarray()
        arrays['count_mask'] = observation.read_mask(0, observation.shape[0]).copy()
    if not np.where(arrays['count_mask'], arrays['counts'], 0).any():
        raise ValueError('Audit source needs positive observed counts to test non-vacuous behavior')
    return meta, arrays, evidence


def _export_transport(directory, arrays, meta, contract, *, output_resolution="gene", genes_per_bin=25):
    """Write only approved candidate fields, including genuinely permuted axes."""
    from .binning import build_gene_bins, validate_resolution
    validate_resolution(output_resolution, genes_per_bin, io_contract=contract)
    directory.mkdir(parents=True, exist_ok=False)
    if output_resolution == "bin":
        arrays = dict(arrays, **build_gene_bins(arrays, genes_per_bin))
    if contract in {'npz_v1', 'npz_multimodal_v2'}:
        if contract == 'npz_multimodal_v2':
            from .copykat_capabilities import absent_image_arrays
            arrays = dict(arrays, **absent_image_arrays(len(arrays['spot_ids']), arrays.get('coordinates')))
        path = directory / 'input.npz'
        np.savez_compressed(path, **arrays)
        return path
    if not arrays['count_mask'].all():
        raise ValueError('CSR semantics audit cannot turn unassayed counts into observed zeros')
    np.savez_compressed(directory / 'axes.npz', **{key: arrays[key] for key in AXES})
    matrix = sparse.csr_matrix(arrays['counts'])
    matrix.data.astype('<i8', copy=False).tofile(directory / 'counts_data.bin')
    matrix.indices.astype('<i4', copy=False).tofile(directory / 'counts_indices.bin')
    np.save(directory / 'counts_indptr.npy', matrix.indptr.astype('<i8', copy=False), allow_pickle=False)
    names = ('axes.npz', 'counts_data.bin', 'counts_indices.bin', 'counts_indptr.npy')
    return write_json(directory / 'input.json', {
        'schema_version': '1.0', 'input_format': 'bioalgo_csr_v1', 'shape': list(matrix.shape),
        'nnz': matrix.nnz, 'data_dtype': '<i8', 'indices_dtype': '<i4',
        'files': {name: {'bytes': (directory / name).stat().st_size, 'sha256': sha256(directory / name)} for name in names},
        'axes_file': 'axes.npz', 'data_file': 'counts_data.bin', 'indices_file': 'counts_indices.bin',
        'indptr_file': 'counts_indptr.npy', 'count_mask_kind': 'all_assayed',
        'counts_units': 'integer_gene_counts', 'genome_build': meta['genome_build'],
        'interval_convention': '0-based-half-open', 'information_tier': meta['information_tier'],
        'approved_inputs': 'RNA counts, genomic axes and supplied reference mask only'})


def _read_prediction(raw, input_path, contract, shape, meta, directory, *, output_resolution="gene", genes_per_bin=25):
    if contract in {'npz_v1', 'npz_multimodal_v2'}:
        path = raw / 'predictions.npz'
        _bounded_npz(path)
        with np.load(path, allow_pickle=False) as output:
            signal, calls = output['relative_cna'].copy(), output['callable_mask'].copy()
        if output_resolution == 'bin':
            from .binning import BIN_AXIS_KEYS, validate_bin_axes
            from .artifact_storage import OUTPUT_KEYS
            with np.load(input_path, allow_pickle=False) as inputs:
                mapping = validate_bin_axes(inputs, genes_per_bin)
                target = (shape[0], len(inputs['bin_ids']))
                if (signal.shape != target or calls.shape != target or calls.dtype != bool
                        or not np.issubdtype(signal.dtype, np.floating)
                        or not np.isfinite(signal[calls]).all()):
                    raise ValueError('Invalid compact bin prediction shape, dtype or values')
                with np.load(path, allow_pickle=False) as output:
                    if not set(output.files) <= OUTPUT_KEYS:
                        raise ValueError('Candidate may not replace host bin axes')
                mask = inputs['count_mask']
                observed = np.zeros(target, dtype=bool)
                for column, index in enumerate(mapping):
                    observed[:, index] |= mask[:, column]
                depth = np.any((inputs['counts'] > 0) & mask, axis=1)
                if np.any(calls & ~observed) or np.any(calls[~depth]):
                    raise ValueError('Bin calls include unassayed bins or zero-depth spots')
                if shape[0] * shape[1] > MAX_ENTRIES:
                    raise ValueError('Semantic projection exceeds bounded simulation size')
                # Ephemeral probe-only view; never persisted as a gene prediction.
                signal, calls = signal[:, mapping], calls[:, mapping] & mask
        if signal.shape != shape or calls.shape != shape or calls.dtype != bool:
            raise ValueError('Prediction must preserve input shape and have a boolean callable mask')
        if not np.issubdtype(signal.dtype, np.number) or np.iscomplexobj(signal) or not np.isfinite(signal[calls]).all():
            raise ValueError('Called predictions must be real finite numbers')
        return signal, calls, {'predictions.npz': sha256(path)}

    path = raw / 'prediction.json'
    prediction = read_json(path)
    if (prediction.get('input_sha256') != sha256(input_path)
            or prediction.get('prediction_format') != 'bioalgo_relative_cna_v1'
            or prediction.get('signal_units') != 'log2_relative_expression'
            or set(prediction.get('files', {})) != set(FILES)):
        raise ValueError('Sparse prediction contract or input identity mismatch')
    # BlockPredictionReader verifies all binary hashes, retained indices, shapes,
    # masks and finite called values. Its observation adapter here describes a
    # *transport probe*, not a sorted canonical biological observation. No output
    # produced here can masquerade as an eligible real benchmark prediction.
    probe = write_json(directory / 'transport_probe.json', {
        'id': 'semantics-probe', 'genome_build': meta['genome_build'], 'shape': list(shape),
        'input_sha256': sha256(input_path), 'scope': 'Small simulated input semantics only'})
    adapter = dict(prediction, observation_id='semantics-probe', observation_manifest_sha256=sha256(probe),
                   genome_build=meta['genome_build'])
    # Keep binary files beside their manifest without modifying candidate output.
    view = directory / 'validated_transport'
    view.mkdir()
    for name in FILES:
        source = local_file(raw, name)
        if source.stat().st_size > MAX_ARCHIVE_BYTES:
            raise ValueError('Sparse prediction file exceeds audit size limit')
        if name.endswith('.npy'):
            # Guard hostile/truncated NPY shape headers before the shared reader
            # loads index arrays on the host. Byte length alone is insufficient.
            with source.open('rb') as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    index_shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    index_shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError('Unsupported index NPY version')
                bound = shape[0] if name == 'observation_indices.npy' else shape[1]
                if (len(index_shape) != 1 or index_shape[0] > bound
                        or not np.issubdtype(dtype, np.integer)
                        or index_shape[0] * dtype.itemsize != source.stat().st_size - stream.tell()):
                    raise ValueError('Sparse prediction indices exceed input axes or declared file size')
        shutil.copyfile(source, view / name)
    manifest = write_json(view / 'manifest.json', adapter)
    observation = SimpleNamespace(path=probe, shape=shape, manifest=read_json(probe))
    signal, calls = np.full(shape, np.nan, dtype=np.float32), np.zeros(shape, dtype=bool)
    with BlockPredictionReader(manifest, observation) as reader:
        for rows, values, mask in reader.blocks(64):
            signal[np.ix_(rows, reader.genes)] = values
            calls[np.ix_(rows, reader.genes)] = mask
    hashes = {'prediction.json': sha256(path)}
    hashes.update({name: sha256(raw / name) for name in FILES})
    return signal, calls, hashes


def _execute_case(directory, arrays, meta, candidate, *, image, timeout):
    """Docker only; neither truth paths nor host credentials enter workspace."""
    directory.mkdir(parents=True, exist_ok=False)
    positive_depth = ((arrays['counts'] > 0) & arrays['count_mask']).any(axis=1)
    record = {'status': 'running', 'candidate_sha256': candidate['code_sha256'],
              'shape': list(arrays['counts'].shape), 'truth_used': False, 'api_calls': 0,
              'reference_spots': int(arrays['reference_mask'].sum()),
              'positive_depth_reference_spots': int((arrays['reference_mask'] & positive_depth).sum())}
    prediction = None
    try:
        workspace = directory / 'workspace'
        contract = candidate['io_contract']
        resolution = ({'output_resolution': 'bin', 'genes_per_bin': candidate.get('genes_per_bin', 25)}
                      if candidate.get('output_resolution', 'gene') == 'bin' else {})
        input_path = _export_transport(workspace, arrays, meta, contract, **resolution)
        record['input_sha256'] = sha256(input_path)
        record['input_files'] = {p.name: sha256(p) for p in sorted(workspace.iterdir())}
        shutil.copyfile(candidate['code_artifact'], workspace / 'candidate.py')
        if sha256(workspace / 'candidate.py') != candidate['code_sha256']:
            raise ValueError('Candidate changed before semantics execution')
        registry = EnvironmentRegistry(directory / 'environments.json')
        registry.register(EnvironmentSpec(id='semantics-candidate', kind='docker', image=image))
        runner = JobRunner(directory / 'jobs', registry)
        raw_output = '{output}' if contract == 'bioalgo_csr_v1' else '{output}/predictions.npz'
        expected = ['prediction.json', *FILES] if contract == 'bioalgo_csr_v1' else ['predictions.npz']
        job = runner.submit_job('semantics-candidate', workspace, 'candidate.py',
            args=['--input', '{workspace}/' + input_path.name, '--output', raw_output, *candidate['arguments']],
            expected_artifacts=expected, job_id='candidate', timeout=timeout)
        job = runner.wait_until_terminal(job['id'], observation_seconds=min(30, timeout + 15))
        record['job'] = job
        if job['status'] != 'completed':
            raise ValueError('Candidate execution ' + job['status'])
        signal, calls, hashes = _read_prediction(Path(job['output_dir']), input_path, contract,
                                                 arrays['counts'].shape, meta, directory, **resolution)
        record.update(status='completed', output_files=hashes, called_entries=int(calls.sum()))
        prediction = signal, calls
    except UnresolvedJobError as exc:
        record.update(status='unresolved', job=exc.job, reason=str(exc))
        write_json(directory / 'case.json', record)
        raise
    except Exception as exc:
        record.update(status='failed', reason=redact(exc), error_type=type(exc).__name__)
    write_json(directory / 'case.json', record)
    return record, prediction


def _comparison(left, right):
    if left is None or right is None:
        return {'status': 'failed', 'reason': 'Required execution or output validation failed', 'common_called_entries': 0}
    signal_a, mask_a = left
    signal_b, mask_b = right
    common = mask_a & mask_b
    n_common = int(common.sum())
    maximum = float(np.max(np.abs(signal_a[common].astype(float) - signal_b[common].astype(float)))) if n_common else None
    masks_equal = bool(np.array_equal(mask_a, mask_b))
    passed = masks_equal and n_common > 0 and maximum <= ATOL
    return {'status': 'passed' if passed else 'failed', 'callable_masks_equal': masks_equal,
            'common_called_entries': n_common, 'max_common_prediction_difference': maximum,
            'absolute_tolerance': ATOL, 'relative_tolerance': 0,
            'reason': None if passed else 'Requires equal masks and at least one common finite prediction within tolerance'}


def audit_semantics(root, candidate, observation_manifest, output, image, timeout=120, *, deadline=None):
    """Run frozen-code metamorphic checks, persist evidence, and return a verdict.

    The source must be a small simulation, even when the eventual deployment
    uses real CSR data. CSR candidates must explicitly declare NPZ-to-CSR
    conversion. Missingness checks remain not_applicable for that all-assayed
    contract; they are never reported as passed. A failed candidate receives a
    failed result rather than an exception. Invalid audit configuration raises.
    """
    if deadline is not None:
        deadline.remaining()
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not np.isfinite(timeout) or not 0 < timeout <= 3600):
        raise ValueError('Audit timeout must be finite and between zero and 3600 seconds')
    if not isinstance(image, str) or not re.fullmatch(r'sha256:[a-f0-9]{64}', image):
        raise ValueError('Semantics audit requires a content-addressed Docker image')
    root = Path(root).resolve()
    candidate = validate_candidates(root, [candidate])[0]
    observation_path = project_path(root, observation_manifest)
    if observation_path.is_dir():
        observation_path /= 'manifest.json'
    meta, original, source_hashes = _load_simulation(observation_path)
    if candidate['io_contract'] == 'npz_multimodal_v2':
        with np.load(local_file(observation_path.parent, meta['arrays_file']), allow_pickle=False) as source:
            original['coordinates'] = source['coordinates'].copy()
    issue = candidate_input_issue(meta, candidate)
    if issue:
        raise ValueError(issue)
    if candidate['io_contract'] == 'bioalgo_csr_v1' and not original['count_mask'].all():
        raise ValueError('CSR semantics audit requires an all-assayed source simulation')
    if meta.get('information_tier') not in {'rna_reference_free', 'reference_free', 'rna_supplied_reference', 'supplied_reference'}:
        raise ValueError('Explicit RNA-only information tier required')
    reference_cases, reference_metadata = reference_edge_probes(original)
    output = project_path(root, output)
    output.mkdir(parents=True, exist_ok=False)
    permutation = np.random.default_rng(1729).permutation(original['counts'].shape[1])
    if np.array_equal(permutation, np.arange(len(permutation))):
        permutation = np.roll(permutation, 1)
    inverse = np.argsort(permutation)
    np.save(output / 'gene_permutation.npy', permutation, allow_pickle=False)
    positive_rows = np.flatnonzero(((original['counts'] > 0) & original['count_mask']).any(axis=1))
    zero_rows = [int(positive_rows[0])]
    # Exercise a supplied reference and a non-reference row when both exist.
    for is_reference in (True, False):
        eligible = positive_rows[original['reference_mask'][positive_rows] == is_reference]
        if len(eligible) and int(eligible[0]) not in zero_rows:
            zero_rows.append(int(eligible[0]))
    cases = {'original': original}
    cases['zero-depth'] = {key: value.copy() for key, value in original.items()}
    cases['zero-depth']['counts'][zero_rows] = 0
    cases['permuted'] = {key: value.copy() for key, value in original.items()}
    for key in ('counts', 'count_mask'):
        cases['permuted'][key] = cases['permuted'][key][:, permutation]
    for key in GENE_AXES:
        cases['permuted'][key] = cases['permuted'][key][permutation]
    tied_cases, tied_order, tied_metadata = tied_coordinate_probes(original)
    cases.update(tied_cases)
    np.save(output / 'tied_gene_permutation.npy', tied_order, allow_pickle=False)
    if candidate['io_contract'] in {'npz_v1', 'npz_multimodal_v2'}:
        for name, value in [('masked-zero', 0), ('masked-large', 1_000_000)]:
            cases[name] = {key: item.copy() for key, item in original.items()}
            cases[name]['count_mask'][:, ::7] = False
            cases[name]['counts'][~cases[name]['count_mask']] = value
    cases['all-zero'] = {key: value.copy() for key, value in original.items()}
    cases['all-zero']['counts'][:] = 0
    cases.update(reference_cases)
    result = {'schema_version': '1.2', 'status': 'running', 'candidate': candidate,
        'candidate_sha256': candidate['code_sha256'], 'image': image, 'timeout_seconds': timeout,
        'truth_used': False, 'api_calls': 0, 'source_files': source_hashes,
        'shape': list(original['counts'].shape), 'checks': {}, 'cases': {},
        'gene_permutation_sha256': sha256(output / 'gene_permutation.npy'),
        'tied_gene_permutation_sha256': sha256(output / 'tied_gene_permutation.npy'),
        'tied_coordinate_probes': tied_metadata,
        'reference_edge_probes': reference_metadata,
        'zeroed_rows': zero_rows, 'scope': 'Small simulated RNA-only input semantics; no biological performance claim',
        'limitations': ['One deterministic perturbation per check; not exhaustive verification',
                       'Reference scarcity probes check valid inference or explicit abstention, not prediction accuracy',
                       'Passing input semantics does not establish scientific accuracy or exclude malicious hardcoding']}
    write_json(output / 'result.json', result)
    predictions = {}
    for name, arrays in cases.items():
        case_timeout = deadline.execution_timeout(timeout) if deadline is not None else timeout
        record, predictions[name] = _execute_case(output / name, arrays, meta, candidate, image=image, timeout=case_timeout)
        result['cases'][name] = dict(record, case_sha256=sha256(output / name / 'case.json'))
        write_json(output / 'result.json', result)
    checks = result['checks']
    checks['execution'] = {'status': 'passed' if all(c['status'] == 'completed' for c in result['cases'].values()) else 'failed',
                           'failed_cases': [name for name, case in result['cases'].items() if case['status'] != 'completed']}
    for case_name, check_name in [('no-reference', 'no_reference_valid_output'),
                                  ('single-reference', 'single_reference_valid_output')]:
        checks[check_name] = _reference_output_check(cases[case_name], predictions[case_name])
    for name, case_name, rows in [('zero_depth_abstention', 'zero-depth', zero_rows),
                                  ('all_zero_input_abstention', 'all-zero', slice(None))]:
        prediction = predictions[case_name]
        called = int(prediction[1][rows].sum()) if prediction is not None else None
        checks[name] = {'status': 'passed' if called == 0 else 'failed', 'called_entries_in_zero_rows': called}
    permuted = predictions['permuted']
    restored = (permuted[0][:, inverse], permuted[1][:, inverse]) if permuted is not None else None
    checks['gene_permutation_equivariance'] = _comparison(predictions['original'], restored)
    tied_inverse = np.argsort(tied_order)
    for name, check in [('tied-starts', 'tied_start_permutation_equivariance'),
                         ('tied-intervals', 'tied_interval_permutation_equivariance')]:
        permuted = predictions[name + '-permuted']
        restored = (permuted[0][:, tied_inverse], permuted[1][:, tied_inverse]) if permuted is not None else None
        checks[check] = _comparison(predictions[name], restored)
    if candidate['io_contract'] in {'npz_v1', 'npz_multimodal_v2'}:
        checks['masked_count_invariance'] = _comparison(predictions['masked-zero'], predictions['masked-large'])
        mask_outputs = [predictions[name] for name in ('masked-zero', 'masked-large')]
        counts = [int(p[1][~cases['masked-zero']['count_mask']].sum()) if p is not None else None for p in mask_outputs]
        checks['masked_entries_uncallable'] = {'status': 'passed' if counts == [0, 0] else 'failed',
                                               'called_unassayed_entries': counts}
    else:
        for name in ('masked_count_invariance', 'masked_entries_uncallable'):
            checks[name] = {'status': 'not_applicable', 'reason': 'bioalgo_csr_v1 supports all_assayed only; missingness was not tested'}
        result['limitations'].append('CSR mask invariance and missing-entry abstention are not applicable and were not passed')
    try:
        unchanged = (all(sha256(name) == digest for name, digest in source_hashes.items())
                     and sha256(candidate['code_artifact']) == candidate['code_sha256'])
        checks['frozen_inputs'] = {'status': 'passed' if unchanged else 'failed'}
    except OSError as exc:
        checks['frozen_inputs'] = {'status': 'failed', 'reason': redact(exc)}
    result['status'] = 'passed' if all(c['status'] in {'passed', 'not_applicable'} for c in checks.values()) else 'failed'
    result['execution_failures'] = len(checks['execution']['failed_cases'])
    result['evidence_sha256'] = stable_hash({'checks': checks, 'cases': result['cases'], 'source_files': source_hashes})
    write_json(output / 'result.json', result)
    return result
