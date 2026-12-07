"""Semantic decisions with isolated execution mocked; no live model assertions."""
from pathlib import Path
from io import BytesIO
import zipfile

import numpy as np
import pytest
from scipy import sparse

from bioalgo import autonomous_semantics as semantics
from bioalgo.simulation import generate_world
from bioalgo.util import read_json, sha256, write_json


IMAGE = 'sha256:' + 'a' * 64


@pytest.fixture
def audit_input(tmp_path):
    world = generate_world(tmp_path / 'world', 7, 'cna', n_spots=24, n_genes=30)
    source = tmp_path / 'candidate.py'
    source.write_text('raise RuntimeError("Must execute only in Docker")\n')
    candidate = {'id': 'Candidate', 'code_artifact': str(source), 'code_sha256': sha256(source),
                 'origin': 'runtime_api_generated', 'io_contract': 'npz_v1', 'arguments': ['--window', '5']}
    return Path(world['observation_manifest']), candidate


def mock_execution(monkeypatch, *, defect=None, fail_case=None, sparse_subset=False):
    executions = []

    class Runner:
        def __init__(self, output, registry):
            self.output = output
            assert registry.resolve('semantics-candidate').kind == 'docker'

        def submit_job(self, environment, workspace, script, *, args, expected_artifacts, job_id, timeout):
            self.workspace, self.args = workspace, args
            assert args[-2:] == ['--window', '5']
            assert script == 'candidate.py' and timeout == 120
            executions.append(workspace)
            return {'id': job_id, 'status': 'running'}

        def wait_until_terminal(self, job_id, observation_seconds):
            assert observation_seconds == 30
            case = self.workspace.parent.name
            output = self.output / 'raw'
            output.mkdir(parents=True)
            if case == fail_case:
                return {'id': job_id, 'status': 'failed', 'output_dir': str(output)}
            csr = (self.workspace / 'input.json').exists()
            if csr:
                path = self.workspace / 'input.json'
                manifest = read_json(path)
                assert set(p.name for p in self.workspace.iterdir()) == {
                    'input.json', 'axes.npz', 'counts_data.bin', 'counts_indices.bin', 'counts_indptr.npy', 'candidate.py'}
                with np.load(self.workspace / 'axes.npz', allow_pickle=False) as axes:
                    arrays = {key: axes[key] for key in axes.files}
                for name, record in manifest['files'].items():
                    assert record['sha256'] == sha256(self.workspace / name)
                assert set(arrays) == set(semantics.AXES)
                data = np.fromfile(self.workspace / 'counts_data.bin', dtype='<i8')
                indices = np.fromfile(self.workspace / 'counts_indices.bin', dtype='<i4')
                ptr = np.load(self.workspace / 'counts_indptr.npy', allow_pickle=False)
                arrays['counts'] = sparse.csr_matrix((data, indices, ptr), shape=manifest['shape']).toarray()
                arrays['count_mask'] = np.ones(manifest['shape'], dtype=bool)
            else:
                path = self.workspace / 'input.npz'
                assert set(p.name for p in self.workspace.iterdir()) == {'input.npz', 'candidate.py'}
                with np.load(path, allow_pickle=False) as source:
                    arrays = {key: source[key] for key in source.files}
                assert set(arrays) == set(semantics.AXES) | {'counts', 'count_mask'}
            count_mask = arrays['count_mask']
            effective = np.where(count_mask, arrays['counts'], 0)
            signal = np.log2(effective + 1).astype(np.float32)
            mask = (effective.sum(axis=1) > 0)[:, None] & count_mask
            if defect == 'abstain':
                mask[:] = False
            elif defect == 'column_position':
                signal += np.arange(signal.shape[1], dtype=np.float32)[None, :]
            elif defect == 'mask_counts':
                signal += np.log2(arrays['counts'].sum(axis=1) + 1)[:, None]
            elif defect == 'mask_callability':
                mask[:] = (effective.sum(axis=1) > 0)[:, None]
            elif defect == 'zero_depth' and case == 'zero-depth':
                mask[:] = count_mask
            elif defect == 'all_zero' and case == 'all-zero':
                mask[:] = count_mask
            elif defect == 'nan':
                signal[mask] = np.nan
            elif defect in {'stable_starts', 'stable_intervals', 'tie_mask'}:
                # Deliberately broken fixture: stable sorting makes a gene's
                # position depend on the incoming order of equal coordinates.
                for chromosome in np.unique(arrays['chromosomes']):
                    columns = np.flatnonzero(arrays['chromosomes'] == chromosome)
                    if defect == 'stable_intervals':
                        local = np.lexsort((arrays['ends'][columns], arrays['starts'][columns]))
                    else:
                        local = np.argsort(arrays['starts'][columns], kind='stable')
                    columns = columns[local]
                    if defect == 'tie_mask':
                        mask[:, columns[::2]] = False
                    else:
                        signal[:, columns] += np.arange(len(columns), dtype=np.float32)
            if not csr:
                if defect == 'mask_dtype':
                    mask = mask.astype(np.uint8)
                np.savez_compressed(output / 'predictions.npz', relative_cna=signal, callable_mask=mask)
            else:
                rows = np.arange(signal.shape[0], dtype=np.int64)
                genes = np.arange(signal.shape[1], dtype=np.int64)
                if sparse_subset:
                    # Omit a row, retaining enough calls for a genuine comparison.
                    rows = rows[1:]
                signal = signal[np.ix_(rows, genes)]
                mask = mask[np.ix_(rows, genes)]
                if defect == 'bad_sparse_mask':
                    mask = mask.astype(np.uint8) * 2
                signal.astype('<f4').tofile(output / 'relative_cna.bin')
                mask.astype('u1').tofile(output / 'callable_mask.bin')
                np.save(output / 'observation_indices.npy', rows, allow_pickle=False)
                np.save(output / 'gene_indices.npy', genes, allow_pickle=False)
                if defect == 'index_header':
                    with (output / 'observation_indices.npy').open('wb') as stream:
                        np.lib.format.write_array_header_1_0(stream, {'descr': '<i8', 'fortran_order': False,
                                                                   'shape': (10**9,)})
                files = {name: {'bytes': (output / name).stat().st_size, 'sha256': sha256(output / name)} for name in semantics.FILES}
                write_json(output / 'prediction.json', {'prediction_format': 'bioalgo_relative_cna_v1',
                    'input_sha256': 'b' * 64 if defect == 'wrong_input' else sha256(path),
                    'signal_units': 'log2_relative_expression', 'shape': list(signal.shape), 'files': files})
                if defect == 'tamper':
                    (output / 'relative_cna.bin').write_bytes(b'bad')
            return {'id': job_id, 'status': 'completed', 'output_dir': str(output)}

    monkeypatch.setattr(semantics, 'JobRunner', Runner)
    return executions


def run(tmp_path, audit_input, **kwargs):
    observation, candidate = audit_input
    return semantics.audit_semantics(tmp_path, candidate, observation, tmp_path / 'audit', IMAGE, **kwargs)


def test_dense_truth_free_probe_passes_and_input_order_is_really_changed(tmp_path, audit_input, monkeypatch):
    executions = mock_execution(monkeypatch)
    obs, candidate = audit_input
    # A missing truth file is harmless because the audit never reads it.
    truth = obs.parent.parent / 'truth' / 'manifest.json'
    if truth.exists():
        truth.unlink()
    result = run(tmp_path, audit_input)
    assert result['status'] == 'passed' and not result['truth_used'] and result['api_calls'] == 0
    assert len(executions) == 12 and all(check['status'] == 'passed' for check in result['checks'].values())
    assert result['candidate_sha256'] == candidate['code_sha256']
    assert result == read_json(tmp_path / 'audit/result.json')
    for name, case in result['cases'].items():
        assert case['case_sha256'] == sha256(tmp_path / 'audit' / name / 'case.json')
        assert case['input_files'] and case['output_files']
    with np.load(tmp_path / 'audit/original/workspace/input.npz', allow_pickle=False) as original:
        with np.load(tmp_path / 'audit/permuted/workspace/input.npz', allow_pickle=False) as permuted:
            order = np.load(tmp_path / 'audit/gene_permutation.npy', allow_pickle=False)
            assert not np.array_equal(order, np.arange(len(order)))
            for key in semantics.GENE_AXES:
                np.testing.assert_array_equal(permuted[key], original[key][order])
            np.testing.assert_array_equal(permuted['counts'], original['counts'][:, order])


@pytest.mark.parametrize('defect,check', [
    ('abstain', 'gene_permutation_equivariance'),
    ('column_position', 'gene_permutation_equivariance'),
    ('mask_counts', 'masked_count_invariance'),
    ('mask_callability', 'masked_entries_uncallable'),
    ('zero_depth', 'zero_depth_abstention'),
    ('all_zero', 'all_zero_input_abstention'),
    ('nan', 'execution'), ('mask_dtype', 'execution'),
])
def test_false_successes_are_rejected(tmp_path, audit_input, monkeypatch, defect, check):
    mock_execution(monkeypatch, defect=defect)
    result = run(tmp_path, audit_input)
    assert result['status'] == 'failed' and result['checks'][check]['status'] == 'failed'
    if defect == 'abstain':
        assert result['checks']['gene_permutation_equivariance']['common_called_entries'] == 0
        assert result['checks']['masked_count_invariance']['status'] == 'failed'


def test_execution_failure_is_retained_without_preventing_other_checks(tmp_path, audit_input, monkeypatch):
    executions = mock_execution(monkeypatch, fail_case='permuted')
    result = run(tmp_path, audit_input)
    assert result['status'] == 'failed' and result['execution_failures'] == 1
    assert result['cases']['permuted']['status'] == 'failed' and len(executions) == 12
    assert result['checks']['masked_count_invariance']['status'] == 'passed'


@pytest.mark.parametrize('subset', [False, True])
def test_sparse_probe_restores_retention_and_reports_mask_checks_not_applicable(tmp_path, audit_input, monkeypatch, subset):
    audit_input[1].update(io_contract='bioalgo_csr_v1', observation_conversion='npz_to_csr')
    executions = mock_execution(monkeypatch, sparse_subset=subset)
    result = run(tmp_path, audit_input)
    assert result['status'] == 'passed' and len(executions) == 10
    assert result['checks']['gene_permutation_equivariance']['status'] == 'passed'
    for check in ('masked_count_invariance', 'masked_entries_uncallable'):
        assert result['checks'][check]['status'] == 'not_applicable'
    assert 'masked-zero' not in result['cases']


@pytest.mark.parametrize('defect', ['wrong_input', 'bad_sparse_mask', 'tamper', 'abstain', 'index_header'])
def test_sparse_invalid_output_or_vacuous_calls_fail(tmp_path, audit_input, monkeypatch, defect):
    audit_input[1].update(io_contract='bioalgo_csr_v1', observation_conversion='npz_to_csr')
    mock_execution(monkeypatch, defect=defect)
    result = run(tmp_path, audit_input)
    assert result['status'] == 'failed'
    if defect != 'abstain':
        assert result['execution_failures'] > 0


def test_no_real_or_large_input_loading(tmp_path, audit_input, monkeypatch):
    obs, _ = audit_input
    meta = read_json(obs)
    write_json(obs, dict(meta, origin='real', real_data=True))
    monkeypatch.setattr(semantics, 'ObservationReader', lambda *a: pytest.fail('Must reject before eager loading'))
    with pytest.raises(ValueError, match='small NPZ simulations'):
        run(tmp_path, audit_input)
    write_json(obs, meta)
    monkeypatch.setattr(semantics, 'MAX_ENTRIES', 10)
    with pytest.raises(ValueError, match='one million entries'):
        run(tmp_path, audit_input)
    assert not (tmp_path / 'audit').exists()


def test_csr_missingness_and_undeclared_conversion_are_not_erased(tmp_path, audit_input, monkeypatch):
    obs, candidate = audit_input
    candidate['io_contract'] = 'bioalgo_csr_v1'
    monkeypatch.setattr(semantics, 'JobRunner', lambda *a: pytest.fail('Must not execute'))
    with pytest.raises(ValueError, match='declared npz_to_csr'):
        run(tmp_path, audit_input)
    candidate['observation_conversion'] = 'npz_to_csr'
    meta = read_json(obs)
    arrays_path = obs.parent / meta['arrays_file']
    with np.load(arrays_path, allow_pickle=False) as arrays:
        values = {key: arrays[key] for key in arrays.files}
    values['count_mask'][1, 1] = False
    np.savez_compressed(arrays_path, **values)
    meta['arrays_sha256'] = sha256(arrays_path)
    write_json(obs, meta)
    with pytest.raises(ValueError, match='all-assayed source'):
        run(tmp_path, audit_input)


@pytest.mark.parametrize('timeout', [0, -1, True, float('inf'), float('nan'), 3601])
def test_invalid_time_budget_rejected(tmp_path, audit_input, timeout):
    with pytest.raises(ValueError, match='Audit timeout'):
        run(tmp_path, audit_input, timeout=timeout)


def test_mutable_image_and_source_change_rejected(tmp_path, audit_input):
    obs, candidate = audit_input
    with pytest.raises(ValueError, match='content-addressed'):
        semantics.audit_semantics(tmp_path, candidate, obs, tmp_path / 'audit', 'latest')
    Path(candidate['code_artifact']).write_text('changed')
    with pytest.raises(ValueError, match='frozen hash'):
        run(tmp_path, audit_input)


def test_existing_output_is_never_replaced(tmp_path, audit_input, monkeypatch):
    (tmp_path / 'audit').mkdir()
    evidence = tmp_path / 'audit/result.json'
    evidence.write_text('historical result')
    monkeypatch.setattr(semantics, 'JobRunner', lambda *a: pytest.fail('No overwrite'))
    with pytest.raises(FileExistsError):
        run(tmp_path, audit_input)
    assert evidence.read_text() == 'historical result'


def test_forged_large_array_header_rejected_before_numpy_loading(tmp_path, audit_input, monkeypatch):
    obs, _ = audit_input
    meta = read_json(obs)
    array_path = obs.parent / meta['arrays_file']
    member = BytesIO()
    np.lib.format.write_array_header_1_0(member, {'descr': '<i8', 'fortran_order': False, 'shape': (10**9, 30)})
    with zipfile.ZipFile(array_path, 'w') as archive:
        archive.writestr('counts.npy', member.getvalue())
    monkeypatch.setattr(semantics, 'ObservationReader', lambda *a: pytest.fail('Do not allocate forged shape'))
    with pytest.raises(ValueError, match='declared size'):
        run(tmp_path, audit_input)


def test_source_mutation_at_end_invalidates_otherwise_passing_checks(tmp_path, audit_input, monkeypatch):
    mock_execution(monkeypatch)
    real_execute = semantics._execute_case
    def execute(directory, *args, **kwargs):
        outcome = real_execute(directory, *args, **kwargs)
        if directory.name == 'all-zero':
            Path(audit_input[1]['code_artifact']).unlink()
        return outcome
    monkeypatch.setattr(semantics, '_execute_case', execute)
    result = run(tmp_path, audit_input)
    assert result['status'] == 'failed'
    assert result['checks']['frozen_inputs']['status'] == 'failed'
    assert result['checks']['gene_permutation_equivariance']['status'] == 'passed'


def test_sparse_original_transport_matches_production_exporter(tmp_path, audit_input, monkeypatch):
    from bioalgo.sparse_inputs import export_sparse_candidate_inputs
    obs, candidate = audit_input
    candidate.update(io_contract='bioalgo_csr_v1', observation_conversion='npz_to_csr')
    mock_execution(monkeypatch)
    result = run(tmp_path, audit_input)
    assert result['status'] == 'passed'
    expected_path = export_sparse_candidate_inputs(obs, tmp_path / 'expected')
    actual = read_json(tmp_path / 'audit/original/workspace/input.json')
    expected = read_json(expected_path)
    assert actual == expected


def test_all_assayed_declaration_cannot_hide_stored_missingness(tmp_path, audit_input, monkeypatch):
    obs, candidate = audit_input
    meta = read_json(obs)
    arrays_path = obs.parent / meta['arrays_file']
    with np.load(arrays_path, allow_pickle=False) as arrays:
        values = {key: arrays[key] for key in arrays.files}
    values['count_mask'][0, 0] = False
    np.savez_compressed(arrays_path, **values)
    meta.update(count_mask_kind='all_assayed', arrays_sha256=sha256(arrays_path))
    write_json(obs, meta)
    monkeypatch.setattr(semantics, 'JobRunner', lambda *a: pytest.fail('Do not erase missingness'))
    with pytest.raises(ValueError, match='conflicts with stored'):
        run(tmp_path, audit_input)


def test_tied_probes_are_valid_and_only_alter_coordinates_and_opaque_ids(tmp_path, audit_input):
    from bioalgo.observations import ObservationReader
    obs, _ = audit_input
    metadata, original, _ = semantics._load_simulation(obs)
    cases, order, description = semantics.tied_coordinate_probes(original)
    assert description['pairs'] and not np.array_equal(order, np.arange(len(order)))
    with np.load(obs.parent / metadata['arrays_file'], allow_pickle=False) as source:
        coordinates = source['coordinates']
    for name in ('tied-starts', 'tied-intervals'):
        arrays = cases[name]
        assert len(set(arrays['gene_ids'])) == len(arrays['gene_ids'])
        assert all(g.startswith('feature-') for g in arrays['gene_ids'])
        np.testing.assert_array_equal(arrays['counts'], original['counts'])
        np.testing.assert_array_equal(arrays['count_mask'], original['count_mask'])
        for first, second in description['pairs']:
            assert arrays['chromosomes'][first] == arrays['chromosomes'][second]
            assert arrays['starts'][first] == arrays['starts'][second]
            assert arrays['gene_ids'][first] != arrays['gene_ids'][second]
            assert (arrays['ends'][first] == arrays['ends'][second]) == (name == 'tied-intervals')
            assert order[first] == second and order[second] == first
        destination = tmp_path / name
        destination.mkdir()
        np.savez_compressed(destination / 'observations.npz', **arrays, coordinates=coordinates)
        manifest = write_json(destination / 'manifest.json', dict(metadata, arrays_file='observations.npz'))
        with ObservationReader(manifest) as reader:
            assert reader.shape == original['counts'].shape
        inverse = np.argsort(order)
        for key in ('counts', 'count_mask'):
            np.testing.assert_array_equal(cases[name + '-permuted'][key][:, inverse], arrays[key])
        for key in semantics.GENE_AXES:
            np.testing.assert_array_equal(cases[name + '-permuted'][key][inverse], arrays[key])


@pytest.mark.parametrize('contract', ['npz_v1', 'bioalgo_csr_v1'])
@pytest.mark.parametrize('defect', ['stable_starts', 'stable_intervals', 'tie_mask'])
def test_unique_start_success_does_not_hide_tied_coordinate_failure(tmp_path, audit_input, monkeypatch, contract, defect):
    audit_input[1]['io_contract'] = contract
    if contract == 'bioalgo_csr_v1':
        audit_input[1]['observation_conversion'] = 'npz_to_csr'
    mock_execution(monkeypatch, defect=defect)
    result = run(tmp_path, audit_input)
    assert result['checks']['gene_permutation_equivariance']['status'] == 'passed'
    assert result['checks']['tied_interval_permutation_equivariance']['status'] == 'failed'
    assert result['checks']['tied_start_permutation_equivariance']['status'] == ('passed' if defect == 'stable_intervals' else 'failed')
    assert result['status'] == 'failed'
    if defect == 'tie_mask':
        assert result['checks']['tied_interval_permutation_equivariance']['callable_masks_equal'] is False


def test_release_verifier_replays_twelve_cases_and_rejects_legacy_case_set(tmp_path, audit_input, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location('release_audit_under_test',
        Path(__file__).resolve().parents[1] / 'scripts/audit_autonomous_release.py')
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    mock_execution(monkeypatch)
    result = run(tmp_path, audit_input)
    validator = release.Audit(tmp_path, tmp_path, tmp_path / 'verification')
    validator.stages['round-001-semantics'] = {'directory': str(tmp_path)}
    monkeypatch.setattr(validator, 'stage', lambda *args: result)
    monkeypatch.setattr(validator, 'verify_job', lambda job, *args: Path(job['output_dir']) / 'predictions.npz')
    validator.semantics('round-001', result['candidate'], IMAGE)
    assert validator.checks['semantics']['probes'] == 12
    assert all(validator.checks['semantics']['recomputed_checks'].values())
    result['schema_version'] = '1.0'
    for name in list(result['cases']):
        if name.startswith('tied-'):
            del result['cases'][name]
    write_json(tmp_path / 'audit/result.json', result)
    with pytest.raises(ValueError, match='twelve NPZ'):
        validator.semantics('round-001', result['candidate'], IMAGE)
