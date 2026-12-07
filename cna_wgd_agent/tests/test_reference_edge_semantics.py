"""Reference scarcity probes test output validity, without an accuracy oracle."""
from pathlib import Path
import os

import numpy as np
import pytest

from bioalgo import autonomous_semantics as semantics
from bioalgo.util import read_json, sha256, write_json
from test_autonomous_semantics import IMAGE, audit_input, mock_execution, run


EDGE_CASES = ('no-reference', 'single-reference')


def _edit_observation(observation, change):
    metadata = read_json(observation)
    path = observation.parent / metadata['arrays_file']
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    change(arrays)
    np.savez_compressed(path, **arrays)
    metadata.update(arrays_sha256=sha256(path), count_mask_kind='explicit')
    write_json(observation, metadata)
    return arrays


def _modify_edge_outputs(monkeypatch, mode, case=None):
    """Modify candidate bytes before the actual format/schema readers run."""
    original_read = semantics._read_prediction

    def read(raw, input_path, contract, shape, meta, directory):
        if directory.name in EDGE_CASES and (case is None or directory.name == case):
            if contract == 'npz_v1':
                with np.load(raw / 'predictions.npz', allow_pickle=False) as archive:
                    signal, mask = archive['relative_cna'].copy(), archive['callable_mask'].copy()
                if mode == 'abstain':
                    mask[:] = False
                    signal[:] = np.nan  # NaN is permitted only outside called entries.
                elif mode == 'nan':
                    signal[mask] = np.nan
                elif mode == 'shape':
                    signal = signal[:, :-1]
                elif mode == 'mask_dtype':
                    mask = mask.astype(np.uint8)
                elif mode == 'zero_depth':
                    mask[0, 0] = True
                elif mode == 'missing':
                    mask[1, 1] = True
                np.savez_compressed(raw / 'predictions.npz', relative_cna=signal, callable_mask=mask)
            else:
                assert mode == 'abstain'
                np.zeros(shape, dtype='u1').tofile(raw / 'callable_mask.bin')
                np.full(shape, np.nan, dtype='<f4').tofile(raw / 'relative_cna.bin')
                manifest = read_json(raw / 'prediction.json')
                for name in ('relative_cna.bin', 'callable_mask.bin'):
                    manifest['files'][name] = {'bytes': (raw / name).stat().st_size,
                                               'sha256': sha256(raw / name)}
                write_json(raw / 'prediction.json', manifest)
        return original_read(raw, input_path, contract, shape, meta, directory)

    monkeypatch.setattr(semantics, '_read_prediction', read)


@pytest.mark.parametrize('contract', ['npz_v1', 'bioalgo_csr_v1'])
def test_reference_free_calls_are_accepted_and_only_reference_mask_changes(tmp_path, audit_input, monkeypatch, contract):
    observation, candidate = audit_input
    candidate['io_contract'] = contract
    if contract == 'bioalgo_csr_v1':
        candidate['observation_conversion'] = 'npz_to_csr'
    executions = mock_execution(monkeypatch)
    result = run(tmp_path, audit_input)
    assert result['status'] == 'passed' and result['schema_version'] == '1.2'
    assert len(executions) == (12 if contract == 'npz_v1' else 10)
    _, original, _ = semantics._load_simulation(observation)
    probes = result['reference_edge_probes']
    selected = probes['single_reference_row']
    assert original['reference_mask'][selected]
    assert np.any(original['counts'][selected] * original['count_mask'][selected])
    assert probes['accuracy_evaluated'] is False and probes['truth_used'] is False
    for case, expected_refs, check in [('no-reference', 0, 'no_reference_valid_output'),
                                       ('single-reference', 1, 'single_reference_valid_output')]:
        filename = 'input.npz' if contract == 'npz_v1' else 'axes.npz'
        with np.load(tmp_path / 'audit' / case / 'workspace' / filename, allow_pickle=False) as edge:
            for key in edge.files:
                if key != 'reference_mask':
                    np.testing.assert_array_equal(edge[key], original[key])
            assert edge['reference_mask'].sum() == expected_refs
            if expected_refs:
                assert np.flatnonzero(edge['reference_mask']).tolist() == [selected]
        if contract == 'bioalgo_csr_v1':
            for filename in ('counts_data.bin', 'counts_indices.bin', 'counts_indptr.npy'):
                assert (tmp_path / 'audit' / case / 'workspace' / filename).read_bytes() == (
                    tmp_path / 'audit/original/workspace' / filename).read_bytes()
        assert result['checks'][check]['status'] == 'passed'
        assert result['checks'][check]['behaviour'] == 'valid_inference'
        assert result['checks'][check]['called_entries'] > 0
        assert result['cases'][case]['reference_spots'] == expected_refs
        assert result['cases'][case]['positive_depth_reference_spots'] == expected_refs


@pytest.mark.parametrize('contract', ['npz_v1', 'bioalgo_csr_v1'])
def test_explicit_abstention_under_reference_scarcity_is_valid(tmp_path, audit_input, monkeypatch, contract):
    audit_input[1]['io_contract'] = contract
    if contract == 'bioalgo_csr_v1':
        audit_input[1]['observation_conversion'] = 'npz_to_csr'
    mock_execution(monkeypatch)
    _modify_edge_outputs(monkeypatch, 'abstain')
    result = run(tmp_path, audit_input)
    assert result['status'] == 'passed'
    for key in ('no_reference_valid_output', 'single_reference_valid_output'):
        assert result['checks'][key]['called_entries'] == 0
        assert result['checks'][key]['behaviour'] == 'explicit_abstention'
        assert result['checks'][key]['status'] == 'passed'
    # Unlike edge probes, the main permutation tests still forbid vacuous calls.
    assert result['checks']['gene_permutation_equivariance']['common_called_entries'] > 0


@pytest.mark.parametrize('case', EDGE_CASES)
@pytest.mark.parametrize('defect', ['shape', 'nan', 'mask_dtype', 'zero_depth', 'missing'])
def test_reference_scarcity_does_not_bypass_schema_or_callability_rules(
        tmp_path, audit_input, monkeypatch, case, defect):
    def alter(arrays):
        arrays['counts'][0] = 0
        arrays['count_mask'][1, 1] = False
        arrays['counts'][1, 1] = 1000000
    _edit_observation(audit_input[0], alter)
    mock_execution(monkeypatch)
    _modify_edge_outputs(monkeypatch, defect, case)
    result = run(tmp_path, audit_input)
    check = result['checks'][case.replace('-', '_') + '_valid_output']
    assert result['status'] == 'failed' and check['status'] == 'failed'
    if defect in {'shape', 'nan', 'mask_dtype'}:
        assert check['behaviour'] == 'execution_or_schema_failure'
        assert result['cases'][case]['status'] == 'failed'
    else:
        assert check['behaviour'] == 'invalid_output'
        field = 'called_unassayed_entries' if defect == 'missing' else 'called_entries_in_zero_depth_rows'
        assert check[field] == 1


@pytest.mark.parametrize('case', EDGE_CASES)
def test_reference_case_execution_failure_is_not_misreported_as_abstention(tmp_path, audit_input, monkeypatch, case):
    mock_execution(monkeypatch, fail_case=case)
    result = run(tmp_path, audit_input)
    check = result['checks'][case.replace('-', '_') + '_valid_output']
    assert result['status'] == 'failed' and result['execution_failures'] == 1
    assert check['behaviour'] == 'execution_or_schema_failure'
    assert check['called_entries'] is None


def test_single_reference_uses_an_existing_observed_positive_depth_row(tmp_path, audit_input, monkeypatch):
    def alter(arrays):
        refs = np.flatnonzero(arrays['reference_mask'])
        assert len(refs) >= 2
        arrays['counts'][refs[0]] = 1000000
        arrays['count_mask'][refs[0]] = False  # Hidden counts are not observed depth.
    source = _edit_observation(audit_input[0], alter)
    mock_execution(monkeypatch)
    result = run(tmp_path, audit_input)
    chosen = result['reference_edge_probes']['single_reference_row']
    eligible = np.flatnonzero(source['reference_mask'] & (
        (source['counts'] > 0) & source['count_mask']).any(axis=1))
    assert chosen == eligible[0]
    assert chosen != np.flatnonzero(source['reference_mask'])[0]
    assert result['status'] == 'passed'


@pytest.mark.parametrize('no_references', [False, True])
def test_invalid_audit_source_does_not_invent_a_reference(tmp_path, audit_input, monkeypatch, no_references):
    def alter(arrays):
        if no_references:
            arrays['reference_mask'][:] = False
        else:
            arrays['counts'][arrays['reference_mask']] = 0
    _edit_observation(audit_input[0], alter)
    monkeypatch.setattr(semantics, 'JobRunner', lambda *args: pytest.fail('Reject before execution'))
    with pytest.raises(ValueError, match='positive-depth supplied reference'):
        run(tmp_path, audit_input)
    assert not (tmp_path / 'audit').exists()


DOCKER_FIXTURE = '''import argparse
import numpy as np
p = argparse.ArgumentParser()
p.add_argument('--input')
p.add_argument('--output')
p.add_argument('--abstain', action='store_true')
a = p.parse_args()
with np.load(a.input, allow_pickle=False) as x:
    c = np.where(x['count_mask'], x['counts'], 0)
    mask = x['count_mask'] & (c.sum(axis=1) > 0)[:, None]
    signal = np.log2(c + 1).astype(np.float32)
if a.abstain:
    mask[:] = False
    signal[:] = np.nan
np.savez_compressed(a.output, relative_cna=signal, callable_mask=mask)
'''


@pytest.mark.parametrize('abstain', [False, True])
@pytest.mark.parametrize('case', EDGE_CASES)
def test_actual_docker_reference_edge_fixture(tmp_path, audit_input, abstain, case):
    image = os.environ.get('BIOALGO_REFERENCE_EDGE_DOCKER_IMAGE')
    if not image:
        pytest.skip('Set BIOALGO_REFERENCE_EDGE_DOCKER_IMAGE to run the pinned Docker fixture')
    observation, candidate = audit_input
    metadata, original, _ = semantics._load_simulation(observation)
    original['counts'][0] = 0
    original['count_mask'][1, 1] = False
    original['counts'][1, 1] = 1000000
    arrays = semantics.reference_edge_probes(original)[0][case]
    source = Path(candidate['code_artifact'])
    source.write_text(DOCKER_FIXTURE)
    candidate.update(code_sha256=sha256(source), arguments=['--abstain'] if abstain else [])
    record, prediction = semantics._execute_case(tmp_path / case, arrays, metadata, candidate,
                                                 image=image, timeout=120)
    assert record['status'] == 'completed'
    assert record['job']['spec']['environment']['kind'] == 'docker'
    check = semantics._reference_output_check(arrays, prediction)
    assert check['status'] == 'passed'
    assert check['behaviour'] == ('explicit_abstention' if abstain else 'valid_inference')
    assert record['reference_spots'] == (0 if case == 'no-reference' else 1)
    assert record['called_entries'] == check['called_entries']
    assert sha256(source) == candidate['code_sha256']
