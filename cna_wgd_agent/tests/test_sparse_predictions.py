import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from bioalgo.observations import ObservationReader
from bioalgo.reference import infer_relative
from bioalgo.real_benchmark import export_profile
from bioalgo.sparse_inputs import export_sparse_candidate_inputs
from bioalgo.sparse_predictions import BlockPredictionReader, assemble_sparse_prediction, retention_gate
from bioalgo.util import sha256
from test_sparse_observations import fixture

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / 'algorithms/streaming_rna_reference_v1/candidate.py'
spec = importlib.util.spec_from_file_location('streaming_reference', CANDIDATE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def raw_prediction(tmp_path, signal, calls, rows=(0, 1), genes=(0, 1), input_digest='f' * 64):
    dest = tmp_path / 'raw'
    dest.mkdir()
    np.asarray(signal, dtype='<f4').tofile(dest / 'relative_cna.bin')
    np.asarray(calls, dtype='u1').tofile(dest / 'callable_mask.bin')
    np.save(dest / 'observation_indices.npy', np.asarray(rows, dtype=np.int64))
    np.save(dest / 'gene_indices.npy', np.asarray(genes, dtype=np.int64))
    files = {p.name: {'bytes': p.stat().st_size, 'sha256': sha256(p)} for p in dest.iterdir()}
    (dest / 'prediction.json').write_text(json.dumps({'prediction_format': 'bioalgo_relative_cna_v1', 'input_sha256': input_digest,
        'shape': [len(rows), len(genes)], 'signal_units': 'log2_relative_expression', 'files': files}))
    return dest


def assemble(obs, raw, out):
    return assemble_sparse_prediction(obs, raw, out, input_sha256='f' * 64,
        candidate_sha256='a' * 64, origin='build_time_reference')


def test_paper_retention_boundary_and_separate_gene_retention():
    assert retention_gate(100, 1000, 9, 1000)['status'] == 'failed'
    result = retention_gate(100, 1000, 10, 20)
    assert result['status'] == 'passed'
    assert result['observation_retention'] == .1 and result['gene_retention'] == .02
    assert retention_gate(11, 2, 1, 2)['status'] == 'failed'


def test_filtered_and_uncalled_rows_stay_in_profile_denominator(tmp_path):
    obs, manifest = fixture(tmp_path)
    # Engineering fixture exercising the real-data adapter; not patient evidence.
    manifest.update(real_data=True, origin='real')
    obs.write_text(json.dumps(manifest))
    raw = raw_prediction(tmp_path, [[10, 20], [2, np.nan]], [[1, 1], [1, 0]])
    pred, validation = assemble(obs, raw, tmp_path / 'prediction')
    assert validation['retention_gate']['retained_observations'] == 2
    assert validation['observation_call_rate'] == 2 / 3
    result = export_profile(obs, pred, tmp_path / 'profile', patient_id='fixture', section_id='s', minimum_call_fraction=.5)
    assert result['genes_retained'] == 1
    frame = pd.read_csv(tmp_path / 'profile/profile.tsv', sep='\t')
    assert frame.ID.tolist() == ['g2'] and frame.CN_Score.tolist() == [6.]
    assert frame.N_Eligible.tolist() == [3] and frame.N_Called.tolist() == [2]


def test_binary_prediction_export_for_npz_source(tmp_path):
    from bioalgo.simulation import generate_world
    from bioalgo.util import read_json, write_json
    world = generate_world(tmp_path / 'world', 7, 'cna', n_spots=24, n_genes=30)
    obs = Path(world['observation_manifest'])
    meta = read_json(obs)
    meta.update(real_data=True, origin='real')  # Engineering fixture only.
    write_json(obs, meta)
    with ObservationReader(obs) as reader:
        n, g = reader.shape
        section = str(reader.axes['section_ids'][0])
        denominator = int(((reader.axes['section_ids'] == section) & ~reader.axes['reference_mask']).sum())
    raw = raw_prediction(tmp_path, np.ones((n, g)), np.ones((n, g)), rows=tuple(range(n)), genes=tuple(range(g)))
    pred, _ = assemble(obs, raw, tmp_path / 'prediction')
    result = export_profile(obs, pred, tmp_path / 'profile', patient_id='fixture', section_id=section)
    frame = pd.read_csv(tmp_path / 'profile/profile.tsv', sep='\t')
    assert len(frame) == g and result['genes_retained'] == g
    assert (frame.CN_Score == 1).all() and (frame.N_Eligible == denominator).all()


@pytest.mark.parametrize('signal,mask,message', [([[np.nan, 1], [2, 3]], [[1, 1], [1, 1]], 'finite'),
                                              ([[1, 1], [2, 3]], [[2, 1], [1, 1]], 'zero or one')])
def test_invalid_called_outputs_rejected(tmp_path, signal, mask, message):
    obs, _ = fixture(tmp_path)
    raw = raw_prediction(tmp_path, signal, mask)
    with pytest.raises(ValueError, match=message):
        assemble(obs, raw, tmp_path / 'prediction')


def test_retained_but_uncallable_is_not_performance_eligible(tmp_path):
    obs, _ = fixture(tmp_path)
    raw = raw_prediction(tmp_path, [[np.nan, np.nan]] * 3, [[0, 0]] * 3, rows=(0, 1, 2))
    _, validation = assemble(obs, raw, tmp_path / 'prediction')
    assert validation['retention_gate']['status'] == 'passed'
    assert validation['called_observations'] == 0 and not validation['performance_comparison_eligible']


def test_empty_retention_fails_and_tampered_prediction_rejected(tmp_path):
    obs, manifest = fixture(tmp_path)
    manifest.update(real_data=True, origin='real')
    obs.write_text(json.dumps(manifest))
    raw = raw_prediction(tmp_path, [], [], rows=())
    pred, validation = assemble(obs, raw, tmp_path / 'prediction')
    assert validation['retention_gate']['status'] == 'failed'
    assert not validation['performance_comparison_eligible']
    with pytest.raises(ValueError, match='10%'):
        export_profile(obs, pred, tmp_path / 'profile', patient_id='fixture', section_id='s')
    (Path(pred).parent / 'callable_mask.bin').write_bytes(b'\x00')
    with ObservationReader(obs) as observation, pytest.raises(ValueError, match='hash/size'):
        BlockPredictionReader(pred, observation)


def test_indices_and_hashes_cannot_claim_different_observations(tmp_path):
    obs, _ = fixture(tmp_path)
    raw = raw_prediction(tmp_path, [[1, 2], [3, 4]], [[1, 1], [1, 1]], rows=(0, 0))
    with pytest.raises(ValueError, match='unique ordered'):
        assemble(obs, raw, tmp_path / 'prediction')


@pytest.mark.parametrize('window', [1, 9])
def test_full_standalone_baseline_matches_existing_dense_reference(tmp_path, window):
    obs, _ = fixture(tmp_path)
    target = export_sparse_candidate_inputs(obs, tmp_path / 'workspace', block_rows=1)
    subprocess.run([sys.executable, str(CANDIDATE), '--input', str(target), '--output', str(tmp_path / 'raw'),
                    '--window', str(window)], check=True)
    prediction, validation = assemble_sparse_prediction(obs, tmp_path / 'raw', tmp_path / 'prediction',
        input_sha256=sha256(target), candidate_sha256=sha256(CANDIDATE), origin='build_time_reference')
    with ObservationReader(obs) as observation, BlockPredictionReader(prediction, observation) as pred:
        counts = observation.read_counts(0, 3).toarray()
        expected = infer_relative(counts, observation.axes['reference_mask'], observation.axes['chromosomes'], window=window)
        np.testing.assert_allclose(pred.signal, expected[pred.rows], rtol=1e-6, atol=1e-6)
        assert pred.rows.tolist() == [0, 1]  # Zero-depth row is explicitly filtered.
        assert validation['retention_gate']['observation_retention'] == 2 / 3


@pytest.mark.parametrize('supplied_reference', [False, True])
@pytest.mark.parametrize('window', [1, 9])
def test_multi_chromosome_transform_matches_reference(supplied_reference, window):
    from scipy import sparse
    rng = np.random.default_rng(3)
    counts = rng.poisson(2, size=(12, 21))
    chromosomes = np.array(['1'] * 11 + ['2'] * 10)
    reference = np.array([True] * 4 + [False] * 8) if supplied_reference else np.zeros(12, bool)
    depth = counts.sum(axis=1)
    normalized = counts / depth[:, None] * 10000.
    center = normalized[reference].mean(axis=0) if reference.any() else normalized.mean(axis=0)
    actual = module.transform_block(sparse.csr_matrix(counts[4:9]), center, chromosomes, window)
    expected = infer_relative(counts, reference, chromosomes, window)[4:9]
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
