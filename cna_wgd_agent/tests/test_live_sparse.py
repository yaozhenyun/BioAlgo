from pathlib import Path

import numpy as np
import pytest

from bioalgo.live_sparse import simulation_prediction_view
from bioalgo.observations import ObservationReader
from bioalgo.simulation import generate_world
from bioalgo.sparse_inputs import export_sparse_candidate_inputs
from bioalgo.sparse_predictions import assemble_sparse_prediction
from bioalgo.util import read_json, write_json
from test_sparse_predictions import raw_prediction


def test_simulation_export_whitelist_and_reference_alias(tmp_path):
    world = generate_world(tmp_path / 'world', 7, 'cna', n_spots=24, n_genes=30)
    path = export_sparse_candidate_inputs(world['observation_manifest'], tmp_path / 'input')
    assert read_json(path)['information_tier'] == 'supplied_reference'
    with np.load(path.parent / 'axes.npz', allow_pickle=False) as data:
        assert set(data.files) == {'chromosomes', 'starts', 'ends', 'spot_ids', 'section_ids', 'gene_ids', 'reference_mask'}
    assert not {'truth', 'scenario', 'source_path', 'coordinates'} & set(read_json(path))


def test_simulation_masked_counts_rejected(tmp_path):
    world = generate_world(tmp_path / 'world', 7, 'cna', n_spots=24, n_genes=30)
    obs = Path(world['observation_manifest'])
    arrays_path = obs.parent / read_json(obs)['arrays_file']
    with np.load(arrays_path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    arrays['count_mask'][0, 0] = False
    np.savez_compressed(arrays_path, **arrays)
    with pytest.raises(ValueError, match='missingness cannot become zero'):
        export_sparse_candidate_inputs(obs, tmp_path / 'input')


def test_simulation_scoring_retains_filtered_denominator(tmp_path):
    from bioalgo.evaluators import evaluate_bundle
    world = generate_world(tmp_path / 'world', 7, 'cna', n_spots=24, n_genes=30)
    obs = world['observation_manifest']
    raw = raw_prediction(tmp_path, [[1, 2], [3, np.nan]], [[1, 1], [1, 0]], rows=(0, 2), genes=(0, 3))
    sparse, _ = assemble_sparse_prediction(obs, raw, tmp_path / 'sparse', input_sha256='f' * 64,
        candidate_sha256='a' * 64, origin='build_time_reference')
    path = simulation_prediction_view(obs, sparse, tmp_path / 'dense', 'fixture')
    with np.load(Path(path).parent / 'predictions.npz', allow_pickle=False) as data:
        assert data['relative_cna'].shape == (24, 30)
        assert data['callable_mask'].sum() == 3
        assert data['relative_cna'][2, 0] == 3
        assert not data['callable_mask'][1].any()
        assert np.isnan(data['relative_cna'][1]).all()
    result = evaluate_bundle(obs, world['truth_manifest'], path)
    assert result['E1']['n_eligible'] == 24 * 30
    assert result['E1']['n_callable'] == 3
    assert result['E5']['status'] == 'unsupported'


def test_bridge_rejects_real_data_before_opening_counts(tmp_path, monkeypatch):
    import bioalgo.live_sparse as bridge
    path = write_json(tmp_path / 'manifest.json', {'origin': 'real', 'storage_format': 'h5ad_csr_view'})
    monkeypatch.setattr(bridge, 'ObservationReader', lambda *a: pytest.fail('Must not open real counts'))
    with pytest.raises(ValueError, match='restricted to small NPZ simulations'):
        simulation_prediction_view(path, 'unused', tmp_path / 'out', 'fixture')


def test_bridge_entry_limit_before_prediction_allocation(tmp_path, monkeypatch):
    import bioalgo.live_sparse as bridge
    path = write_json(tmp_path / 'manifest.json', {'origin': 'simulation'})
    class Large:
        shape = (1001, 1000)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    monkeypatch.setattr(bridge, 'ObservationReader', lambda *a: Large())
    monkeypatch.setattr(bridge, 'BlockPredictionReader', lambda *a: pytest.fail('Must reject before reading predictions'))
    with pytest.raises(ValueError, match='million entries'):
        simulation_prediction_view(path, 'unused', tmp_path / 'out', 'fixture')
