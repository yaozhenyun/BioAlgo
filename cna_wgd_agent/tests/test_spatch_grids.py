import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('spatch_grids', Path(__file__).resolve().parents[1] / 'scripts/plan_spatch_grids.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_grid_boundaries_quality_and_membership_conservation():
    selected, grids, inverse = module.grid_membership([[0, 0], [15.9, 15.9], [16, 0], [32, 0]], [1, 1, 1, 0], 16)
    assert selected.tolist() == [0, 1, 2]
    assert grids.tolist() == [[0, 0], [1, 0]]
    assert inverse.tolist() == [0, 0, 1]
    counts = np.array([[1, 3], [4, 5], [2, 7], [100, 100]])
    summed = np.zeros((len(grids), 2), dtype=int)
    np.add.at(summed, inverse, counts[selected])
    np.testing.assert_array_equal(summed.sum(axis=0), counts[selected].sum(axis=0))


def test_fixed_origin_not_reset_after_quality_filtering():
    _, grids, _ = module.grid_membership([[0, 0], [33, 1], [-1, 0]], [0, 1, 1], 32)
    assert grids.tolist() == [[-1, 0], [1, 0]]


def test_unknown_quality_flag_does_not_become_true():
    with pytest.raises(ValueError, match='binary quality flag'):
        module.grid_membership([[0, 0], [2, 0]], [1, -1], 16)


def qc_fixture():
    return {'source_observation_ids': np.array(['a', 'b', 'c', 'd']),
            'source_quality': np.array([True, True, True, False]),
            'detected_gene_expression_features': np.array([99, 100, 101, 200]),
            'paper_qc100': np.array([False, True, True, False])}


def test_qc100_boundary_and_fixed_grid_assignment():
    qc = qc_fixture()
    selection = module.verified_qc_selection(qc, np.array(['a', 'b', 'c', 'd']), [1, 1, 1, 0])
    selected, grids, inverse = module.grid_membership([[0, 0], [33, 0], [63, 0], [64, 0]], selection, 32)
    assert selected.tolist() == [1, 2]
    assert grids.tolist() == [[1, 0]]
    assert inverse.tolist() == [0, 0]


def test_qc_reordered_barcodes_are_rejected():
    with pytest.raises(ValueError, match='identity'):
        module.verified_qc_selection(qc_fixture(), np.array(['b', 'a', 'c', 'd']), [1, 1, 1, 0])


def test_qc_modified_mask_is_rejected():
    qc = qc_fixture()
    qc['paper_qc100'][0] = True
    with pytest.raises(ValueError, match='mask'):
        module.verified_qc_selection(qc, np.array(['a', 'b', 'c', 'd']), [1, 1, 1, 0])
