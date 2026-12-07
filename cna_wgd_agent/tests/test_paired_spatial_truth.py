import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('paired_truth', Path(__file__).resolve().parents[1] / 'scripts/prepare_paired_spatial_truth.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_original_rna_coordinates_follow_barcodes_and_documented_scale():
    beads = pd.DataFrame({'barcode': ['b', 'a', 'c'], 'xcoord': [20, 10, 50], 'ycoord': [4, 2, 0]})
    labels = pd.DataFrame({'Barcodes': ['a', 'b'], 'Label': [1, 3]})
    coords = module.native_rna_coordinates(beads, labels)
    assert coords.Barcodes.tolist() == ['a', 'b']
    np.testing.assert_allclose(coords[['x', 'y']], [[6.5, 1.3], [13, 2.6]])
    assert module.dna_tumor_labels(labels).Label.tolist() == [0, 1]


def test_unknown_dna_cluster_is_not_automatically_tumor():
    with pytest.raises(ValueError, match='Unknown DNA cluster'):
        module.dna_tumor_labels(pd.DataFrame({'Barcodes': ['a'], 'Label': [4]}))


def test_dna_mask_alignment_and_unassigned_exclusion():
    beads = pd.DataFrame({'barcode': ['a', 'b', 'c'], 'xcoord': [10, 20, 30], 'ycoord': [0, 0, 0]})
    mask = pd.DataFrame({'xcoord': [6.5, 13, 19.5], 'ycoord': [0, 0, 0], 'dna_cluster': [1, 0, 2]})
    labels, _, counts = module.align_truth(beads, np.ones(3), mask, np.zeros((3, 2)))
    assert labels.Barcodes.tolist() == ['a', 'c']
    assert counts['unassigned_in_puck'] == 1
    with pytest.raises(ValueError, match='do not match'):
        module.align_truth(beads, np.ones(3), mask.iloc[::-1], np.zeros((3, 2)))
