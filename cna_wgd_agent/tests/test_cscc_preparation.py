import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('cscc_preparation', Path(__file__).resolve().parents[1] / 'scripts/prepare_cscc_observations.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_spot_alignment_uses_source_grid_id_not_row_order():
    positions = pd.DataFrame({'x': [8, 7], 'y': [30, 45], 'pixel_x': [3400, 3200], 'pixel_y': [6500, 9500]})
    selected, coords = module.align_positions(['7x45', '99x99', '8x30'], positions)
    assert selected.tolist() == [0, 2]
    np.testing.assert_array_equal(coords, [[3200, 9500], [3400, 6500]])


def test_duplicate_grid_locations_rejected():
    positions = pd.DataFrame({'x': [7, 7], 'y': [45, 45], 'pixel_x': [1, 2], 'pixel_y': [3, 4]})
    with pytest.raises(ValueError, match='Duplicate'):
        module.align_positions(['7x45'], positions)


def test_ambiguous_symbol_not_assigned_arbitrary_locus(tmp_path):
    path = tmp_path / 'annotation.tsv'
    path.write_text('1\t100\t200\tA\tENSG1\n1\t100\t200\tA\tENSG1\n'
                    '1\t300\t400\tB\tENSG2\n2\t500\t600\tB\tENSG3\n')
    mapping = module.symbol_mapping(path)
    assert mapping == {'A': ('ENSG1', '1', 99, 200)}
