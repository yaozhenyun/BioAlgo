import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

spec = importlib.util.spec_from_file_location('source_qc', Path(__file__).resolve().parents[1] / 'scripts/qc_spatch_sources.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('convert', [np.asarray, sparse.csr_matrix])
def test_qc_counts_positive_genes_not_stored_sparse_zeros(convert):
    result = module.audit_matrix(convert([[0, 0, 0], [1, 0, 2], [0, .5, 0]]), block_size=2)
    assert result['median_detected_genes'] == 1
    assert result['zero_expression_observations'] == 1
    assert result['all_values_integer'] is False
    assert result['median_expression_total'] == .5


@pytest.mark.parametrize('value', [-1, float('nan'), float('inf')])
def test_qc_rejects_invalid_expression(value):
    with pytest.raises(ValueError, match='negative or nonfinite'):
        module.audit_matrix(np.array([[value]]))
