import importlib.util
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

spec = importlib.util.spec_from_file_location('spatch_aggregation', Path(__file__).resolve().parents[1] / 'scripts/aggregate_spatch_grids.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('dtype', [np.uint16, np.float32])
def test_sparse_sum_promotes_counts_and_preserves_genes_on_disk(tmp_path, dtype):
    # The excluded fourth row must not leak into totals; a grid can exceed uint16.
    source = sparse.csr_matrix(np.array([[40000, 2, 0], [40000, 3, 0], [0, 0, 0], [60000, 7, 1]], dtype=dtype))
    source = module.integer_counts(source)
    mapping = module.assignment([0, 1, 2], [0, 0, 1], 2, 4)
    grids = np.array([[0, 0], [1, -1]])
    path = tmp_path / 'counts.h5ad'
    totals, stats = module.write_aggregate(source, mapping, grids, 16, pd.DataFrame(index=['a', 'b', 'c']), path, block_rows=1)
    np.testing.assert_array_equal(totals, [80000, 5, 0])
    assert stats['zero_count_grids_retained'] == 1
    module.verify_written(path, np.array([80000, 5, 0]), grids, 16, ['a', 'b', 'c'])
    result = ad.read_h5ad(path)
    assert sparse.isspmatrix_csr(result.X)
    np.testing.assert_array_equal(result.X.toarray(), [[80000, 5, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.obs.source_members, [2, 1])
    np.testing.assert_array_equal(result.obsm['spatial'], [[8, 8], [24, -8]])
    with pytest.raises(ValueError, match='totals changed'):
        module.verify_written(path, np.array([79999, 5, 0]), grids, 16, ['a', 'b', 'c'])


@pytest.mark.parametrize('value', [-1., .5, np.nan, np.inf])
def test_reject_noncounts(value):
    with pytest.raises(ValueError, match='integer counts'):
        module.integer_counts(sparse.csr_matrix([[value]]))


def test_reject_duplicate_source_membership():
    with pytest.raises(ValueError, match='membership'):
        module.assignment([0, 0], [0, 1], 2, 1)
