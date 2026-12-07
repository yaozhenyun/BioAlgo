"""Aggregate all source-QC observations to frozen grids without densification."""
import argparse
import gc
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'data/st_cnabench/aggregated/SPATCH_COAD/grid_plan/catalog.json'
OUT = PLAN.parent.parent / 'expression'


def integer_counts(matrix):
    if not sparse.isspmatrix_csr(matrix):
        raise ValueError('CSR input required; no dense fallback')
    max_count = 0
    for start in range(0, len(matrix.data), 1_000_000):
        block = matrix.data[start:start + 1_000_000]
        if not np.isfinite(block).all() or (block < 0).any() or not np.equal(block, np.floor(block)).all():
            raise ValueError('Finite nonnegative integer counts required')
        max_count = max(max_count, int(block.max(initial=0)))
    if max_count > np.iinfo(np.int64).max // max(matrix.shape[0], 1):
        raise ValueError('Possible int64 gene-total overflow')
    # Promote values before multiplication; keep existing CSR indices to avoid
    # copying the entire source matrix just to change its numeric dtype.
    matrix.data = matrix.data.astype(np.int64, copy=False)
    return matrix


def assignment(selected, inverse, n_grids, n_observations):
    selected, inverse = np.asarray(selected), np.asarray(inverse)
    if (selected.ndim != 1 or inverse.shape != selected.shape or len(np.unique(selected)) != len(selected)
            or not np.issubdtype(selected.dtype, np.integer) or not np.issubdtype(inverse.dtype, np.integer)
            or (selected < 0).any() or (selected >= n_observations).any()
            or (inverse < 0).any() or (inverse >= n_grids).any()):
        raise ValueError('Invalid or duplicated source/grid membership')
    mapping = sparse.csr_matrix((np.ones(len(selected), dtype=np.int64), (inverse, selected)),
                                shape=(n_grids, n_observations))
    if (np.asarray(mapping.sum(axis=0)).ravel() > 1).any():
        raise ValueError('Source observation assigned more than once')
    return mapping


def write_aggregate(matrix, mapping, grid_xy, width, var, path, block_rows=512):
    n_grids = mapping.shape[0]
    ids = pd.Index([f'g{x}_{y}' for x, y in grid_xy], name='grid_id')
    output = ad.AnnData(X=sparse.csr_matrix((n_grids, matrix.shape[1]), dtype=np.int64),
                       obs=pd.DataFrame({'source_members': np.asarray(mapping.sum(axis=1)).ravel()}, index=ids),
                       var=var.copy())
    output.obsm['spatial'] = (grid_xy.astype(float) + .5) * width
    output.uns['aggregation'] = {'grid_width_um': width, 'origin_um': [0., 0.],
        'coordinate_representation': 'grid center in micrometers', 'counts': 'integer sum, not mean or normalized expression'}
    output.write_h5ad(path, compression='gzip')
    del output
    gene_totals = np.zeros(matrix.shape[1], dtype=np.int64)
    n_nonzero, zero_rows, max_value = 0, 0, 0
    with h5py.File(path, 'r+') as h5:
        x = h5['X']
        # Only this newly created output is mutated. Keep AnnData CSR encoding
        # attributes while appending result blocks with bounded memory.
        for name in ('data', 'indices', 'indptr'):
            del x[name]
        values = x.create_dataset('data', shape=(0,), maxshape=(None,), dtype='int64', chunks=(65536,), compression='gzip')
        indices = x.create_dataset('indices', shape=(0,), maxshape=(None,), dtype='int32', chunks=(65536,), compression='gzip')
        pointers = np.zeros(n_grids + 1, dtype=np.int64)
        for start in range(0, n_grids, block_rows):
            stop = min(start + block_rows, n_grids)
            block = (mapping[start:stop] @ matrix).tocsr()
            block.sum_duplicates()
            block.eliminate_zeros()
            block.sort_indices()
            end = n_nonzero + block.nnz
            values.resize((end,))
            indices.resize((end,))
            values[n_nonzero:end] = block.data
            indices[n_nonzero:end] = block.indices
            pointers[start + 1:stop + 1] = block.indptr[1:] + n_nonzero
            gene_totals += np.asarray(block.sum(axis=0, dtype=np.int64)).ravel()
            zero_rows += int((np.diff(block.indptr) == 0).sum())
            max_value = max(max_value, int(block.data.max(initial=0)))
            n_nonzero = end
            if start % (block_rows * 32) == 0:
                print(json.dumps({'file': path.name, 'grid_width_um': width, 'rows_written': stop, 'rows_total': n_grids}), flush=True)
        x.create_dataset('indptr', data=pointers, compression='gzip')
    return gene_totals, {'shape': [n_grids, matrix.shape[1]], 'nnz': n_nonzero,
                        'zero_count_grids_retained': zero_rows, 'max_aggregated_count': max_value}


def verify_written(path, expected_totals, expected_grid_xy, width, expected_genes):
    reread = ad.read_h5ad(path, backed='r')
    try:
        if reread.var_names.tolist() != list(expected_genes) or reread.n_obs != len(expected_grid_xy):
            raise ValueError('Written gene or grid axis mismatch')
        if not np.array_equal(reread.obsm['spatial'], (expected_grid_xy.astype(float) + .5) * width):
            raise ValueError('Written physical coordinates changed')
        totals = np.zeros(reread.n_vars, dtype=np.int64)
        for start in range(0, reread.n_obs, 512):
            block = reread.X[start:start + 512]
            if block.dtype != np.int64 or (block.data < 0).any():
                raise ValueError('Written count dtype/values invalid')
            totals += np.asarray(block.sum(axis=0, dtype=np.int64)).ravel()
        if not np.array_equal(totals, expected_totals):
            raise ValueError('Persisted per-gene count totals changed')
    finally:
        reread.file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform', action='append', help='Optional exact platform names; default all four paper platforms')
    parser.add_argument('--plan', type=Path, default=PLAN, help='Verified membership catalog')
    parser.add_argument('--output', type=Path, default=OUT, help='Separate expression output directory for this plan')
    args = parser.parse_args()
    plan_path, out = args.plan.resolve(), args.output.resolve()
    plan = json.loads(plan_path.read_text())
    if plan['status'] != 'membership_verified':
        raise ValueError('Verified frozen grid plan required')
    entries = plan['datasets']
    if args.platform:
        if not set(args.platform) <= {e['platform'] for e in entries}:
            raise ValueError('Unknown platform')
        entries = [e for e in entries if e['platform'] in args.platform]
    out.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        source, membership = ROOT / entry['source_path'], ROOT / entry['membership']
        if file_hash(source) != entry['source_sha256'] or file_hash(membership) != entry['membership_sha256']:
            raise ValueError('Source or membership hash mismatch')
        with np.load(membership, allow_pickle=False) as bundle:
            members = {k: bundle[k] for k in bundle.files}
        data = ad.read_h5ad(source, backed='r')
        matrix = None
        try:
            if not np.array_equal(data.obs_names.to_numpy(dtype=str)[members['source_indices']], members['source_observation_ids']):
                raise ValueError('Source/membership barcode mismatch')
            for width in (16, 32):
                folder = out / entry['share_id'] / f'{width}um'
                folder.mkdir(parents=True, exist_ok=True)
                path, receipt = folder / 'counts.h5ad', folder / 'manifest.json'
                if path.exists() and receipt.exists():
                    old = json.loads(receipt.read_text())
                    if (old['source_sha256'] != entry['source_sha256'] or old['membership_sha256'] != entry['membership_sha256']
                            or file_hash(path) != old['sha256']):
                        raise ValueError('Existing aggregation differs from verified source')
                    print(json.dumps({'platform': entry['platform'], 'width_um': width, 'status': 'verified_existing'}), flush=True)
                    continue
                part = folder / 'counts.part.h5ad'
                if path.exists() or receipt.exists() or part.exists():
                    raise ValueError('Partial/unverified previous output requires inspection: ' + str(folder))
                if matrix is None:
                    matrix = integer_counts(data.X.to_memory())
                grids = members[f'grid_xy_{width}um']
                mapping = assignment(members['source_indices'], members[f'grid_index_{width}um'], len(grids), data.n_obs)
                # A sparse row selects each passing original observation once.
                selector = sparse.csr_matrix((np.ones(len(members['source_indices']), dtype=np.int64),
                    (np.zeros(len(members['source_indices']), dtype=np.int64), members['source_indices'])), shape=(1, data.n_obs))
                expected = (selector @ matrix).toarray().ravel()
                actual, stats = write_aggregate(matrix, mapping, grids, width, data.var, part)
                if not np.array_equal(expected, actual):
                    raise ValueError('Aggregation changed per-gene source-QC totals')
                verify_written(part, expected, grids, width, data.var_names)
                part.replace(path)
                record = {'status': 'verified', 'platform': entry['platform'], 'share_id': entry['share_id'],
                    'path': str(path.relative_to(ROOT)), 'sha256': file_hash(path), 'source_sha256': entry['source_sha256'],
                    'membership_sha256': entry['membership_sha256'], 'grid_plan_sha256': file_hash(plan_path),
                    'source_quality_policy': plan['source_quality_policy'],
                    'width_um': width, 'dtype': 'int64', 'storage': 'CSR H5AD', **stats,
                    'n_source_quality_passing': len(members['source_indices']),
                    'per_gene_count_conservation': True, 'persisted_count_conservation': True,
                    'total_counts': int(expected.sum()), 'gene_ids': 'Original source feature identifiers; no annotation filtering yet',
                    'truth_status': 'No independent DNA truth; source labels are not exported as truth',
                    'canonical_bioalgo_bundle': False,
                    'scope': 'All plan-selected observations and source genes aggregated, no size subsampling; canonical gene mapping/integration still required'}
                write_json(receipt, record)
                print(json.dumps(record), flush=True)
                del mapping, selector, expected, actual
                gc.collect()
        finally:
            data.file.close()
            del matrix
            gc.collect()
    receipts = sorted(out.glob('*/[0-9]*um/manifest.json'))
    records = [json.loads(p.read_text()) for p in receipts]
    if any(r['grid_plan_sha256'] != file_hash(plan_path) for r in records):
        raise ValueError('Output directory mixes different grid plans')
    write_json(out / 'catalog.json', {'status': 'complete' if len(records) == 8 else 'partial',
                                    'expected_outputs': 8, 'datasets': records,
                                    'scope': 'Aggregated expression sources, not yet canonical bioalgo observations'})


if __name__ == '__main__':
    main()
