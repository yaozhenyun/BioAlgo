"""Audit expression matrices in bounded row blocks; no labels become ground truth."""
import json
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse

from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/public/SPATCH_COAD'


def audit_matrix(matrix, block_size=1024):
    detected, totals = [], []
    integer_values = True
    for start in range(0, matrix.shape[0], block_size):
        block = matrix[start:start + block_size]
        values = block.data if sparse.issparse(block) else np.asarray(block)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Expression matrix has negative or nonfinite values')
        integer_values = integer_values and bool(np.equal(values, np.floor(values)).all())
        detected.extend(np.asarray((block > 0).sum(axis=1)).ravel().tolist())
        totals.extend(np.asarray(block.sum(axis=1)).ravel().tolist())
    if not detected:
        raise ValueError('Empty expression matrix')
    detected, totals = np.asarray(detected), np.asarray(totals)
    return {'n_observations': int(matrix.shape[0]), 'n_features': int(matrix.shape[1]),
            'nonnegative_finite': True, 'all_values_integer': integer_values,
            'median_detected_genes': float(np.median(detected)),
            'fraction_detecting_at_least_1000_genes': float(np.mean(detected >= 1000)),
            'zero_expression_observations': int((totals == 0).sum()),
            'median_expression_total': float(np.median(totals)),
            'interpretation': 'Integer values alone do not prove raw counts; source semantics still required'}


def main():
    catalog = json.loads((BASE / 'prepared_catalog.json').read_text())
    results = []
    for entry in catalog['datasets']:
        data = ad.read_h5ad(ROOT / entry['path'], backed='r')
        try:
            record = {'platform': entry['platform'], 'share_id': entry['share_id'],
                      'matrix': 'X', **audit_matrix(data.X)}
            if 'high_quality' in data.obs:
                record['source_high_quality_values'] = {str(k): int(v) for k, v in data.obs['high_quality'].value_counts(dropna=False).items()}
            record['coordinate_arrays'] = {}
            for key in data.obsm:
                if 'spatial' in str(key).lower():
                    coords = np.asarray(data.obsm[key])
                    record['coordinate_arrays'][str(key)] = {'shape': list(coords.shape),
                        'finite': bool(np.isfinite(coords).all()),
                        'units': 'unverified; do not select spatial metric thresholds yet'}
        finally:
            data.file.close()
        results.append(record)
        write_json(BASE / 'expression_qc.json', {'datasets': results, 'complete': len(results) == len(catalog['datasets'])})
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
