"""Audit paper's >=100 detected-gene rule against original source quality flags."""
import json
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse

from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'data/st_cnabench/aggregated/SPATCH_COAD/grid_plan/catalog.json'
OUT = ROOT / 'data/st_cnabench/aggregated/SPATCH_COAD/paper_qc100_audit'


def detected_genes(matrix):
    if not sparse.issparse(matrix):
        raise ValueError('Sparse source required')
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError('Finite nonnegative expression required')
    return np.asarray((matrix > 0).sum(axis=1)).ravel().astype(np.int64)


def main():
    plan = json.loads(PLAN.read_text())
    OUT.mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in plan['datasets']:
        source = ROOT / entry['source_path']
        if sha256(source) != entry['source_sha256']:
            raise ValueError('Original H5AD changed')
        data = ad.read_h5ad(source, backed='r')
        try:
            features = np.ones(data.n_vars, bool)
            if 'feature_types' in data.var:
                features = data.var['feature_types'].astype(str).to_numpy() == 'Gene Expression'
            if not features.any():
                raise ValueError('No gene-expression features identified')
            detected = np.zeros(data.n_obs, dtype=np.int64)
            for start in range(0, data.n_obs, 512):
                detected[start:start + 512] = detected_genes(data.X[start:start + 512][:, features])
            quality = data.obs['high_quality'].to_numpy()
            if not np.isin(quality, [0, 1]).all():
                raise ValueError('Explicit binary source quality required')
            prior = quality == 1
            selected = prior & (detected >= 100)
            dest = OUT / entry['share_id']
            dest.mkdir()
            np.savez_compressed(dest / 'qc.npz', source_observation_ids=data.obs_names.to_numpy(dtype=str),
                detected_gene_expression_features=detected, source_quality=prior,
                paper_qc100=selected, gene_expression_feature_mask=features)
            row = {'platform': entry['platform'], 'share_id': entry['share_id'], 'source_sha256': entry['source_sha256'],
                'source_observations': data.n_obs, 'source_quality_passing': int(prior.sum()),
                'paper_qc100_passing': int(selected.sum()), 'additional_excluded': int((prior & ~selected).sum()),
                'source_quality_min_detected_genes': int(detected[prior].min()),
                'source_quality_median_detected_genes': float(np.median(detected[prior])),
                'feature_universe': 'All original gene-expression features, before autosomal annotation filtering',
                'n_gene_expression_features': int(features.sum()),
                'qc': str((dest / 'qc.npz').relative_to(ROOT)), 'qc_sha256': sha256(dest / 'qc.npz')}
            rows.append(row)
            print(json.dumps(row), flush=True)
            write_json(OUT / 'catalog.json', {'status': 'partial', 'datasets': rows})
        finally:
            data.file.close()
    write_json(OUT / 'catalog.json', {'status': 'complete', 'datasets': rows, 'minimum_detected_genes': 100,
        'paper': '10.1038/s41467-026-77500-5, spatial transcriptomics preprocessing',
        'scope': 'Audit only; original datasets, aggregation grids and inference results preserved',
        'limitation': 'Other unpublished high-resolution preprocessing criteria are not inferred'})


if __name__ == '__main__':
    main()
