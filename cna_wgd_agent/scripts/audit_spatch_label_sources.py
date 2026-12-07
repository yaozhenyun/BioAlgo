"""Inspect existing SPATCH observation annotations without creating tumor labels."""
import json
from pathlib import Path

import anndata as ad

from bioalgo.util import read_json, sha256, stable_hash, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / 'runs/audit-spatch-label-sources-20260924'
    if out.exists():
        raise FileExistsError('Fresh output required')
    catalog_path = root / 'data/st_cnabench/public/SPATCH_COAD/prepared_catalog.json'
    catalog = read_json(catalog_path)
    documentation_dir = root / 'data/st_cnabench/discovery/spatch-coordinate-provenance'
    documentation = read_json(documentation_dir / 'documentation.json')
    document_path = documentation_dir / 'WebDocumentation.txt'
    if sha256(document_path) != documentation['text_sha256'] or documentation['truncated_prefix']:
        raise ValueError('Complete source documentation hash mismatch')
    fields, selected = [], {'3YUkMGpF6kp', 'Pdrp2CtWvxT', 'YTVzKjBmESy', 'h3tacUixPxw'}
    for item in catalog['datasets']:
        if item['share_id'] not in selected:
            continue
        source = root / item['path']
        data = ad.read_h5ad(source, backed='r')
        try:
            columns = {}
            for col in data.obs:
                counts = data.obs[col].astype(str).value_counts(dropna=False)
                columns[col] = {'unique_values': len(counts), 'missing_values': int(data.obs[col].isna().sum()),
                                'counts': {str(k): int(v) for k, v in counts.items()} if len(counts) <= 100 else None,
                                'values_sha256': stable_hash(data.obs[col].astype(str).tolist())}
            fields.append({'platform': item['platform'], 'share_id': item['share_id'], 'path': str(source),
                           'observations': data.n_obs, 'columns': columns,
                           'observation_ids_sha256': stable_hash(data.obs_names.astype(str).tolist()),
                           'uns_keys': list(data.uns.keys())})
        finally:
            data.file.close()
    if {r['share_id'] for r in fields} != selected:
        raise ValueError('Missing prepared paper platform')
    # The observed four fields are source-defined cell types, clusters, shared
    # imaging region and QC. A new field requires a new source review.
    if any(set(r['columns']) != {'annotation', 'spatial_cluster', 'codex_common', 'high_quality'} for r in fields):
        raise ValueError('Source metadata changed; inspect additional label fields')
    out.mkdir(parents=True)
    result = {'status': 'verified_metadata_only', 'source_catalog_sha256': sha256(catalog_path),
              'documentation': {'url': documentation['url'], 'text_sha256': sha256(document_path)},
              'datasets': fields, 'tumor_truth_created': False, 'api_calls': 0,
              'decision': 'No direct tumor/normal label column in these prepared spatial sources; source documentation defines annotation as cell type. Epithelial identity and arbitrary spatial clusters are not verified malignancy labels.',
              'scope': 'Current observation metadata and documentation; this audit does not reread count matrices or rule out labels in other unacquired source assets.',
              'next_required_evidence': 'Author-supported malignant/normal label mapping or registered pathology annotations with exact barcode/region linkage and aggregation rule.'}
    write_json(out / 'result.json', result)
    print(json.dumps({'status': result['status'], 'datasets': len(fields), 'tumor_truth_created': False,
                      'decision': result['decision']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
