"""Verify every prepared GEO bundle's canonical schema and array alignment."""
import json
import argparse
from pathlib import Path

import numpy as np

from bioalgo.contracts import ObservationManifest
from bioalgo.real_benchmark import file_hash
from bioalgo.reference import load_arrays
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/observations/GSE288483'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accession', choices=['GSE288483', 'GSE144240'], default='GSE288483')
    args = parser.parse_args()
    base = BASE.parent / args.accession
    paths = sorted(base.glob('*/manifest.json'))
    expected = 8 if args.accession == 'GSE288483' else 12
    if len(paths) != expected:
        raise ValueError(f'Expected {expected} GEO sample bundles')
    results = []
    for path in paths:
        schema = ObservationManifest.model_validate_json(path.read_text())
        meta, data = load_arrays(path)
        if file_hash(path.parent / schema.arrays_file) != schema.arrays_sha256:
            raise ValueError('Observation checksum mismatch')
        n, g = data['counts'].shape
        if [n, g] != schema.prepared_shape or data['count_mask'].shape != (n, g):
            raise ValueError('Shape mismatch')
        if data['counts'].dtype.kind not in 'iu' or (data['counts'] < 0).any():
            raise ValueError('Invalid counts')
        for key in ('spot_ids', 'gene_ids'):
            if len(np.unique(data[key])) != len(data[key]):
                raise ValueError('Duplicate identifiers')
        if len(data['spot_ids']) != n or len(data['gene_ids']) != g or data['coordinates'].shape != (n, 2):
            raise ValueError('Identifier/coordinate alignment failed')
        if not np.isfinite(data['coordinates']).all() or set(data['section_ids']) != {schema.id}:
            raise ValueError('Invalid coordinate/section data')
        if data['reference_mask'].any() or schema.information_tier != 'reference_free':
            raise ValueError('Unexpected reference labels')
        for chrom in np.unique(data['chromosomes']):
            start = data['starts'][data['chromosomes'] == chrom]
            if (np.diff(start) < 0).any():
                raise ValueError('Unsorted genomic coordinates')
        if (data['starts'] < 0).any() or (data['ends'] <= data['starts']).any():
            raise ValueError('Invalid genomic interval')
        results.append({'dataset_id': schema.id, 'shape': [n, g], 'schema_valid': True,
                        'arrays_sha256': schema.arrays_sha256, 'manifest_sha256': file_hash(path)})
        print(json.dumps(results[-1]), flush=True)
        del data
    write_json(base / 'verification.json', {'status': 'verified', 'datasets': results,
        'biological_accuracy_evaluated': False})


if __name__ == '__main__':
    main()
