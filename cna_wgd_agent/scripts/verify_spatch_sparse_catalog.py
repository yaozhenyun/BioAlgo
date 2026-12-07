"""Cross-check canonical native/16/32um gene totals and complete panel membership."""
import argparse
import json
from pathlib import Path

import numpy as np

from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/observations/SPATCH_COAD'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=BASE / 'catalog.json')
    args = parser.parse_args()
    catalog_path = args.catalog.resolve()
    catalog = json.loads(catalog_path.read_text())
    expected = {(p, r) for p in ('CosMx 6K', 'Xenium 5K', 'Visium HD FFPE', 'Stereo-seq v1.3') for r in ('native', '16um', '32um')}
    actual = [(e['platform'], e['resolution']) for e in catalog['datasets']]
    if catalog['status'] != 'complete' or len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('Exactly the complete 12-input panel required')
    groups = {}
    for item in catalog['datasets']:
        manifest_path, verification_path = ROOT / item['manifest'], ROOT / item['verification']
        if sha256(manifest_path) != item['manifest_sha256']:
            raise ValueError('Canonical manifest changed')
        report = json.loads(verification_path.read_text())
        if report['status'] != 'completed' or report['manifest_sha256'] != item['manifest_sha256']:
            raise ValueError('Verification manifest mismatch')
        totals_path = verification_path.parent / 'gene_totals.npy'
        if sha256(totals_path) != report['gene_totals_sha256']:
            raise ValueError('Verified totals changed')
        manifest = json.loads(manifest_path.read_text())
        axes_path = manifest_path.parent / manifest['arrays_file']
        if sha256(axes_path) != manifest['arrays_sha256']:
            raise ValueError('Canonical axes changed')
        with np.load(axes_path, allow_pickle=False) as axes:
            genes = axes['gene_ids']
        groups.setdefault(item['platform'], {})[item['resolution']] = (genes, np.load(totals_path, allow_pickle=False), report['shape'])
    result = {'status': 'completed', 'catalog_sha256': sha256(catalog_path), 'expected_inputs': 12, 'platforms': [],
              'scope': 'Cross-resolution canonical count conservation, using full-count reader verification receipts; not CNA accuracy'}
    for platform, resolutions in groups.items():
        genes, totals, _ = resolutions['native']
        for resolution in ('16um', '32um'):
            observed_genes, observed_totals, _ = resolutions[resolution]
            if not np.array_equal(genes, observed_genes) or not np.array_equal(totals, observed_totals):
                raise ValueError('Canonical aggregation/feature mapping changed counts: ' + platform)
        result['platforms'].append({'platform': platform, 'n_genes': len(genes), 'total_counts': int(totals.sum()),
            'per_gene_conservation': True, 'rows': {k: v[2][0] for k, v in resolutions.items()}})
    write_json(catalog_path.parent / 'cross_resolution_verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
