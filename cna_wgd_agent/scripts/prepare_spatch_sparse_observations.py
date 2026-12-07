"""Expose all four native and eight aggregated SPATCH inputs as sparse views."""
import argparse
import json
import os
import re
from pathlib import Path

import anndata as ad
import numpy as np

from bioalgo.contracts import ObservationManifest
from bioalgo.observations import inspect_observations
from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/aggregated/SPATCH_COAD'
OUT = ROOT / 'data/st_cnabench/observations/SPATCH_COAD'


def validate_panel_sources(grid_plan, aggregated, grid_digest):
    panel = {e['share_id']: e for e in grid_plan['datasets']}
    if len(panel) != 4 or len(grid_plan['datasets']) != 4:
        raise ValueError('Exactly four distinct platform sources required')
    expected = {(share, width) for share in panel for width in (16, 32)}
    actual = [(e['share_id'], e['width_um']) for e in aggregated['datasets']]
    if len(actual) != 8 or set(actual) != expected:
        raise ValueError('Exactly eight distinct aggregate resolutions required')
    for entry in aggregated['datasets']:
        source = panel[entry['share_id']]
        if (entry['status'] != 'verified' or entry['grid_plan_sha256'] != grid_digest
                or entry['source_sha256'] != source['source_sha256']
                or entry['membership_sha256'] != source['membership_sha256']):
            raise ValueError('Aggregation/source/grid-plan provenance mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE, help='Grid and expression plan parent')
    parser.add_argument('--gene-plan', type=Path, default=BASE / 'gene_mapping/catalog.json')
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--id-prefix', default='SPATCH_COAD')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_]+', args.id_prefix):
        raise ValueError('Dataset prefix must be a simple identifier')
    base, out = args.base.resolve(), args.output.resolve()
    grid_path = base / 'grid_plan/catalog.json'
    grid_plan = json.loads(grid_path.read_text())
    aggregated = json.loads((base / 'expression/catalog.json').read_text())
    gene_plan = json.loads(args.gene_plan.read_text())
    if (grid_plan['status'] != 'membership_verified' or aggregated['status'] != 'complete'
            or gene_plan['status'] != 'mapping_verified'):
        raise ValueError('Verified complete source plans required')
    validate_panel_sources(grid_plan, aggregated, sha256(grid_path))
    mappings = {e['share_id']: e for e in gene_plan['datasets']}
    sources = []
    for entry in grid_plan['datasets']:
        membership_path = ROOT / entry['membership']
        if sha256(membership_path) != entry['membership_sha256']:
            raise ValueError('Source quality membership changed')
        with np.load(membership_path, allow_pickle=False) as membership:
            selected = membership['source_indices']
            ids = membership['source_observation_ids']
        sources.append({**entry, 'path': entry['source_path'], 'sha256': entry['source_sha256'],
                        'resolution': 'native', 'selected_rows': selected, 'expected_ids': ids})
    for entry in aggregated['datasets']:
        sources.append({**entry, 'resolution': str(entry['width_um']) + 'um',
                        'selected_rows': np.arange(entry['shape'][0]), 'expected_ids': None})
    if len(sources) != 12:
        raise ValueError('All four native and eight aggregated sources required')
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for source in sources:
        dataset_id = args.id_prefix + '_' + source['share_id'] + '_' + source['resolution']
        dest = out / dataset_id
        if dest.exists():
            raise ValueError('Preserve existing output; inspect before resuming: ' + str(dest))
        path = ROOT / source['path']
        if sha256(path) != source['sha256']:
            raise ValueError('Source count file changed')
        mapping = mappings[source['share_id']]
        mapping_path = ROOT / mapping['mapping']
        if sha256(mapping_path) != mapping['mapping_sha256'] or mapping['source_sha256'] != source['source_sha256']:
            raise ValueError('Source/gene mapping provenance mismatch')
        with np.load(mapping_path, allow_pickle=False) as genes:
            axes = {k: genes[k] for k in ('gene_ids', 'chromosomes', 'starts', 'ends')}
            axes['source_gene_indices'] = genes['source_indices']
        rows = source['selected_rows']
        data = ad.read_h5ad(path, backed='r')
        try:
            ids = data.obs_names.to_numpy(dtype=str)[rows]
            if source['expected_ids'] is not None and not np.array_equal(ids, source['expected_ids']):
                raise ValueError('Source quality membership ID mismatch')
            axes.update(source_row_indices=rows, spot_ids=ids, section_ids=np.full(len(rows), source['share_id']),
                        coordinates=np.asarray(data.obsm['spatial'])[rows], reference_mask=np.zeros(len(rows), dtype=bool))
            original_shape = list(data.shape)
        finally:
            data.file.close()
        dest.mkdir()
        # Source bytes are immutable and hash-checked. A hard link keeps a local,
        # self-contained path without duplicating gigabytes. No writer opens it.
        os.link(path, dest / 'counts.h5ad')
        np.savez_compressed(dest / 'axes.npz', **axes)
        manifest = {'id': dataset_id, 'dataset_id': dataset_id, 'schema_version': '1.1',
            'origin': 'real', 'real_data': True, 'storage_format': 'h5ad_csr_view',
            'arrays_file': 'axes.npz', 'arrays_sha256': sha256(dest / 'axes.npz'),
            'counts_file': 'counts.h5ad', 'counts_sha256': source['sha256'], 'count_mask_kind': 'all_assayed',
            'genome_build': 'GRCh38', 'interval_convention': '0-based-half-open',
            'coordinate_units': 'micrometers', 'information_tier': 'rna_reference_free',
            'reference_provenance': 'No independent normal labels supplied; reference mask is entirely false',
            'morphology_kind': 'absent', 'relative_signal_units': 'log2_relative_expression',
            'source_count_shape': original_shape, 'prepared_shape': [len(rows), len(axes['gene_ids'])],
            'annotation_sha256': gene_plan['annotation_sha256'], 'annotation_commit': gene_plan['annotation_commit'],
            'source_files': {'counts': {'path': source['path'], 'sha256': source['sha256']},
                             'feature_mapping': {'path': mapping['mapping'], 'sha256': mapping['mapping_sha256']}},
            'selection': 'All plan-selected observations or all frozen aggregate grids; all unambiguous mapped autosomal genes; no size subsampling',
            'source_quality_policy': grid_plan['source_quality_policy'],
            'grid_plan_sha256': sha256(grid_path),
            'panel_scope': 'Full tissue extension; exact paper ROI coordinates not reproduced',
            'evaluation_eligibility': 'Real input; independent DNA accuracy unsupported until paired truth acquired',
            'limitations': ['Source RNA-derived labels are not exported as independent truth or calibration.',
                           'All-assayed mask covers only measured mapped genes; genes outside the panel are absent, not zero.',
                           'Grid origin is explicitly (0,0); exact unpublished benchmark QC not reproduced.',
                           'Gene annotation release unspecified upstream; starts interpreted as 1-based then converted.',
                           'Counts file is an immutable hard link; export whitelisted candidate inputs before sandbox execution.']}
        ObservationManifest.model_validate(manifest)
        write_json(dest / 'manifest.json', manifest)
        result = inspect_observations(dest / 'manifest.json', dest / 'verification')
        records.append({'id': dataset_id, 'platform': source['platform'], 'resolution': source['resolution'],
                        'manifest': str((dest / 'manifest.json').relative_to(ROOT)), 'manifest_sha256': sha256(dest / 'manifest.json'),
                        'verification': str((dest / 'verification/result.json').relative_to(ROOT)), **result})
        write_json(out / 'catalog.json', {'status': 'partial', 'expected_datasets': 12, 'datasets': records})
        print(json.dumps(records[-1]), flush=True)
    write_json(out / 'catalog.json', {'status': 'complete', 'expected_datasets': 12, 'datasets': records,
        'source_quality_policy': grid_plan['source_quality_policy'], 'grid_plan_sha256': sha256(grid_path),
        'scope': 'Canonical sparse observations verified by the bioalgo reader; no algorithm accuracy claimed'})


if __name__ == '__main__':
    main()
