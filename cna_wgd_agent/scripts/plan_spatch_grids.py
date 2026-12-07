"""Freeze physical-grid membership for the paper's four-platform COAD panel."""
import argparse
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np

from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/public/SPATCH_COAD'
OUT = ROOT / 'data/st_cnabench/aggregated/SPATCH_COAD/grid_plan'
PANEL = {'CosMx 6K', 'Xenium 5K', 'Visium HD FFPE', 'Stereo-seq v1.3'}


def grid_membership(coordinates, high_quality, width):
    coordinates = np.asarray(coordinates, dtype=float)
    quality = np.asarray(high_quality)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or not np.isfinite(coordinates).all():
        raise ValueError('Finite two-dimensional physical coordinates required')
    if quality.shape != (len(coordinates),) or not np.isin(quality, [0, 1]).all():
        raise ValueError('One explicit binary quality flag per observation required')
    if width not in (16, 32):
        raise ValueError('Paper grids are 16 or 32 micrometers')
    selected = np.flatnonzero(quality == 1)
    if not len(selected):
        raise ValueError('No source-quality-passing observations')
    # Origin is fixed at (0,0), not re-centered after quality filtering.
    xy = np.floor(coordinates[selected] / width).astype(np.int64)
    unique, inverse = np.unique(xy, axis=0, return_inverse=True)
    return selected, unique, inverse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qc-audit', type=Path, help='Verified detected-gene audit catalog; applies >=100 before aggregation')
    parser.add_argument('--output', type=Path, default=OUT, help='New output directory; existing outputs are never overwritten')
    args = parser.parse_args()
    out = args.output.resolve()
    audit = None
    if args.qc_audit:
        audit = json.loads(args.qc_audit.read_text())
        if audit.get('status') != 'complete' or audit.get('minimum_detected_genes') != 100:
            raise ValueError('Complete QC100 audit required')
    provenance = ROOT / 'data/st_cnabench/discovery/spatch-coordinate-provenance'
    doc = json.loads((provenance / 'documentation.json').read_text())
    if doc.get('truncated_prefix') is not False or file_hash(provenance / 'WebDocumentation.txt') != doc['text_sha256']:
        raise ValueError('Complete verified coordinate documentation required')
    text = (provenance / 'WebDocumentation.txt').read_text()
    if 'measured in micrometers' not in text or 'high-quality cell' not in text:
        raise ValueError('Expected original data-field documentation missing')
    catalog = json.loads((BASE / 'prepared_catalog.json').read_text())
    entries = [entry for entry in catalog['datasets'] if entry['platform'] in PANEL]
    if len(entries) != 4 or {entry['platform'] for entry in entries} != PANEL:
        raise ValueError('Exactly the four paper platforms required')
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in entries:
        path = ROOT / entry['path']
        source = json.loads(path.with_suffix('.source.json').read_text())
        digest = file_hash(path)
        if digest != source['sha256']:
            raise ValueError('Prepared source H5AD changed')
        data = ad.read_h5ad(path, backed='r')
        try:
            if not data.obs_names.is_unique or not data.var_names.is_unique:
                raise ValueError('Duplicate source observation/gene identifiers')
            arrays, summaries = {}, {}
            quality = data.obs['high_quality'].to_numpy()
            qc_record = None
            if audit:
                matches = [r for r in audit['datasets'] if r['share_id'] == entry['share_id']]
                if len(matches) != 1 or matches[0]['source_sha256'] != digest:
                    raise ValueError('QC audit does not identify this exact source')
                qc_record = matches[0]
                qc_path = ROOT / qc_record['qc']
                if file_hash(qc_path) != qc_record['qc_sha256']:
                    raise ValueError('QC audit arrays changed')
                with np.load(qc_path, allow_pickle=False) as qc:
                    quality = verified_qc_selection(qc, data.obs_names.to_numpy(dtype=str), quality)
            for width in (16, 32):
                selected, grids, inverse = grid_membership(data.obsm['spatial'], quality, width)
                arrays[f'grid_xy_{width}um'] = grids
                arrays[f'grid_index_{width}um'] = inverse
                occupancy = np.bincount(inverse, minlength=len(grids))
                if int(occupancy.sum()) != len(selected):
                    raise ValueError('Lost or duplicated source memberships')
                summaries[str(width)] = {'n_grids': len(grids), 'median_members': float(np.median(occupancy)),
                    'max_members': int(occupancy.max()), 'estimated_full_gene_dense_int32_bytes': len(grids) * data.n_vars * 4}
            arrays['source_indices'] = selected
            arrays['source_observation_ids'] = data.obs_names.to_numpy(dtype=str)[selected]
            dest = out / entry['share_id']
            dest.mkdir()
            np.savez_compressed(dest / 'membership.npz', **arrays)
            row = {'platform': entry['platform'], 'share_id': entry['share_id'], 'source_path': entry['path'],
                   'source_sha256': digest, 'n_source_observations': data.n_obs, 'n_source_genes': data.n_vars,
                   'n_quality_passing': len(selected), 'n_excluded_low_quality': data.n_obs - len(selected),
                   'grid_widths_um': summaries, 'membership': str((dest / 'membership.npz').relative_to(ROOT)),
                   'membership_sha256': file_hash(dest / 'membership.npz')}
            if qc_record:
                row['qc_audit_sha256'] = file_hash(args.qc_audit)
                row['qc_arrays_sha256'] = qc_record['qc_sha256']
        finally:
            data.file.close()
        with h5py.File(path) as h5:
            x = h5['X']
            if isinstance(x, h5py.Group):
                row['X_storage'] = {'encoding': str(x.attrs.get('encoding-type')), 'components':
                    {k: {'shape': list(x[k].shape), 'dtype': str(x[k].dtype), 'uncompressed_bytes': x[k].size * x[k].dtype.itemsize}
                     for k in ('data', 'indices', 'indptr') if k in x}}
            else:
                row['X_storage'] = {'encoding': 'dense', 'shape': list(x.shape), 'dtype': str(x.dtype)}
        rows.append(row)
        write_json(out / 'catalog.json', {'status': 'planning', 'datasets': rows})
        print(json.dumps(row), flush=True)
    write_json(out / 'catalog.json', {'status': 'membership_verified', 'datasets': rows,
        'coordinate_units': 'micrometers', 'coordinate_documentation_url': doc['url'],
        'coordinate_documentation_sha256': doc['sha256'], 'coordinate_documentation_text_sha256': doc['text_sha256'],
        'source_quality_policy': ('Source high_quality==1 AND >=100 detected original gene-expression features before aggregation'
                                  if audit else 'Retain exactly source high_quality==1, without tumor or clone labels'),
        'grid_policy': 'Axis-aligned floor(x/width), floor(y/width), origin=(0,0); widths 16 and 32 micrometers',
        'scope': 'Verified membership only; expression aggregation and canonical bioalgo bundles are not yet emitted',
        'limitations': ['Grid origin is an explicit implementation choice; exact unpublished benchmark origin is not known.',
                       'Full tissue retained; exact paper ROI coordinates and additional preprocessing are not reproduced.',
                       'QC100 before aggregation is an explicit implementation choice, not an exact reconstruction of unpublished preprocessing.' if audit else 'Source QC only; the general paper >=100 detected-gene filter is not applied.',
                       'Source annotations and matched scRNA are not independent DNA truth.']})


def verified_qc_selection(qc, observation_ids, source_quality):
    """Refuse stale/reordered masks and recompute the selection from audited counts."""
    ids = np.asarray(observation_ids)
    quality = np.asarray(source_quality)
    detected = qc['detected_gene_expression_features']
    if (not np.array_equal(qc['source_observation_ids'], ids)
            or quality.shape != ids.shape or not np.isin(quality, [0, 1]).all()
            or not np.array_equal(qc['source_quality'], quality == 1)):
        raise ValueError('QC observation identity or source quality mismatch')
    if (detected.shape != ids.shape or not np.issubdtype(detected.dtype, np.integer)
            or (detected < 0).any()):
        raise ValueError('Invalid detected-gene counts')
    selected = (quality == 1) & (detected >= 100)
    if not np.array_equal(qc['paper_qc100'], selected):
        raise ValueError('QC mask does not match audited counts')
    return selected


if __name__ == '__main__':
    main()
