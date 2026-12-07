"""Prepare complete GSE288483 observations; no invented DNA or reference labels."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread

from bioalgo.datasets import BENCH_COMMIT
from bioalgo.contracts import ObservationManifest
from bioalgo.real_benchmark import file_hash
from bioalgo.reference import load_arrays
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/public/GSE288483'
OUT = ROOT / 'data/st_cnabench/observations/GSE288483'


def gene_mapping(path):
    mapping, ambiguous = {}, set()
    with path.open() as stream:
        for row in csv.reader(stream, delimiter='\t'):
            if len(row) < 5 or row[0] not in {str(i) for i in range(1, 23)}:
                continue
            key, value = row[4], (row[0], int(row[1]) - 1, int(row[2]))
            if key in mapping and mapping[key] != value:
                ambiguous.add(key)
            mapping[key] = value
    return {k: v for k, v in mapping.items() if k not in ambiguous and v[1] >= 0 and v[2] > v[1]}


def main():
    catalog = json.loads((BASE / 'sample_catalog.json').read_text())
    hashes = {f['name']: f['sha256'] for f in catalog['files']}
    annotation = ROOT / 'external' / ('ST-CNABench-' + BENCH_COMMIT) / 'refs/hg38_genome_info/hg38_genes_annot.txt'
    upstream = json.loads((ROOT / 'data/st_cnabench/upstream.json').read_text())
    expected = next(f['sha256'] for f in upstream['files'] if f['path'] == 'refs/hg38_genome_info/hg38_genes_annot.txt')
    if file_hash(annotation) != expected:
        raise ValueError('Pinned annotation changed')
    annotations = gene_mapping(annotation)
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    for matrix in sorted((BASE / 'extracted').glob('*_matrix.mtx.gz')):
        prefix = matrix.name.removesuffix('_matrix.mtx.gz')
        paths = {key: matrix.with_name(prefix + suffix) for key, suffix in {
            'matrix': '_matrix.mtx.gz', 'features': '_features.tsv.gz', 'barcodes': '_barcodes.tsv.gz',
            'positions': '_tissue_positions_list.csv.gz'}.items()}
        for path in paths.values():
            if file_hash(path) != hashes[path.name]:
                raise ValueError('GEO source changed: ' + path.name)
        dest = OUT / prefix
        manifest_path = dest / 'manifest.json'
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text())
            ObservationManifest.model_validate(saved)
            if file_hash(dest / 'observations.npz') != saved['arrays_sha256'] or saved['annotation_sha256'] != expected:
                raise ValueError('Prepared observation changed')
            summaries.append({'dataset_id': prefix, 'status': 'verified_existing', 'shape': saved['prepared_shape']})
            continue
        with gzip.open(paths['matrix'], 'rb') as stream:
            counts = mmread(stream, spmatrix=True).tocsr().T.tocsr()
        with gzip.open(paths['features'], 'rt') as stream:
            features = list(csv.reader(stream, delimiter='\t'))
        with gzip.open(paths['barcodes'], 'rt') as stream:
            ids = [line.strip() for line in stream]
        positions = pd.read_csv(paths['positions'], header=None,
            names=['barcode', 'in_tissue', 'row', 'col', 'y', 'x']).set_index('barcode')
        if len(set(ids)) != len(ids) or positions.index.has_duplicates or counts.shape != (len(ids), len(features)):
            raise ValueError('Source identifiers or matrix dimensions invalid')
        if not set(ids) <= set(positions.index):
            raise ValueError('Missing spatial coordinates')
        positions = positions.loc[ids]
        if not np.isfinite(positions[['x', 'y']].to_numpy(float)).all():
            raise ValueError('Invalid coordinates')
        if not np.isfinite(counts.data).all() or (counts.data < 0).any() or not np.equal(counts.data, np.floor(counts.data)).all():
            raise ValueError('Matrix must contain nonnegative integer counts')
        gene_ids = [row[0].split('.')[0] for row in features]
        if len(set(gene_ids)) != len(gene_ids):
            raise ValueError('Duplicate Ensembl IDs after removing version')
        gi = [i for i, key in enumerate(gene_ids) if key in annotations and (len(features[i]) < 3 or features[i][2] == 'Gene Expression')]
        gi.sort(key=lambda i: (int(annotations[gene_ids[i]][0]), annotations[gene_ids[i]][1], gene_ids[i]))
        si = np.flatnonzero((positions.in_tissue.to_numpy() == 1) & (np.asarray(counts.sum(axis=1)).ravel() > 0))
        if not len(si) or not gi:
            raise ValueError('No eligible spots or annotated genes')
        selected = counts[si][:, gi]
        if selected.data.max(initial=0) > np.iinfo(np.int32).max:
            raise ValueError('Count exceeds int32 range')
        dense = selected.toarray().astype(np.int32)
        selected_ids = np.asarray(ids, dtype=str)[si]
        selected_genes = [gene_ids[i] for i in gi]
        intervals = [annotations[key] for key in selected_genes]
        dest.mkdir(exist_ok=False)
        np.savez_compressed(dest / 'observations.npz', counts=dense, spot_ids=selected_ids,
            section_ids=np.full(len(si), prefix), gene_ids=np.asarray(selected_genes),
            chromosomes=np.asarray([v[0] for v in intervals]), starts=np.asarray([v[1] for v in intervals]),
            ends=np.asarray([v[2] for v in intervals]), coordinates=positions[['x', 'y']].to_numpy(float)[si],
            reference_mask=np.zeros(len(si), dtype=bool), count_mask=np.ones(dense.shape, dtype=bool))
        manifest = {'id': prefix, 'dataset_id': prefix, 'schema_version': '1.0', 'origin': 'real', 'real_data': True,
            'arrays_file': 'observations.npz', 'arrays_sha256': file_hash(dest / 'observations.npz'),
            'genome_build': 'GRCh38', 'interval_convention': '0-based-half-open',
            'coordinate_units': 'full_resolution_image_pixel', 'information_tier': 'reference_free',
            'reference_provenance': 'No independent reference labels acquired; no cells marked normal',
            'morphology_kind': 'absent', 'relative_signal_units': 'log2_relative_expression',
            'source_count_shape': list(counts.shape), 'prepared_shape': list(dense.shape),
            'annotation_sha256': expected, 'annotation_commit': BENCH_COMMIT,
            'source_files': {key: {'name': path.name, 'sha256': hashes[path.name]} for key, path in paths.items()},
            'selection': 'All in-tissue nonempty source spots; all uniquely annotated autosomal gene-expression features; no size subsampling',
            'evaluation_eligibility': 'Descriptive only until independent paired truth acquired',
            'limitations': ['Public ST matrix; matched WES requires separate access.',
                'No independent tumor/clone/WGD labels.',
                'Upstream Ensembl starts interpreted as 1-based and converted to 0-based; release unspecified.']}
        ObservationManifest.model_validate(manifest)
        write_json(manifest_path, manifest)
        _, reread = load_arrays(manifest_path)
        if not np.array_equal(reread['counts'], dense) or not np.array_equal(reread['spot_ids'], selected_ids):
            raise ValueError('Prepared bundle round-trip mismatch')
        summaries.append({'dataset_id': prefix, 'status': 'completed', 'shape': list(dense.shape)})
        write_json(OUT / 'catalog.json', {'datasets': summaries, 'complete': False})
        print(json.dumps(summaries[-1]), flush=True)
        del reread, dense, counts, selected
    write_json(OUT / 'catalog.json', {'datasets': summaries, 'complete': len(summaries) == 8})


if __name__ == '__main__':
    main()
