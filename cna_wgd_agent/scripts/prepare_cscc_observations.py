"""Prepare all twelve public ST-array sections with exact source spot alignment."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bioalgo.contracts import ObservationManifest
from bioalgo.datasets import BENCH_COMMIT
from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/public/GSE144240'
OUT = ROOT / 'data/st_cnabench/observations/GSE144240'


def symbol_mapping(annotation):
    candidates = {}
    with annotation.open() as stream:
        for row in csv.reader(stream, delimiter='\t'):
            if len(row) >= 5 and row[0] in {str(i) for i in range(1, 23)}:
                value = (row[4], row[0], int(row[1]) - 1, int(row[2]))
                if value[2] >= 0 and value[3] > value[2]:
                    candidates.setdefault(row[3], set()).add(value)
    return {symbol: next(iter(values)) for symbol, values in candidates.items() if len(values) == 1}


def align_positions(count_ids, positions):
    if not {'x', 'y', 'pixel_x', 'pixel_y'} <= set(positions.columns):
        raise ValueError('Missing source spot coordinates')
    grid = positions[['x', 'y']].to_numpy(float)
    if not np.isfinite(grid).all() or not np.equal(grid, np.floor(grid)).all():
        raise ValueError('Source array coordinates must be integers')
    ids = [f'{int(x)}x{int(y)}' for x, y in grid]
    if len(set(ids)) != len(ids) or len(set(count_ids)) != len(count_ids):
        raise ValueError('Duplicate source spot IDs')
    coords = pd.DataFrame(positions[['pixel_x', 'pixel_y']].to_numpy(float), index=ids)
    if not np.isfinite(coords.to_numpy()).all():
        raise ValueError('Invalid pixel coordinates')
    eligible = [i for i, name in enumerate(count_ids) if name in coords.index]
    if not eligible:
        raise ValueError('No source count/coordinate overlap')
    return np.asarray(eligible), coords.loc[[count_ids[i] for i in eligible]].to_numpy()


def main():
    sources = json.loads((BASE / 'sample_catalog.json').read_text())
    hashes = {x['name']: x['sha256'] for x in sources['files']}
    annotation = ROOT / 'external' / ('ST-CNABench-' + BENCH_COMMIT) / 'refs/hg38_genome_info/hg38_genes_annot.txt'
    index = json.loads((ROOT / 'data/st_cnabench/upstream.json').read_text())
    expected = next(x['sha256'] for x in index['files'] if x['path'] == 'refs/hg38_genome_info/hg38_genes_annot.txt')
    if file_hash(annotation) != expected:
        raise ValueError('Pinned annotation changed')
    mapping = symbol_mapping(annotation)
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for matrix in sorted((BASE / 'extracted').glob('*_stdata.tsv.gz')):
        dataset_id = matrix.name.removesuffix('_stdata.tsv.gz')
        accession, sample = dataset_id.split('_', 1)
        position_path = matrix.with_name(accession + '_spot_data-selection-' + sample + '.tsv.gz')
        paths = {'matrix': matrix, 'positions': position_path}
        for path in paths.values():
            if file_hash(path) != hashes[path.name]:
                raise ValueError('Source hash mismatch')
        dest = OUT / dataset_id
        manifest_path = dest / 'manifest.json'
        if manifest_path.exists():
            meta = json.loads(manifest_path.read_text())
            ObservationManifest.model_validate(meta)
            if file_hash(dest / 'observations.npz') != meta['arrays_sha256'] or meta['annotation_sha256'] != expected:
                raise ValueError('Prepared observation changed')
            records.append({'dataset_id': dataset_id, 'shape': meta['prepared_shape'], 'status': 'verified_existing'})
            continue
        with gzip.open(matrix, 'rt') as stream:
            symbols = next(csv.reader(stream, delimiter='\t'))[1:]
        if len(set(symbols)) != len(symbols):
            raise ValueError('Duplicate source gene symbols')
        counts = pd.read_csv(matrix, sep='\t', index_col=0)
        if counts.columns.tolist() != symbols:
            raise ValueError('Matrix header changed during parsing')
        values = counts.to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
            raise ValueError('Source expression is not nonnegative integer counts')
        si, coords = align_positions(counts.index.astype(str).tolist(), pd.read_csv(position_path, sep='\t'))
        nonempty = values[si].sum(axis=1) > 0
        si, coords = si[nonempty], coords[nonempty]
        supported = [s for s in symbols if s in mapping]
        gene_multiplicity = pd.Series([mapping[s][0] for s in supported]).value_counts()
        supported = [s for s in supported if gene_multiplicity[mapping[s][0]] == 1]
        supported.sort(key=lambda s: (int(mapping[s][1]), mapping[s][2], mapping[s][0]))
        if not supported or not len(si):
            raise ValueError('No uniquely mapped genes or nonempty selected spots')
        selected = counts.iloc[si].loc[:, supported].to_numpy()
        if selected.max() > np.iinfo(np.int32).max:
            raise ValueError('Count exceeds int32 range')
        dense = selected.astype(np.int32)
        genes = [mapping[s] for s in supported]
        dest.mkdir(exist_ok=False)
        np.savez_compressed(dest / 'observations.npz', counts=dense,
            spot_ids=counts.index.to_numpy(dtype=str)[si], section_ids=np.full(len(si), dataset_id),
            gene_ids=np.asarray([x[0] for x in genes]), chromosomes=np.asarray([x[1] for x in genes]),
            starts=np.asarray([x[2] for x in genes]), ends=np.asarray([x[3] for x in genes]),
            coordinates=coords, reference_mask=np.zeros(len(si), bool), count_mask=np.ones(dense.shape, bool))
        pd.DataFrame({'source_symbol': supported, 'gene_id': [x[0] for x in genes]}).to_csv(dest / 'gene_mapping.tsv', sep='\t', index=False)
        meta = {'id': dataset_id, 'dataset_id': dataset_id, 'origin': 'real', 'real_data': True,
            'schema_version': '1.0', 'arrays_file': 'observations.npz', 'arrays_sha256': file_hash(dest / 'observations.npz'),
            'genome_build': 'GRCh38', 'interval_convention': '0-based-half-open', 'coordinate_units': 'full_resolution_image_pixel',
            'information_tier': 'reference_free', 'reference_provenance': 'No independent reference labels acquired',
            'morphology_kind': 'absent', 'relative_signal_units': 'log2_relative_expression',
            'source_count_shape': list(counts.shape), 'prepared_shape': list(dense.shape),
            'annotation_sha256': expected, 'annotation_commit': BENCH_COMMIT,
            'source_files': {key: {'name': path.name, 'sha256': hashes[path.name]} for key, path in paths.items()},
            'selection': 'All nonempty count rows matched to original selected-spot x/y IDs; uniquely mapped autosomal gene symbols; no size subsampling',
            'evaluation_eligibility': 'Descriptive only; independent DNA/clone/tumor truth not acquired',
            'limitations': ['Historical gene symbols unmatched or ambiguous in the pinned annotation are excluded, not guessed.',
                'GRCh38 annotation starts converted from 1-based; annotation release unspecified.',
                'Pixel coordinates use source pixel_x/pixel_y without a fabricated image transform.',
                'These twelve ST-array sections are not the P6 Visium sample.']}
        ObservationManifest.model_validate(meta)
        write_json(manifest_path, meta)
        record = {'dataset_id': dataset_id, 'shape': list(dense.shape), 'status': 'completed',
                  'excluded_genes': len(symbols) - len(supported), 'excluded_count_rows': len(counts) - len(si),
                  'gene_exclusion_policy': 'Unmapped, ambiguous, non-autosomal or duplicate mapped Ensembl IDs'}
        records.append(record)
        write_json(OUT / 'catalog.json', {'datasets': records, 'complete': False})
        print(json.dumps(record), flush=True)
    write_json(OUT / 'catalog.json', {'datasets': records, 'complete': len(records) == 12})


if __name__ == '__main__':
    main()
