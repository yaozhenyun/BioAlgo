"""Uncapped P6 count preparation from the already verified small archive members."""
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread

from .contracts import ObservationManifest
from .datasets import BENCH_COMMIT, P6_URL
from .observations import ObservationReader, inspect_observations
from .paths import resolve_artifact
from .util import read_json, sha256, write_json

DATASET = 'P6_vis_rep1_full'
SECTION = 'P6_vis_rep1'


def checked_sources(root):
    base = Path(root) / 'data/P6_vis_rep1'
    receipt_path = base / 'acquisition.json'
    receipt = read_json(receipt_path)
    if receipt.get('status') != 'completed' or receipt.get('url') != P6_URL or receipt.get('benchmark_commit') != BENCH_COMMIT:
        raise ValueError('Verified official P6 acquisition receipt required')
    files = {}
    for item in receipt['files']:
        path = resolve_artifact(item['path'], root=Path(root), base=base).resolve()
        if not path.is_relative_to((base / 'acquired/P6_vis/P6_vis_rep1').resolve()):
            raise ValueError('P6 input outside the acquired section')
        if path.stat().st_size != item['size'] or sha256(path) != item['sha256']:
            raise ValueError('P6 acquired source changed')
        if path.name in files:
            raise ValueError('Duplicate P6 source filename')
        files[path.name] = path
    required = {'matrix.mtx.gz', 'features.tsv.gz', 'barcodes.tsv.gz', 'tissue_positions.csv',
                'metadata_P6_vis_rep1_tumor_normal.tsv', 'scalefactors_json.json', 'tissue_hires_image.png'}
    if not required <= files.keys():
        raise ValueError('Required complete P6 processed source missing')
    return receipt_path, files


def align_source_rows(ids, positions, labels):
    """Strict barcode joins; never zip unrelated row order or coerce labels to truth."""
    if not len(ids) or len(set(ids)) != len(ids):
        raise ValueError('Nonempty unique count barcodes required')
    required = {'barcode', 'in_tissue', 'pxl_row_in_fullres', 'pxl_col_in_fullres'}
    if not required <= set(positions.columns) or positions['barcode'].duplicated().any():
        raise ValueError('Unique source barcode coordinates required')
    if not {'Barcode', 'tumor_normal'} <= set(labels.columns) or labels['Barcode'].duplicated().any():
        raise ValueError('Unique source calibration labels required')
    pos = positions.set_index('barcode')
    annotations = labels.set_index('Barcode')
    if set(ids) - set(pos.index) or set(ids) != set(annotations.index):
        raise ValueError('Count, coordinate and calibration barcode alignment incomplete')
    pos, annotations = pos.loc[ids], annotations.loc[ids]
    tissue = pos['in_tissue'].to_numpy(float)
    if not np.isin(tissue, [0, 1]).all():
        raise ValueError('Invalid source in_tissue flag')
    coords = pos[['pxl_col_in_fullres', 'pxl_row_in_fullres']].to_numpy(float)
    if not np.isfinite(coords).all():
        raise ValueError('Nonfinite source coordinates')
    values = annotations['tumor_normal'].astype(str).to_numpy()
    if not set(values) <= {'normal', 'tumor'}:
        raise ValueError('Unknown source calibration label')
    return coords, tissue.astype(bool), values == 'normal'


def select_genes(features, totals, annotation):
    """Exact stable-ID mapping to unambiguous autosomal intervals, with exclusions."""
    candidates = defaultdict(set)
    with Path(annotation).open() as stream:
        for row in csv.reader(stream, delimiter='\t'):
            if len(row) != 4:
                raise ValueError('Unexpected pinned gene annotation format')
            start, end = int(row[2]) - 1, int(row[3])
            if start < 0 or end <= start:
                raise ValueError('Invalid pinned gene interval')
            candidates[row[0]].add((row[1], start, end))
    if len(features) != len(totals) or not all(len(row) == 3 for row in features):
        raise ValueError('10x feature count/columns mismatch')
    multiplicity = Counter(row[0] for row in features)
    records, selected = [], []
    autosomes = {str(i) for i in range(1, 23)}
    for index, (gene_id, symbol, kind) in enumerate(features):
        values = candidates.get(gene_id, set())
        reason = ('not_gene_expression' if kind != 'Gene Expression' else
                  'duplicate_source_gene_id' if multiplicity[gene_id] != 1 else
                  'unmapped_gene_id' if not values else
                  'ambiguous_genomic_mapping' if len(values) != 1 else
                  'non_autosomal' if next(iter(values))[0] not in autosomes else
                  'unexpressed_in_retained_tissue' if totals[index] == 0 else 'retained')
        record = {'source_index': index, 'gene_id': gene_id, 'symbol': symbol,
                  'source_feature_type': kind, 'retained_tissue_counts': int(totals[index]), 'decision': reason}
        if len(values) == 1:
            record.update(zip(('chromosome', 'start', 'end'), next(iter(values))))
        records.append(record)
        if reason == 'retained':
            selected.append(index)
    selected.sort(key=lambda i: (int(records[i]['chromosome']), records[i]['start'], records[i]['end'], records[i]['gene_id']))
    if not selected:
        raise ValueError('No expressed uniquely mapped autosomal genes')
    return np.asarray(selected, dtype=np.int64), records


def prepare_full_p6(root, output):
    import anndata as ad
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError('A fresh full-P6 output directory is required')
    receipt, files = checked_sources(root)
    annotation = root / f'external/ST-CNABench-{BENCH_COMMIT}/refs/hg38_genome_info/hg38_genes_simple.txt'
    upstream = read_json(root / 'data/st_cnabench/upstream.json')
    expected = next(item['sha256'] for item in upstream['files'] if item['path'] == 'refs/hg38_genome_info/hg38_genes_simple.txt')
    if sha256(annotation) != expected:
        raise ValueError('Pinned genomic annotation changed')
    with gzip.open(files['features.tsv.gz'], 'rt') as stream:
        features = list(csv.reader(stream, delimiter='\t'))
    with gzip.open(files['barcodes.tsv.gz'], 'rt') as stream:
        ids = [line.strip() for line in stream]
    with gzip.open(files['matrix.mtx.gz'], 'rb') as stream:
        original = mmread(stream)
    if (not np.issubdtype(original.dtype, np.integer) or (original.data < 0).any()
            or original.shape != (len(features), len(ids))):
        raise ValueError('Source must be nonnegative integer feature-by-barcode counts')
    matrix = original.astype(np.int64).T.tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    coords, in_tissue, reference = align_source_rows(ids, pd.read_csv(files['tissue_positions.csv']),
        pd.read_csv(files['metadata_P6_vis_rep1_tumor_normal.tsv'], sep='\t'))
    nonempty = np.asarray(matrix.sum(axis=1)).ravel() > 0
    rows = np.flatnonzero(in_tissue & nonempty)
    if not len(rows):
        raise ValueError('No nonempty tissue spots')
    totals = np.asarray(matrix[rows].sum(axis=0)).ravel()
    genes, gene_records = select_genes(features, totals, annotation)
    output.mkdir(parents=True, exist_ok=False)
    # Full original matrix stays sparse and preserves every source feature/row.
    source = ad.AnnData(X=matrix, obs=pd.DataFrame(index=pd.Index(ids, name='barcode')),
        var=pd.DataFrame({'gene_id': [row[0] for row in features], 'symbol': [row[1] for row in features]},
                         index=pd.Index([str(i) for i in range(len(features))], name='source_feature_index')))
    source.write_h5ad(output / 'source_counts.h5ad', compression='gzip')
    selected = [gene_records[i] for i in genes]
    np.savez_compressed(output / 'axes.npz', source_row_indices=rows, source_gene_indices=genes,
        spot_ids=np.asarray(ids)[rows], section_ids=np.full(len(rows), SECTION),
        gene_ids=np.asarray([r['gene_id'] for r in selected]), chromosomes=np.asarray([r['chromosome'] for r in selected]),
        starts=np.asarray([r['start'] for r in selected], dtype=np.int64), ends=np.asarray([r['end'] for r in selected], dtype=np.int64),
        coordinates=coords[rows], reference_mask=reference[rows])
    pd.DataFrame(gene_records).to_csv(output / 'gene_selection.tsv', sep='\t', index=False)
    pd.DataFrame({'source_row': np.arange(len(ids)), 'barcode': ids, 'in_tissue': in_tissue,
                  'nonempty': nonempty, 'retained': in_tissue & nonempty, 'rna_calibration_reference': reference}).to_csv(
                      output / 'spot_selection.tsv', sep='\t', index=False)
    source_files = {name: {'name': str(path.resolve()), 'sha256': sha256(path)} for name, path in files.items()}
    source_files['acquisition_receipt'] = {'name': str(receipt.resolve()), 'sha256': sha256(receipt)}
    meta = {'schema_version': '1.0', 'id': DATASET, 'dataset_id': DATASET, 'origin': 'real', 'real_data': True,
        'arrays_file': 'axes.npz', 'arrays_sha256': sha256(output / 'axes.npz'),
        'storage_format': 'h5ad_csr_view', 'counts_file': 'source_counts.h5ad', 'counts_sha256': sha256(output / 'source_counts.h5ad'),
        'count_mask_kind': 'all_assayed', 'genome_build': 'GRCh38', 'interval_convention': '0-based-half-open',
        'coordinate_units': 'full_resolution_image_pixel', 'counts_units': 'integer_gene_counts',
        'morphology_kind': 'actual_he', 'image_path': str(files['tissue_hires_image.png'].resolve()),
        'coordinate_to_hires_scale': float(read_json(files['scalefactors_json.json'])['tissue_hires_scalef']),
        'information_tier': 'rna_supplied_reference', 'reference_provenance': 'Published marker/SPACET-derived normal annotations for calibration only, not independent tumor truth',
        'source_count_shape': list(matrix.shape), 'prepared_shape': [len(rows), len(genes)],
        'annotation_source': str(annotation.resolve()), 'annotation_sha256': expected, 'annotation_commit': BENCH_COMMIT,
        'source_files': source_files, 'relative_signal_units': 'log2_relative_expression',
        'selection': 'All nonempty in-tissue count rows; all expressed uniquely mapped autosomal Gene Expression features; no row/gene size cap',
        'evaluation_eligibility': 'Real execution/descriptive assessment; independent matched DNA and WGD truth unavailable',
        'limitations': ['Same physical P6 section as the legacy capped view; not an additional patient or biological replicate.',
            'Pinned annotation starts interpreted as 1-based inclusive and converted to half-open; release unspecified, no fine-boundary accuracy claim.',
            'No RNA-derived calibration annotation is promoted to independent tumor-normal truth.',
            'Genomic mapping/expression filtering is explicit; this preparation is not a reproduction of every paper caller preprocessing recipe.']}
    ObservationManifest.model_validate(meta)
    manifest = write_json(output / 'manifest.json', meta)
    # Independently read every prepared row block and compare counts with source slices.
    with ObservationReader(manifest) as reader:
        for start, stop, block in reader.blocks(128):
            if (block != matrix[rows[start:stop]][:, genes]).nnz:
                raise ValueError('Prepared/source count mismatch')
    verified = inspect_observations(manifest, output / 'verification', block_rows=128)
    preparation = {'status': 'verified', 'dataset_id': DATASET, 'patient_id': 'P6', 'section_id': SECTION,
        'source_shape': list(matrix.shape), 'prepared_shape': meta['prepared_shape'],
        'excluded_spots': int(len(ids) - len(rows)), 'gene_decisions': dict(Counter(row['decision'] for row in gene_records)),
        'calibration_references': int(reference[rows].sum()), 'total_counts': verified['total_counts'],
        'no_size_subsampling': True, 'complete_source_matrix_preserved': True,
        'manifest_sha256': sha256(manifest), 'source_receipt_sha256': sha256(receipt),
        'gene_selection_sha256': sha256(output / 'gene_selection.tsv'), 'spot_selection_sha256': sha256(output / 'spot_selection.tsv'),
        'verification_sha256': sha256(output / 'verification/result.json'), 'new_download_bytes': 0,
        'scope': 'Full retained-tissue input from existing processed archive; no independent DNA or WGD accuracy claim'}
    write_json(output / 'preparation.json', preparation)
    write_json(output / 'catalog.json', {'status': 'verified', 'datasets': [{'id': DATASET, 'patient_id': 'P6',
        'section_id': SECTION, 'shape': meta['prepared_shape'], 'manifest': str(manifest.resolve()),
        'manifest_sha256': sha256(manifest), 'verification': str((output / 'verification/result.json').resolve()),
        'verification_sha256': sha256(output / 'verification/result.json'), 'preparation': str((output / 'preparation.json').resolve()),
        'preparation_sha256': sha256(output / 'preparation.json'), 'same_section_as': SECTION}]})
    return preparation
