"""Source-verified HCC-1 10x counts on native GRCh37, with explicit RNA references."""
import csv
import gzip
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from .contracts import ObservationManifest
from .observations import ObservationReader, inspect_observations
from .util import read_json, sha256, write_json

GENCODE_SHA = '9909e8123a40eca090c3f8e501633f7cc65cd6c4adb83b95009745eca3564d70'
GENCODE_URL = 'https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_19/gencode.v19.annotation.gtf.gz'
POSITION_COLUMNS = ['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row_in_fullres', 'pxl_col_in_fullres']


def checked_sources(source):
    source = Path(source).resolve()
    receipt_path = source / 'acquisition.json'
    receipt = read_json(receipt_path)
    if receipt.get('status') not in {'completed', 'verified'} or not receipt.get('files'):
        raise ValueError('Completed remote acquisition receipt required')
    files = {}
    for row in receipt['files']:
        name = row['path']
        path = (source / name).resolve()
        if not path.is_relative_to(source) or name in files:
            raise ValueError('Duplicate or escaping HCC source path')
        if path.stat().st_size != row.get('bytes', row.get('size')) or sha256(path) != row['sha256']:
            raise ValueError('HCC acquired source hash/size mismatch: ' + name)
        files[name] = path
    return receipt_path, files


def gene_annotation(path):
    """Version-stripped stable Ensembl IDs, preserving ambiguity instead of guessing."""
    candidates = defaultdict(set)
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            if line.startswith('#'):
                continue
            row = line.rstrip('\n').split('\t')
            if len(row) != 9 or row[2] != 'gene':
                continue
            match = re.search(r'(?:^|;)\s*gene_id "([^"]+)";', row[8])
            if not match:
                raise ValueError('GENCODE gene missing gene_id')
            gene_id = match[1].split('.')[0]
            chrom, start, end = row[0].removeprefix('chr'), int(row[3]) - 1, int(row[4])
            if start < 0 or end <= start:
                raise ValueError('Invalid GENCODE inclusive interval')
            candidates[gene_id].add((chrom, start, end))
    return candidates


def select_genes(features, totals, annotation):
    multiplicity = Counter(row[0].split('.')[0] for row in features)
    autosomes = {str(i) for i in range(1, 23)}
    records, selected = [], []
    for i, (original_id, symbol, kind) in enumerate(features):
        gene_id = original_id.split('.')[0]
        candidates = annotation.get(gene_id, set())
        reason = ('not_gene_expression' if kind != 'Gene Expression' else
            'duplicate_stable_id' if multiplicity[gene_id] != 1 else
            'unmapped_gene_id' if not candidates else
            'ambiguous_genomic_mapping' if len(candidates) != 1 else
            'non_autosomal' if next(iter(candidates))[0] not in autosomes else
            'unexpressed_in_retained_tissue' if totals[i] == 0 else 'retained')
        record = {'source_index': i, 'source_gene_id': original_id, 'gene_id': gene_id,
            'symbol': symbol, 'source_feature_type': kind, 'retained_tissue_counts': int(totals[i]), 'decision': reason}
        if len(candidates) == 1:
            record.update(zip(('chromosome', 'start', 'end'), next(iter(candidates))))
        records.append(record)
        if reason == 'retained':
            selected.append(i)
    selected.sort(key=lambda i: (int(records[i]['chromosome']), records[i]['start'], records[i]['end'], records[i]['gene_id']))
    if not selected:
        raise ValueError('No uniquely mapped expressed autosomal HCC genes')
    return np.asarray(selected, dtype=np.int64), records


def read_section(files, section):
    def file(name):
        return files[section + '/' + name]
    with gzip.open(file('filtered_feature_bc_matrix/features.tsv.gz'), 'rt') as stream:
        features = list(csv.reader(stream, delimiter='\t'))
    with gzip.open(file('filtered_feature_bc_matrix/barcodes.tsv.gz'), 'rt') as stream:
        ids = [line.strip() for line in stream]
    if not ids or len(set(ids)) != len(ids) or any(len(row) != 3 for row in features):
        raise ValueError('Unique nonempty barcodes and 10x three-column features required')
    with gzip.open(file('filtered_feature_bc_matrix/matrix.mtx.gz'), 'rb') as stream:
        original = mmread(stream)
    if (not sparse.issparse(original) or not np.issubdtype(original.dtype, np.integer)
            or (original.data < 0).any() or original.shape != (len(features), len(ids))):
        raise ValueError('Feature-by-barcode nonnegative integer counts required')
    counts = original.astype(np.int64).T.tocsr()
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    positions = pd.read_csv(file('spatial/tissue_positions_list.csv'), header=None, names=POSITION_COLUMNS)
    if positions.barcode.duplicated().any() or set(ids) - set(positions.barcode):
        raise ValueError('Complete unique barcode coordinate join required')
    positions = positions.set_index('barcode').loc[ids]
    tissue = positions.in_tissue.to_numpy(float)
    coordinates = positions[['pxl_col_in_fullres', 'pxl_row_in_fullres']].to_numpy(float)
    if not np.isin(tissue, [0, 1]).all() or not np.isfinite(coordinates).all():
        raise ValueError('Finite measured coordinates and binary tissue flags required')
    keep = tissue.astype(bool) & (np.asarray(counts.sum(axis=1)).ravel() > 0)
    return {'section': section, 'ids': ids, 'features': features, 'counts': counts,
        'coordinates': coordinates, 'keep': keep}


def internal_reference(ids, annotation, normal_indices):
    labels = pd.read_csv(annotation, sep='\t', header=None, names=['barcode', 'label'])
    if labels.barcode.duplicated().any() or set(labels.barcode) != set(ids) or not set(labels.label) <= {'normal', 'unknown'}:
        raise ValueError('Exact HCC-L barcode calibration annotations required')
    reference = labels.set_index('barcode').loc[ids].label.eq('normal').to_numpy()
    indices = np.loadtxt(normal_indices, dtype=np.int64, ndmin=1)
    if not np.array_equal(np.flatnonzero(reference), indices):
        raise ValueError('HCC-L annotation/zero-based normal-index alignment mismatch')
    if not reference.any() or reference.all():
        raise ValueError('HCC-L needs both calibration and non-calibration rows')
    return reference


def prepare_hcc(root, source, output, gtf=None):
    import anndata as ad
    root, source, output = Path(root), Path(source).resolve(), Path(output)
    if output.exists():
        raise FileExistsError('Fresh HCC preparation output required')
    receipt, files = checked_sources(source)
    gtf = Path(gtf) if gtf else root / 'data/spacna_hcc/references/gencode.v19.annotation.gtf.gz'
    if sha256(gtf) != GENCODE_SHA:
        raise ValueError('Pinned GENCODE v19 GRCh37 annotation required')
    annotation = gene_annotation(gtf)
    sections = {name: read_section(files, name) for name in ('HCC-1L', 'HCC-1T', 'HCC-1N')}
    if sections['HCC-1T']['features'] != sections['HCC-1N']['features']:
        raise ValueError('HCC-T and N feature axes differ; no positional concatenation allowed')
    reference_l = internal_reference(sections['HCC-1L']['ids'], files['HCC-1L/annotation.txt'], files['HCC-1L/normal.csv'])
    nt, nn = len(sections['HCC-1T']['ids']), len(sections['HCC-1N']['ids'])
    if not np.array_equal(np.loadtxt(files['HCC-1T/normal.csv'], dtype=np.int64, ndmin=1), np.arange(nt, nt + nn)):
        raise ValueError('HCC-T reference indices do not identify the entire appended N section')
    output.mkdir(parents=True, exist_ok=False)
    catalog = []
    for dataset, names in [('HCC-1L', ['HCC-1L']), ('HCC-1T', ['HCC-1T', 'HCC-1N'])]:
        destination = output / dataset
        destination.mkdir()
        pieces = [sections[name] for name in names]
        counts = sparse.vstack([p['counts'] for p in pieces], format='csr')
        features = pieces[0]['features']
        # A single-image section retains the source barcodes for exact H&E joins.
        # Namespacing is only needed for repeated 10x barcodes in the T+N input.
        ids = [(p['section'] + ':' + barcode if len(pieces) > 1 else barcode) for p in pieces for barcode in p['ids']]
        section_ids = np.asarray([p['section'] for p in pieces for _ in p['ids']])
        coordinates = np.concatenate([p['coordinates'] for p in pieces])
        retained = np.concatenate([p['keep'] for p in pieces])
        reference = reference_l if dataset == 'HCC-1L' else np.concatenate([np.zeros(nt, bool), np.ones(nn, bool)])
        rows = np.flatnonzero(retained)
        genes, gene_records = select_genes(features, np.asarray(counts[rows].sum(axis=0)).ravel(), annotation)
        if not reference[rows].any() or not (~reference[rows]).any():
            raise ValueError('Prepared HCC input needs calibration and evaluation observations')
        ad.AnnData(X=counts, obs=pd.DataFrame(index=pd.Index(ids, name='barcode')),
            var=pd.DataFrame({'gene_id': [r[0] for r in features], 'symbol': [r[1] for r in features]},
                index=pd.Index([str(i) for i in range(len(features))], name='source_feature_index'))).write_h5ad(
                    destination / 'source_counts.h5ad', compression='gzip')
        selected = [gene_records[i] for i in genes]
        np.savez_compressed(destination / 'axes.npz', source_row_indices=rows, source_gene_indices=genes,
            spot_ids=np.asarray(ids)[rows], section_ids=section_ids[rows], reference_mask=reference[rows], coordinates=coordinates[rows],
            gene_ids=np.asarray([r['gene_id'] for r in selected]), chromosomes=np.asarray([r['chromosome'] for r in selected]),
            starts=np.asarray([r['start'] for r in selected], dtype=np.int64), ends=np.asarray([r['end'] for r in selected], dtype=np.int64))
        pd.DataFrame(gene_records).to_csv(destination / 'gene_selection.tsv', sep='\t', index=False)
        pd.DataFrame({'source_row': np.arange(len(ids)), 'spot_id': ids, 'section_id': section_ids,
            'retained': retained, 'rna_calibration_reference': reference}).to_csv(destination / 'spot_selection.tsv', sep='\t', index=False)
        source_files = {name: {'name': str(path), 'sha256': sha256(path)} for name, path in files.items()
            if any(name.startswith(s + '/') for s in names) or name.startswith('metadata/HCC-1')}
        source_files['acquisition_receipt'] = {'name': str(receipt), 'sha256': sha256(receipt)}
        source_files['gene_annotation'] = {'name': str(gtf.resolve()), 'sha256': sha256(gtf)}
        meta = {'schema_version': '1.0', 'id': dataset, 'dataset_id': dataset, 'origin': 'real', 'real_data': True,
            'arrays_file': 'axes.npz', 'arrays_sha256': sha256(destination / 'axes.npz'),
            'storage_format': 'h5ad_csr_view', 'counts_file': 'source_counts.h5ad', 'counts_sha256': sha256(destination / 'source_counts.h5ad'),
            'count_mask_kind': 'all_assayed', 'genome_build': 'GRCh37', 'interval_convention': '0-based-half-open',
            'coordinate_units': 'full_resolution_image_pixel' if dataset == 'HCC-1L' else 'section_local_full_resolution_image_pixel', 'counts_units': 'integer_gene_counts',
            'morphology_kind': 'actual_he' if dataset == 'HCC-1L' else 'absent',
            'information_tier': 'rna_supplied_reference',
            'reference_provenance': ('Source Seurat-cluster RNA annotation normal barcodes, crosschecked against zero-based normal.csv; calibration only' if dataset == 'HCC-1L'
                else 'All retained HCC-1N section rows appended after HCC-1T, verified against normal.csv and source normal.R; RNA calibration only'),
            'source_count_shape': list(counts.shape), 'prepared_shape': [len(rows), len(genes)],
            'annotation_source': GENCODE_URL, 'annotation_sha256': GENCODE_SHA, 'source_files': source_files,
            'relative_signal_units': 'log2_relative_expression',
            'selection': 'All nonempty in-tissue rows; expressed uniquely mapped autosomal Gene Expression stable IDs; no size cap',
            'evaluation_eligibility': 'Matched bulk-DNA profile concordance only after separately verified WES/ST pairing and correct-build FACETS truth',
            'limitations': ['L and T are sections from one patient; N is a calibration tissue, not an independent evaluation patient.',
                'RNA calibration labels are not independent tumor-normal truth.',
                'Section-local coordinates are measured without artificial offsets; spatial methods must prohibit cross-section graph edges.',
                'T+N has separate image planes; images remain in source provenance and are not supplied as one registered morphology plane.',
                'GRCh37 gene coordinates map stable IDs from GENCODE v19; ambiguous and unmapped IDs are explicitly excluded.',
                'Bulk WES does not supply per-spot, clone, absolute-copy or historical WGD truth.']}
        if dataset == 'HCC-1L':
            image = files[dataset + '/spatial/tissue_hires_image.png']
            meta.update(image_path=str(image), image_sha256=sha256(image), coordinate_to_hires_scale=float(
                read_json(files[dataset + '/spatial/scalefactors_json.json'])['tissue_hires_scalef']))
        ObservationManifest.model_validate(meta)
        manifest = write_json(destination / 'manifest.json', meta)
        with ObservationReader(manifest) as reader:
            for start, stop, block in reader.blocks(128):
                if (block != counts[rows[start:stop]][:, genes]).nnz:
                    raise ValueError('Prepared HCC counts differ from acquired source')
        check = inspect_observations(manifest, destination / 'verification', block_rows=128)
        preparation = {'status': 'verified', 'dataset_id': dataset, 'patient_id': 'HCC-1', 'section_id': dataset,
            'shape': meta['prepared_shape'], 'calibration_references': int(reference[rows].sum()),
            'eligible_nonreference_rows': int((~reference[rows]).sum()), 'total_counts': check['total_counts'],
            'section_counts': dict(Counter(section_ids[rows])), 'gene_decisions': dict(Counter(r['decision'] for r in gene_records)),
            'source_acquisition_sha256': sha256(receipt), 'manifest_sha256': sha256(manifest),
            'complete_source_counts_preserved': True, 'size_subsampling': False,
            'count_axis_roundtrip_verified': True}
        write_json(destination / 'preparation.json', preparation)
        catalog.append({**preparation, 'manifest': str(manifest.resolve()),
            'verification': str((destination / 'verification/result.json').resolve()), 'verification_sha256': sha256(destination / 'verification/result.json'),
            'preparation': str((destination / 'preparation.json').resolve()), 'preparation_sha256': sha256(destination / 'preparation.json')})
    result = {'status': 'verified', 'patient_id': 'HCC-1', 'genome_build': 'GRCh37', 'datasets': catalog,
        'candidate_input_format': 'bioalgo_csr_v1', 'source_acquisition_sha256': sha256(receipt)}
    write_json(output / 'catalog.json', result)
    return result
