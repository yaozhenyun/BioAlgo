"""Prepare public GEO P6 replicate 2 and a two-section P6 panel, without model runs."""
import csv
import gzip
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.io import mmread

from bioalgo.contracts import ObservationManifest
from bioalgo.datasets import BENCH_COMMIT
from bioalgo.observations import ObservationReader, inspect_observations
from bioalgo.p6_observations import select_genes
from bioalgo.real_benchmark import checked_facets_truth
from bioalgo.util import read_json, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
DATASET = 'P6_vis_rep2_full'
SECTION = 'P6_vis_rep2'


def main():
    base = ROOT / 'data/P6_vis_rep2'
    output = ROOT / 'data/st_cnabench/observations' / DATASET
    panel_dir = ROOT / 'data/st_cnabench/observations/P6'
    protocol_path = ROOT / 'configs/real_benchmark_p6_two_sections.json'
    if any(p.exists() for p in (output, panel_dir, protocol_path)):
        raise FileExistsError('Preparation requires fresh output paths; existing data are never overwritten')
    receipt_path = base / 'acquisition.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8-sig'))
    if (receipt.get('status') != 'downloaded' or receipt.get('accession') != 'GSM4565826'
            or receipt.get('patient_id') != 'P6' or receipt.get('section_id') != SECTION):
        raise ValueError('Expected official P6 replicate 2 acquisition')
    files = {}
    for item in receipt['files']:
        path = (base / item['path']).resolve()
        if (not path.is_relative_to(base.resolve()) or path.stat().st_size != item['bytes']
                or sha256(path) != item['sha256']):
            raise ValueError('Acquired file integrity mismatch')
        # Reading the complete gzip stream verifies its CRC, including image files.
        with gzip.open(path, 'rb') as stream:
            while stream.read(1024 * 1024):
                pass
        files[item['name']] = path
    required = ['GSM4565826_' + suffix for suffix in (
        'matrix.mtx.gz', 'features.tsv.gz', 'barcodes.tsv.gz',
        'P6_rep2_tissue_positions_list.csv.gz', 'P6_rep2_scalefactors_json.json.gz',
        'P6_rep2_tissue_hires_image.png.gz')]
    if set(files) != set(required):
        raise ValueError('Expected all six GEO sample supplements')
    with gzip.open(files[required[0]], 'rb') as stream:
        original = mmread(stream)
    with gzip.open(files[required[1]], 'rt') as stream:
        features = list(csv.reader(stream, delimiter='\t'))
    with gzip.open(files[required[2]], 'rt') as stream:
        ids = [line.strip() for line in stream]
    if (len(set(ids)) != len(ids) or not ids or original.shape != (len(features), len(ids))
            or not np.issubdtype(original.dtype, np.integer) or (original.data < 0).any()):
        raise ValueError('Invalid count dimensions, barcodes, or integer counts')
    matrix = original.astype(np.int64).T.tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    positions = pd.read_csv(files[required[3]], header=None,
        names=['barcode', 'in_tissue', 'array_row', 'array_col', 'y', 'x'])
    if positions.barcode.duplicated().any() or not set(ids) <= set(positions.barcode):
        raise ValueError('Count barcodes must match unique spatial coordinates')
    pos = positions.set_index('barcode').loc[ids]
    coords = pos[['x', 'y']].to_numpy(float)
    tissue = pos.in_tissue.to_numpy()
    if not np.isfinite(coords).all() or not np.isin(tissue, [0, 1]).all():
        raise ValueError('Invalid coordinates or tissue flags')
    nonempty = np.asarray(matrix.sum(axis=1)).ravel() > 0
    rows = np.flatnonzero((tissue == 1) & nonempty)
    if not len(rows):
        raise ValueError('No nonempty in-tissue spots')
    annotation = ROOT / f'external/ST-CNABench-{BENCH_COMMIT}/refs/hg38_genome_info/hg38_genes_simple.txt'
    expected = next(x['sha256'] for x in read_json(ROOT / 'data/st_cnabench/upstream.json')['files']
                    if x['path'] == 'refs/hg38_genome_info/hg38_genes_simple.txt')
    if sha256(annotation) != expected:
        raise ValueError('Pinned gene annotation changed')
    genes, records = select_genes(features, np.asarray(matrix[rows].sum(axis=0)).ravel(), annotation)
    # Validate the existing shared reference, without copying it into candidate inputs.
    truth_path = ROOT / 'data/st_cnabench/truth/P6_facets/P6_vis_rep1_full.truth.json'
    truth, vcf = checked_facets_truth(truth_path, require_minor=False)
    if truth['patient_id'] != 'P6':
        raise ValueError('Shared WES must belong to P6')
    output.mkdir(parents=True)
    source = ad.AnnData(X=matrix,
        obs=pd.DataFrame(index=pd.Index(ids, name='barcode')),
        var=pd.DataFrame({'gene_id': [f[0] for f in features], 'symbol': [f[1] for f in features]},
                         index=pd.Index([str(i) for i in range(len(features))], name='source_feature_index')))
    source.write_h5ad(output / 'source_counts.h5ad', compression='gzip')
    selected = [records[i] for i in genes]
    np.savez_compressed(output / 'axes.npz', source_row_indices=rows, source_gene_indices=genes,
        spot_ids=np.asarray(ids)[rows], section_ids=np.full(len(rows), SECTION),
        gene_ids=np.asarray([r['gene_id'] for r in selected]),
        chromosomes=np.asarray([r['chromosome'] for r in selected]),
        starts=np.asarray([r['start'] for r in selected], dtype=np.int64),
        ends=np.asarray([r['end'] for r in selected], dtype=np.int64),
        coordinates=coords[rows], reference_mask=np.zeros(len(rows), dtype=bool))
    with gzip.open(files[required[4]], 'rt') as stream:
        scale = json.load(stream)
    with gzip.open(files[required[5]], 'rb') as stream:
        (output / 'tissue_hires_image.png').write_bytes(stream.read())
    from PIL import Image
    with Image.open(output / 'tissue_hires_image.png') as image:
        image.verify()
    pd.DataFrame(records).to_csv(output / 'gene_selection.tsv', sep='\t', index=False)
    pd.DataFrame({'source_row': np.arange(len(ids)), 'barcode': ids, 'in_tissue': tissue,
                  'nonempty': nonempty, 'retained': (tissue == 1) & nonempty}).to_csv(
                      output / 'spot_selection.tsv', sep='\t', index=False)
    manifest = dict(schema_version='1.0', id=DATASET, dataset_id=DATASET, origin='real', real_data=True,
        arrays_file='axes.npz', arrays_sha256=sha256(output / 'axes.npz'),
        storage_format='h5ad_csr_view', counts_file='source_counts.h5ad',
        counts_sha256=sha256(output / 'source_counts.h5ad'), count_mask_kind='all_assayed',
        genome_build='GRCh38', interval_convention='0-based-half-open',
        coordinate_units='full_resolution_image_pixel', counts_units='integer_gene_counts',
        morphology_kind='actual_he', image_path=str(output / 'tissue_hires_image.png'),
        coordinate_to_hires_scale=float(scale['tissue_hires_scalef']), information_tier='rna_reference_free',
        reference_provenance='No replicate-2 normal annotations acquired; all-false reference mask means unknown, not all-tumor',
        source_count_shape=list(matrix.shape), prepared_shape=[len(rows), len(genes)],
        annotation_source=str(annotation), annotation_sha256=expected, annotation_commit=BENCH_COMMIT,
        source_files={name: {'name': str(path), 'sha256': sha256(path)} for name, path in files.items()},
        relative_signal_units='log2_relative_expression',
        selection='All nonempty in-tissue source spots; all expressed uniquely mapped autosomal genes; no size cap',
        evaluation_eligibility='Reference-free input ready; shared patient WES linked in P6 catalog. Rep1-equivalent CNA scoring awaits explicit rep2 region/calibration selection.',
        missing_resources=['Replicate-2 tumor/normal or calibration annotations', 'RNA BAM for allele-aware methods'],
        limitations=['Same patient as rep1; not an independent patient or held-out patient test.',
            'Original GEO Space Ranger 1.0.0 processing differs from benchmark demo reprocessing; no exact preprocessing equivalence claimed.',
            'GEO metadata inconsistently lists GRCh38 v93 in processing prose and v86 in Genome_build; annotation mapping is recorded explicitly.',
            'Never transfer rep1 labels by shared 10x barcode: barcode sequences can recur in different sections.',
            'Shared bulk WES does not measure each spot or establish clone/WGD truth.'])
    manifest['source_files']['acquisition_receipt'] = {'name': str(receipt_path), 'sha256': sha256(receipt_path)}
    ObservationManifest.model_validate(manifest)
    manifest_path = write_json(output / 'manifest.json', manifest)
    with ObservationReader(manifest_path) as reader:
        for start, stop, block in reader.blocks(128):
            if (block != matrix[rows[start:stop]][:, genes]).nnz:
                raise ValueError('Prepared counts differ from original GEO source')
        if reader.axes['reference_mask'].any():
            raise ValueError('Unexpected transferred normal labels')
    verification = inspect_observations(manifest_path, output / 'verification', block_rows=128)
    preparation = dict(status='verified', patient_id='P6', section_id=SECTION, dataset_id=DATASET,
        source_shape=list(matrix.shape), prepared_shape=manifest['prepared_shape'],
        source_bytes=sum(x['bytes'] for x in receipt['files']), no_size_subsampling=True,
        gene_decisions=dict(Counter(r['decision'] for r in records)),
        manifest_sha256=sha256(manifest_path), reference_spots=0,
        verification_sha256=sha256(output / 'verification/result.json'), total_counts=verification['total_counts'])
    write_json(output / 'preparation.json', preparation)
    panel_dir.mkdir(parents=True)
    sections = []
    for section in ('P6_vis_rep1', SECTION):
        path = ROOT / f'data/st_cnabench/observations/{section}_full/manifest.json'
        meta = read_json(path)
        sections.append(dict(id=section + '_full', patient_id='P6', section_id=section,
            accession='GSM4565825' if section.endswith('rep1') else 'GSM4565826',
            manifest=str(path.relative_to(ROOT)), manifest_sha256=sha256(path),
            shape=meta['prepared_shape'], information_tier=meta['information_tier'],
            shared_wes_reference='P6_tumor_normal_WES',
            rep1_equivalent_cna_scoring_ready=section.endswith('rep1')))
    catalog = dict(status='verified', patient_id='P6', independent_patients=1, sections=sections,
        shared_wes=dict(id='P6_tumor_normal_WES', tumor_geo='GSM4284258', normal_geo='GSM4284259',
            source_truth_manifest=str(truth_path.relative_to(ROOT)), source_truth_manifest_sha256=sha256(truth_path),
            facets_vcf=str(vcf.relative_to(ROOT)), facets_vcf_sha256=sha256(vcf),
            scope='Patient-level shared bulk WES reference, not separate section DNA measurements'),
        protocol=str(protocol_path.relative_to(ROOT)),
        limitations=['Rep2 normal/tumor labels unavailable; rep1 labels are not copied.',
                     'Different upstream processing versions; do not pool counts or claim an identical processing pipeline.'])
    protocol = deepcopy(read_json(ROOT / 'configs/real_benchmark_p6_full_dna.json'))
    rep2 = deepcopy(protocol['datasets'][0])
    rep2.update(id='P6-Visium-rep2-full', observation=str(manifest_path.relative_to(ROOT)), section_id=SECTION)
    for entry in rep2['evaluations']:
        if entry['task'] in {'cna_profile', 'segmentation_accuracy'}:
            entry.pop('truth', None)
            entry.update(unavailable_kind='blocked', unavailable_reason='Patient P6 WES is available and linked in the two-section catalog, but rep2 lacks a frozen tumor-region/calibration selection; do not treat all tissue spots as tumor.')
        elif entry['task'] == 'tumor_normal':
            entry.update(unavailable_kind='blocked', unavailable_reason='No replicate-2 tumor-normal ground-truth labels acquired.')
        elif entry['task'] == 'subclone_detection_organ':
            entry.update(unavailable_kind='blocked', unavailable_reason='Two P6 sections are present, but no verified cross-section clone labels are available.')
    protocol['datasets'].append(rep2)
    protocol['scope'] = 'Two P6 sections, one patient, shared patient-level WES. Rep1 retains its existing evaluation contract. Rep2 is ready for reference-free RNA execution; equivalent DNA scoring awaits explicit region/calibration selection. No algorithm run performed during acquisition.'
    write_json(protocol_path, protocol)
    catalog['protocol_sha256'] = sha256(protocol_path)
    write_json(panel_dir / 'catalog.json', catalog)
    print(json.dumps(preparation, indent=2), flush=True)


if __name__ == '__main__':
    main()
