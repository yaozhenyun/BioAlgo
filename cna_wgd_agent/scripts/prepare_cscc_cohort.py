"""Prepare P5/P9 complete RNA, actual H&E and provisional bulk DNA references.

Fresh destinations only. Reuse P2's exact symbol selection and input contract;
verify source receipts, every retained count, image coordinates and DNA hashes.
No inference and no fabricated reference labels or missing count rows.
"""
import argparse
import csv
import gzip
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from prepare_p2_full import select_symbols, IMAGE
import anndata as ad
import numpy as np
import pandas as pd
from PIL import Image
from scipy import io, sparse
from bioalgo.contracts import ObservationManifest
from bioalgo.datasets import BENCH_COMMIT
from bioalgo.observations import ObservationReader, inspect_observations
from bioalgo.real_benchmark import checked_facets_truth
from bioalgo.util import sha256, write_json

EXPECTED = {'P5': (4284318, 'SRR11870475', 'SRR11870476'),
            'P9': (4284321, 'SRR11870483', 'SRR11870484')}


def prepare(patient, raw, review_root, run_root):
    first, tumor, normal = EXPECTED[patient]
    obs_root = ROOT / 'data/st_cnabench/observations'
    truth_dir = ROOT / f'data/st_cnabench/truth/{patient}_facets'
    catalog = obs_root / patient / 'catalog.json'
    targets = [run_root, truth_dir, catalog.parent] + [obs_root / f'{patient}_ST_rep{r}_full' for r in (1, 2, 3)]
    if any(p.exists() for p in targets):
        raise FileExistsError('Fresh patient destinations required: ' + patient)
    receipt_path = raw / 'spatial-acquisition.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8-sig'))
    assert json.loads((raw / 'COMPLETE.json').read_text())['status'] == 'complete'
    pairs = pd.read_csv(raw / 'patient_pairs.tsv', sep='\t').set_index('patient')
    assert pairs.loc[patient, 'tumor_run'] == tumor and pairs.loc[patient, 'normal_run'] == normal
    reference_path = review_root / 'ground_truth_reference_manifest.json'
    reference = json.loads(reference_path.read_text())
    reviewed = next(p for p in reference['patients'] if p['patient'] == patient)
    assert reviewed['review_status'] == 'REVIEWED_PROVISIONAL_TOTAL_COPY_REFERENCE'
    assert reviewed['formal_ground_truth_accepted'] is False
    assert sha256(review_root / reviewed['review_path']) == reviewed['review_sha256']
    for artifact in reviewed['artifacts']:
        assert sha256(review_root / artifact['path']) == artifact['sha256']
    source_vcf = next(review_root / a['path'] for a in reviewed['artifacts'] if a['path'].endswith('.vcf.gz'))
    with gzip.open(source_vcf, 'rb') as handle:
        vcf_bytes = handle.read()
    assert '##reference=hg38\n' in vcf_bytes.decode()
    records = [s for s in vcf_bytes.decode().splitlines() if s and not s.startswith('#')]
    assert len(records) == reviewed['segments']
    annotation = ROOT / f'external/ST-CNABench-{BENCH_COMMIT}/refs/hg38_genome_info/hg38_genes_annot.txt'
    upstream = json.loads((ROOT / 'data/st_cnabench/upstream.json').read_text())
    annotation_hash = next(f['sha256'] for f in upstream['files'] if f['path'] == 'refs/hg38_genome_info/hg38_genes_annot.txt')
    assert sha256(annotation) == annotation_hash
    lock = json.loads((ROOT / 'external/copykat-source-lock.json').read_text())
    for name, digest in lock['files'].items():
        assert sha256(ROOT / 'external/copykat' / name) == digest
    template = json.loads((obs_root / 'P2_ST_rep1_full/manifest.json').read_text())
    ck_template = json.loads((ROOT / 'runs/copykat-p2-20261007-a4/rep1/protocol.json').read_text())
    truth_dir.mkdir(parents=True)
    vcf = truth_dir / source_vcf.name.removesuffix('.gz')
    vcf.write_bytes(vcf_bytes)
    for name in (source_vcf.name, 'segments.tsv', 'summary-header.txt', 'cnv_facets_ordered.provenance.json'):
        shutil.copyfile(source_vcf.parent / name, truth_dir / name)
    acquisition = write_json(truth_dir / 'acquisition.json', dict(
        status='verified_local_copy', patient_id=patient, source_vcf=str(source_vcf),
        source_vcf_sha256=sha256(source_vcf), uncompressed_vcf_sha256=sha256(vcf),
        reference_manifest_sha256=sha256(reference_path), review_sha256=reviewed['review_sha256'],
        pairing_table=str(raw / 'patient_pairs.tsv'), pairing_table_sha256=sha256(raw / 'patient_pairs.tsv'),
        tumor_run=tumor, normal_run=normal, scientific_status='provisional_not_accepted_ground_truth',
        formal_ground_truth_accepted=False, conversion='Lossless gzip decompression; all original records retained'))
    run_root.mkdir(parents=True)
    shutil.copyfile(Path(__file__), run_root / 'prepare_cscc_cohort.used.py')
    sections, truth_cases = [], []
    for rep in (1, 2, 3):
        section, gsm = f'{patient}_ST_rep{rep}', f'GSM{first + rep}'
        dataset = section + '_full'
        directory = raw / 'spatial_RNA' / patient / gsm
        items = [x for x in receipt if x['patient'] == patient and x['geo'] == gsm]
        assert len(items) == 3
        files = {}
        for item in items:
            name = item['file'].replace('\\', '/').split('/')[-1]
            path = directory / name
            assert path.stat().st_size == item['bytes'] and sha256(path) == item['sha256'], name
            files[name] = path
        matrix_path = directory / f'{gsm}_{section}_stdata.tsv.gz'
        positions_path = directory / f'{gsm}_spot_data-selection-{section}.tsv.gz'
        with gzip.open(matrix_path, 'rt') as handle:
            symbols = next(csv.reader(handle, delimiter='\t'))[1:]
        assert len(set(symbols)) == len(symbols)
        frame = pd.read_csv(matrix_path, sep='\t', index_col=0)
        assert list(frame.columns) == symbols and frame.index.is_unique
        dense = frame.to_numpy()
        assert np.isfinite(dense).all() and (dense >= 0).all() and (dense == np.floor(dense)).all()
        matrix, ids = sparse.csr_matrix(dense, dtype=np.int64), frame.index.to_numpy(dtype=str)
        del dense, frame
        positions = pd.read_csv(positions_path, sep='\t')
        for key in ('x', 'y'):
            assert np.isfinite(positions[key]).all() and (positions[key] == np.floor(positions[key])).all()
        positions['spot_id'] = positions.x.astype(int).astype(str) + 'x' + positions.y.astype(int).astype(str)
        assert positions.spot_id.is_unique
        missing = sorted(set(positions.spot_id) - set(ids))
        selected_mask = np.isin(ids, positions.spot_id)
        nonempty = np.asarray(matrix.sum(axis=1)).ravel() > 0
        rows = np.flatnonzero(selected_mask & nonempty)
        coords = positions.set_index('spot_id').loc[ids[rows], ['pixel_x', 'pixel_y']].to_numpy(float)
        assert len(rows) and np.isfinite(coords).all()
        genes, decisions = select_symbols(symbols, np.asarray(matrix[rows].sum(axis=0)).ravel(), annotation)
        selected = [decisions[i] for i in genes]
        out = obs_root / dataset
        out.mkdir()
        source = ad.AnnData(X=matrix, obs=pd.DataFrame(index=pd.Index(ids, name='spot_id')),
            var=pd.DataFrame({'symbol': symbols, 'gene_id': [r['gene_id'] for r in decisions]},
                index=pd.Index([str(i) for i in range(len(symbols))], name='source_feature_index')))
        source.write_h5ad(out / 'source_counts.h5ad', compression='gzip')
        np.savez_compressed(out / 'axes.npz', source_row_indices=rows, source_gene_indices=genes,
            spot_ids=ids[rows], section_ids=np.full(len(rows), section),
            gene_ids=np.asarray([r['gene_id'] for r in selected]), chromosomes=np.asarray([r['chromosome'] for r in selected]),
            starts=np.asarray([r['start'] for r in selected], dtype=np.int64), ends=np.asarray([r['end'] for r in selected], dtype=np.int64),
            coordinates=coords, reference_mask=np.zeros(len(rows), dtype=bool))
        pd.DataFrame(decisions).to_csv(out / 'gene_selection.tsv', sep='\t', index=False)
        pd.DataFrame(dict(source_row=np.arange(len(ids)), spot_id=ids, selected_in_source=selected_mask,
            nonempty=nonempty, retained=selected_mask & nonempty)).to_csv(out / 'spot_selection.tsv', sep='\t', index=False)
        positions.to_csv(out / 'source_spot_coordinates.tsv', sep='\t', index=False)
        positions.loc[positions.spot_id.isin(missing)].to_csv(out / 'selected_spots_without_counts.tsv', sep='\t', index=False)
        image_path = out / 'tissue_image.jpg'
        with gzip.open(directory / f'{gsm}_{section}.jpg.gz', 'rb') as handle:
            image_path.write_bytes(handle.read())
        with Image.open(image_path) as image:
            image_size = list(image.size)
            image.verify()
        assert (coords >= 0).all() and (coords[:, 0] < image_size[0]).all() and (coords[:, 1] < image_size[1]).all()
        meta = deepcopy(template)
        meta.update(id=dataset, dataset_id=dataset, arrays_sha256=sha256(out / 'axes.npz'),
            counts_sha256=sha256(out / 'source_counts.h5ad'), image_path=str(image_path),
            reference_provenance=f'No {patient} external normal labels; all-false reference_mask means unknown, not all-tumor',
            source_count_shape=list(matrix.shape), prepared_shape=[len(rows), len(genes)],
            annotation_source=str(annotation), annotation_sha256=annotation_hash,
            source_files={name: dict(name=str(path), sha256=sha256(path)) for name, path in files.items()},
            evaluation_eligibility='Exploratory patient-level bulk DNA concordance; FACETS remains provisional',
            limitations=['ST-array sections are repeated samples of one patient.',
                'Only exact unambiguous expressed autosomal symbol mappings retained.',
                'Source pixel coordinates preserved without invented registration.',
                'Selected coordinates absent from measured counts excluded explicitly: ' + ', '.join(missing),
                'No independently annotated tumor region; all retained tissue used for bulk comparison.',
                'Patient pairing follows published metadata; no independent genetic identity confirmation.',
                'All-false reference mask is not a malignant-cell label.'])
        meta['source_files']['acquisition_receipt'] = dict(name=str(receipt_path), sha256=sha256(receipt_path))
        ObservationManifest.model_validate(meta)
        manifest = write_json(out / 'manifest.json', meta)
        with ObservationReader(manifest) as reader:
            for start, stop, block in reader.blocks(128):
                assert (block != matrix[rows[start:stop]][:, genes]).nnz == 0
            assert not reader.axes['reference_mask'].any()
        reread = ad.read_h5ad(out / 'source_counts.h5ad')
        assert reread.shape == matrix.shape and (reread.X != matrix).nnz == 0
        inspected = inspect_observations(manifest, out / 'verification', block_rows=128)
        preparation = dict(status='verified', patient_id=patient, section_id=section, dataset_id=dataset,
            source_shape=list(matrix.shape), prepared_shape=meta['prepared_shape'], source_selected_spots=len(positions),
            selected_spots_without_counts=missing, reference_spots=0, source_image_size=image_size,
            all_source_counts_roundtrip_exact=True, all_selected_counts_roundtrip_exact=True,
            gene_decisions=dict(Counter(r['decision'] for r in decisions)), selected_total_counts=inspected['total_counts'],
            manifest_sha256=sha256(manifest), preparer_sha256=sha256(Path(__file__)))
        write_json(out / 'preparation.json', preparation)
        truth = dict(kind='matched_bulk_dna', dataset_id=dataset, patient_id=patient, section_id=section,
            genome_build='GRCh38', interval_convention='1-based-inclusive', facets_vcf=vcf.name, sha256=sha256(vcf),
            pairing_source=f'Patient pairing table {patient}: tumor {tumor}, normal {normal}; GEO {gsm}',
            pairing_configuration_sha256=sha256(raw / 'patient_pairs.tsv'), source_acquisition=str(acquisition),
            source_acquisition_sha256=sha256(acquisition), observation_manifest_sha256=sha256(manifest),
            reference_scope='Provisional patient-level bulk DNA; no spot/clone/absolute-copy/WGD truth',
            total_copy_records=len(records), scientific_status='provisional_not_accepted_ground_truth',
            formal_ground_truth_accepted=False, purity=reviewed['purity'],
            limitations=['FACETS fit has not been independently validated.',
                'No genetic identity or same-section DNA confirmation.',
                'Original uncertain segments and missing minor copy states remain unchanged.'])
        tm = write_json(truth_dir / f'{dataset}.truth.json', truth)
        checked_facets_truth(tm, require_minor=False)
        truth_cases.append(dict(dataset_id=dataset, truth=str(tm.relative_to(ROOT)), truth_sha256=sha256(tm)))
        run = run_root / f'rep{rep}'
        inputs = run / 'input'
        inputs.mkdir(parents=True)
        selected_counts = matrix[rows][:, genes]
        io.mmwrite(inputs / 'counts.mtx', selected_counts.T, field='integer')
        roundtrip = io.mmread(inputs / 'counts.mtx', spmatrix=True).T.tocsr()
        assert roundtrip.shape == selected_counts.shape and (roundtrip != selected_counts).nnz == 0
        (inputs / 'genes.txt').write_text('\n'.join(r['gene_id'] for r in selected) + '\n')
        (inputs / 'spots.txt').write_text('\n'.join(ids[rows]) + '\n')
        (inputs / 'normal_spots.txt').write_text('')
        (inputs / 'sample.txt').write_text(section + '\n')
        pd.DataFrame(selected).to_csv(inputs / 'gene_mapping.tsv', sep='\t', index=False)
        shutil.copyfile(ROOT / 'scripts/run_copykat_section.R', inputs / 'run.R')
        ck = deepcopy(ck_template)
        ck.update(section_id=section, observation=str(manifest), observation_sha256=sha256(manifest), shape=meta['prepared_shape'],
            output_selection=f'{section}_copykat_raw_results_gene_by_cell.txt; preserve final CNAmat and classification too',
            input_files={p.name: sha256(p) for p in sorted(inputs.iterdir())})
        write_json(run / 'protocol.json', ck)
        sections.append(dict(id=dataset, section_id=section, patient_id=patient, accession=gsm,
            manifest=str(manifest.relative_to(ROOT)), manifest_sha256=sha256(manifest), shape=meta['prepared_shape'],
            information_tier='rna_reference_free', copykat_run=str(run.relative_to(ROOT)), truth=str(tm.relative_to(ROOT))))
        print(json.dumps(preparation), flush=True)
        del source, reread, matrix, selected_counts, roundtrip
    write_json(truth_dir / 'catalog.json', dict(status='format_verified', scientific_status='provisional',
        patient_id=patient, cases=truth_cases, source_vcf_sha256=sha256(vcf), wgd_truth_available=False))
    write_json(catalog, dict(status='verified', patient_id=patient, independent_patients=1, sections=sections))
    write_json(run_root / 'preparation.json', dict(status='verified', sections=sections,
        inference_started=False, source_modified=False, preparer_sha256=sha256(Path(__file__))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--patient', required=True, choices=EXPECTED)
    parser.add_argument('--raw', type=Path, default=Path('/mnt/c/cSCC_five_patients_20261003'))
    parser.add_argument('--review-root', type=Path, default=ROOT.parent / 'server_migration_20261007')
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.patient, args.raw.resolve(), args.review_root.resolve(), args.run_root.resolve())
