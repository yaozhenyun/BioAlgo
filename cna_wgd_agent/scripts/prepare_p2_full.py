"""Prepare complete P2 ST inputs in the P6 contract and freeze official CopyKAT runs.

Preserves all source counts; selects source tissue spots and exact unambiguous
autosomal gene mappings. Never invents normal labels or feeds DNA to inference.
"""
import argparse
import csv
import gzip
import json
import shutil
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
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

RAW = Path('/mnt/c/cSCC_five_patients_20261003')
FACETS = Path('/mnt/d/cscc_facets_work/facets/P2/cval150_seed20261005')
IMAGE = 'sha256:0003b986883391da657fcfebc5f6163cf7261226b626f01c6cfc15125f60a85f'
# Verified GEO JPEGs are large whole-section images (rep1: 251,920,384 pixels).
# Header/structural verification only, no full raster allocation; retain a bound.
Image.MAX_IMAGE_PIXELS = 300_000_000


def select_symbols(symbols, totals, annotation):
    mapping = defaultdict(set)
    for row in csv.reader(annotation.open(), delimiter='\t'):
        chrom, start, end, symbol, ensembl = row[:5]
        mapping[symbol].add((ensembl, chrom, int(start)-1, int(end)))
    unique_ids = Counter(next(iter(mapping[s]))[0] for s in symbols if len(mapping[s]) == 1)
    records, chosen = [], []
    for i, symbol in enumerate(symbols):
        values = mapping[symbol]
        record = dict(source_index=i, source_symbol=symbol, symbol=symbol,
                      gene_id='', retained_tissue_counts=int(totals[i]))
        if not values:
            reason = 'unmapped_source_symbol'
        elif len(values) != 1:
            reason = 'ambiguous_source_symbol'
        else:
            ensembl, chrom, start, end = next(iter(values))
            record.update(gene_id=ensembl, chromosome=chrom, start=start, end=end)
            reason = ('duplicate_mapped_gene_id' if unique_ids[ensembl] > 1 else
                      'non_autosomal' if chrom not in {str(c) for c in range(1, 23)} else
                      'invalid_interval' if start < 0 or end <= start else
                      'unexpressed_in_selected_tissue' if totals[i] == 0 else 'retained')
        record['decision'] = reason
        records.append(record)
        if reason == 'retained':
            chosen.append(i)
    chosen.sort(key=lambda i: (int(records[i]['chromosome']), records[i]['start'],
                               records[i]['end'], records[i]['gene_id']))
    if not chosen:
        raise ValueError('No unambiguous expressed autosomal genes')
    return np.asarray(chosen, dtype=np.int64), records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    obs_root = ROOT/'data/st_cnabench/observations'
    panel_dir = obs_root/'P2'
    truth_dir = ROOT/'data/st_cnabench/truth/P2_facets'
    protocol_path = ROOT/'configs/real_benchmark_p2_three_sections.json'
    targets = [run_root, panel_dir, truth_dir, protocol_path] + [obs_root/f'P2_ST_rep{r}_full' for r in (1,2,3)]
    if any(p.exists() for p in targets):
        raise FileExistsError('Fresh P2 destinations required; never overwrite previous evidence')
    receipt_path = RAW/'spatial-acquisition.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8-sig'))
    complete = json.loads((RAW/'COMPLETE.json').read_text())
    assert complete['status'] == 'complete'
    annotation = ROOT/f'external/ST-CNABench-{BENCH_COMMIT}/refs/hg38_genome_info/hg38_genes_annot.txt'
    upstream = json.loads((ROOT/'data/st_cnabench/upstream.json').read_text())
    expected = next(x['sha256'] for x in upstream['files'] if x['path'] == 'refs/hg38_genome_info/hg38_genes_annot.txt')
    assert sha256(annotation) == expected
    source_lock = json.loads((ROOT/'external/copykat-source-lock.json').read_text())
    for name, digest in source_lock['files'].items():
        assert sha256(ROOT/'external/copykat'/name) == digest, name
    # Identity comes from the retained local pairing table and accession metadata.
    pairs = pd.read_csv(RAW/'patient_pairs.tsv', sep='\t').set_index('patient')
    assert pairs.loc['P2', 'tumor_run'] == 'SRR11870469'
    assert pairs.loc['P2', 'normal_run'] == 'SRR11870470'
    assert 'Result copy verified.' in (FACETS/'COMPLETED.txt').read_text()
    assert not (FACETS/'FAILED.txt').exists()
    source_vcf = FACETS/'P2_tumor_vs_P2_normal.vcf.gz'
    native_hashes = dict((line.split('  ', 1)[1], line.split('  ', 1)[0])
                         for line in (FACETS/'native-result-sha256.txt').read_text().splitlines())
    assert sha256(source_vcf) == native_hashes[source_vcf.name]
    with gzip.open(source_vcf, 'rb') as handle:
        vcf_bytes = handle.read()
    vcf_text = vcf_bytes.decode()
    assert '##reference=hg38\n' in vcf_text
    records = [line for line in vcf_text.splitlines() if line and not line.startswith('#')]
    assert len(records) == 258
    truth_dir.mkdir(parents=True)
    vcf = truth_dir/'P2_tumor_vs_P2_normal.vcf'
    vcf.write_bytes(vcf_bytes)
    shutil.copyfile(source_vcf, truth_dir/source_vcf.name)
    for name in ('segments.tsv', 'summary-header.txt', 'cnv_facets_ordered.provenance.json'):
        shutil.copyfile(FACETS/name, truth_dir/name)
    acquisition = dict(status='verified_local_copy', patient_id='P2',
        source_directory=str(FACETS), source_vcf=str(source_vcf),
        source_vcf_sha256=sha256(source_vcf), uncompressed_vcf_sha256=sha256(vcf),
        conversion='Lossless gzip decompression; no VCF header, allele or copy-state changes',
        pairing_table=str(RAW/'patient_pairs.tsv'), pairing_table_sha256=sha256(RAW/'patient_pairs.tsv'),
        tumor_run='SRR11870469', normal_run='SRR11870470',
        scientific_status='provisional_low_purity_not_accepted_ground_truth')
    write_json(truth_dir/'acquisition.json', acquisition)
    run_root.mkdir(parents=True)
    shutil.copyfile(Path(__file__), run_root/'prepare_p2_full.used.py')
    sections, truth_cases = [], []
    for rep in (1, 2, 3):
        section = f'P2_ST_rep{rep}'
        dataset = section+'_full'
        gsm = f'GSM{4284315+rep}'
        directory = RAW/'spatial_RNA/P2'/gsm
        items = [x for x in receipt if x['patient'] == 'P2' and x['geo'] == gsm]
        assert len(items) == 3
        files = {}
        for item in items:
            name = item['file'].replace('\\', '/').split('/')[-1]
            path = directory/name
            assert path.stat().st_size == item['bytes'] and sha256(path) == item['sha256'], name
            with gzip.open(path, 'rb') as stream:
                while stream.read(1024*1024):
                    pass
            files[name] = path
        matrix_path = directory/f'{gsm}_{section}_stdata.tsv.gz'
        positions_path = directory/f'{gsm}_spot_data-selection-{section}.tsv.gz'
        with gzip.open(matrix_path, 'rt') as stream:
            header = next(csv.reader(stream, delimiter='\t'))[1:]
        assert len(set(header)) == len(header), 'Duplicate raw gene symbols'
        frame = pd.read_csv(matrix_path, sep='\t', index_col=0)
        assert list(frame.columns) == header and frame.index.is_unique
        dense = frame.to_numpy()
        assert np.isfinite(dense).all() and (dense >= 0).all() and (dense == np.floor(dense)).all()
        matrix = sparse.csr_matrix(dense, dtype=np.int64)
        symbols = list(frame.columns)
        ids = np.asarray(frame.index.astype(str), dtype=str)
        del dense, frame
        positions = pd.read_csv(positions_path, sep='\t')
        for key in ('x', 'y'):
            assert (positions[key] == np.floor(positions[key])).all()
        positions['spot_id'] = positions.x.astype(int).astype(str) + 'x' + positions.y.astype(int).astype(str)
        assert positions.spot_id.is_unique
        missing_selected = sorted(set(positions.spot_id) - set(ids))
        # Observed source discrepancy: rep2 selection includes three absent rows.
        # Do not fabricate zero counts or treat coordinate presence as measurement.
        assert missing_selected == (['21x1', '23x1', '25x1'] if rep == 2 else []), missing_selected
        pos = positions.set_index('spot_id')
        selected_mask = np.isin(ids, pos.index)
        nonempty = np.asarray(matrix.sum(axis=1)).ravel() > 0
        rows = np.flatnonzero(selected_mask & nonempty)
        coords = pos.loc[ids[rows], ['pixel_x', 'pixel_y']].to_numpy(float)
        assert len(rows) > 0 and np.isfinite(coords).all()
        genes, decisions = select_symbols(symbols, np.asarray(matrix[rows].sum(axis=0)).ravel(), annotation)
        selected = [decisions[i] for i in genes]
        out = obs_root/dataset
        out.mkdir(parents=True)
        source = ad.AnnData(X=matrix, obs=pd.DataFrame(index=pd.Index(ids, name='spot_id')),
            var=pd.DataFrame({'symbol': symbols, 'gene_id': [r['gene_id'] for r in decisions]},
                             index=pd.Index([str(i) for i in range(len(symbols))], name='source_feature_index')))
        source.write_h5ad(out/'source_counts.h5ad', compression='gzip')
        np.savez_compressed(out/'axes.npz', source_row_indices=rows, source_gene_indices=genes,
            spot_ids=ids[rows], section_ids=np.full(len(rows), section),
            gene_ids=np.asarray([r['gene_id'] for r in selected]),
            chromosomes=np.asarray([r['chromosome'] for r in selected]),
            starts=np.asarray([r['start'] for r in selected], dtype=np.int64),
            ends=np.asarray([r['end'] for r in selected], dtype=np.int64),
            coordinates=coords, reference_mask=np.zeros(len(rows), dtype=bool))
        pd.DataFrame(decisions).to_csv(out/'gene_selection.tsv', sep='\t', index=False)
        pd.DataFrame({'source_row': np.arange(len(ids)), 'spot_id': ids,
                      'selected_in_source': selected_mask, 'nonempty': nonempty,
                      'retained': selected_mask & nonempty}).to_csv(out/'spot_selection.tsv', sep='\t', index=False)
        positions.to_csv(out/'source_spot_coordinates.tsv', sep='\t', index=False)
        positions.loc[positions.spot_id.isin(missing_selected)].to_csv(
            out/'selected_spots_without_counts.tsv', sep='\t', index=False)
        image_path = out/'tissue_image.jpg'
        with gzip.open(directory/f'{gsm}_{section}.jpg.gz', 'rb') as handle:
            image_path.write_bytes(handle.read())
        with Image.open(image_path) as image:
            image_size = list(image.size)
            image.verify()
        assert (coords >= 0).all() and (coords[:, 0] < image_size[0]).all() and (coords[:, 1] < image_size[1]).all()
        meta = dict(schema_version='1.0', id=dataset, dataset_id=dataset, origin='real', real_data=True,
            arrays_file='axes.npz', arrays_sha256=sha256(out/'axes.npz'),
            storage_format='h5ad_csr_view', counts_file='source_counts.h5ad',
            counts_sha256=sha256(out/'source_counts.h5ad'), count_mask_kind='all_assayed',
            genome_build='GRCh38', interval_convention='0-based-half-open',
            coordinate_units='source_full_resolution_image_pixel', counts_units='integer_gene_counts',
            morphology_kind='actual_he', image_path=str(image_path), information_tier='rna_reference_free',
            reference_provenance='No P2 external normal annotations acquired; all-false reference_mask means unknown, not all-tumor',
            source_count_shape=list(matrix.shape), prepared_shape=[len(rows), len(genes)],
            annotation_source=str(annotation), annotation_sha256=expected, annotation_commit=BENCH_COMMIT,
            source_files={name: dict(name=str(path), sha256=sha256(path)) for name, path in files.items()},
            selection='All nonempty source-selected tissue spots; exact unambiguous symbol-to-Ensembl autosomal expressed genes; no size cap',
            evaluation_eligibility='RNA inference ready; paired bulk FACETS is provisional and no tumor-region selection is frozen; formal DNA scoring not enabled',
            missing_resources=['External normal/tumor spot labels', 'Validated FACETS fit', 'Same-spot DNA'],
            limitations=['ST-array, not P6 Visium; same storage contract does not imply same platform or preprocessing.',
                'Historical symbols lacking exact unique matches are excluded without alias guessing.',
                'Pinned GRCh38 gene annotation release unspecified; no claim that source processing used identical annotation.',
                'Source pixel coordinates and JPEG preserved without a fabricated registration transform.',
                'Rep2 has three selected coordinate IDs absent from source counts; excluded explicitly, never zero-imputed.',
                'Three sections belong to one patient; section_id plus spot_id is required across sections.',
                'All-false reference mask is not a malignant-cell label.'])
        meta['source_files']['acquisition_receipt'] = dict(name=str(receipt_path), sha256=sha256(receipt_path))
        ObservationManifest.model_validate(meta)
        manifest = write_json(out/'manifest.json', meta)
        with ObservationReader(manifest) as reader:
            for start, stop, block in reader.blocks(128):
                assert (block != matrix[rows[start:stop]][:, genes]).nnz == 0
            assert not reader.axes['reference_mask'].any()
        # Verify every source count too, including excluded non-tissue rows/features.
        reread = ad.read_h5ad(out/'source_counts.h5ad')
        assert reread.shape == matrix.shape and (reread.X != matrix).nnz == 0
        verification = inspect_observations(manifest, out/'verification', block_rows=128)
        preparation = dict(status='verified', patient_id='P2', section_id=section, dataset_id=dataset,
            source_shape=list(matrix.shape), prepared_shape=meta['prepared_shape'],
            source_selected_spots=len(positions), selected_spots_without_counts=missing_selected,
            reference_spots=0, source_image_size=image_size,
            all_source_counts_roundtrip_exact=True, all_selected_counts_roundtrip_exact=True,
            gene_decisions=dict(Counter(r['decision'] for r in decisions)),
            selected_total_counts=verification['total_counts'], manifest_sha256=sha256(manifest),
            preparer_sha256=sha256(Path(__file__)))
        write_json(out/'preparation.json', preparation)
        truth = dict(kind='matched_bulk_dna', dataset_id=dataset, patient_id='P2', section_id=section,
            genome_build='GRCh38', interval_convention='1-based-inclusive', facets_vcf=vcf.name, sha256=sha256(vcf),
            pairing_source=f'Local WES patient_pairs.tsv P2 tumor SRR11870469 / normal SRR11870470; GEO {gsm} P2 section metadata',
            pairing_configuration_sha256=sha256(RAW/'patient_pairs.tsv'),
            source_acquisition=str(truth_dir/'acquisition.json'), source_acquisition_sha256=sha256(truth_dir/'acquisition.json'),
            observation_manifest_sha256=sha256(manifest), reference_scope='Provisional patient-level bulk WES FACETS; not spot, clone or WGD truth',
            missing_minor_copy_records=20, total_copy_records=258,
            scientific_status='provisional_low_purity_not_accepted_ground_truth',
            limitations=['Purity 0.2755; Low purity. Calls can be unreliable.',
                '123 of 258 segments have TCN_EM=0 and need fit review.',
                'Patient matched; exact spatial tissue correspondence and tumor aggregation region unverified.',
                'Genetic pairing and contamination not independently checked.',
                'Missing minor copy remains unknown; no independent spot/clone/WGD truth.'])
        tm = write_json(truth_dir/f'{dataset}.truth.json', truth)
        checked_facets_truth(tm, require_minor=False)  # Mechanical compatibility, not scientific acceptance.
        truth_cases.append(dict(dataset_id=dataset, truth=str(tm.relative_to(ROOT)), truth_sha256=sha256(tm)))
        section_run = run_root/f'rep{rep}'
        inputs = section_run/'input'
        inputs.mkdir(parents=True)
        selected_counts = matrix[rows][:, genes]
        io.mmwrite(inputs/'counts.mtx', selected_counts.T, field='integer')
        roundtrip = io.mmread(inputs/'counts.mtx', spmatrix=True).T.tocsr()
        assert roundtrip.shape == selected_counts.shape and (roundtrip != selected_counts).nnz == 0
        ids_selected = [r['gene_id'] for r in selected]
        (inputs/'genes.txt').write_text('\n'.join(ids_selected)+'\n')
        (inputs/'spots.txt').write_text('\n'.join(ids[rows])+'\n')
        (inputs/'normal_spots.txt').write_text('')
        (inputs/'sample.txt').write_text(section+'\n')
        pd.DataFrame(selected).to_csv(inputs/'gene_mapping.tsv', sep='\t', index=False)
        shutil.copyfile(ROOT/'scripts/run_copykat_section.R', inputs/'run.R')
        ck = dict(status='frozen_before_inference', method='CopyKAT-1-2-5', section_id=section,
            commit=source_lock['commit'], image=IMAGE, observation=str(manifest), observation_sha256=sha256(manifest),
            shape=meta['prepared_shape'], supplied_reference_spots=0, baseline='official automatic inference; norm.cell.names empty',
            parameters={'id.type':'E', 'ngene.chr':5, 'min.gene.per.cell':200, 'LOW.DR':0.05, 'UP.DR':0.1,
                'win.size':25, 'KS.cut':0.1, 'distance':'euclidean', 'genome':'hg20', 'n.cores':2, 'cell.line':'no',
                'plot.genes':'FALSE', 'output.seg':'FALSE', 'upstream_internal_seed':1234},
            output_selection=f'{section}_copykat_raw_results_gene_by_cell.txt; preserve final CNAmat and classification too',
            signal_units='CopyKAT_native_centered_log_Freeman_Tukey_not_log2_ratio_or_integer_CN',
            aggregation='Descriptive mean across all retained selected tissue spots; no tumor-only score',
            resources={'cpus':2, 'memory':'6g', 'memory_plus_swap':'8g', 'R_GC_MEM_GROW':'0', 'timeout_seconds':7200},
            differences_from_P6=['Different biological patient and ST platform', 'No external normal references; automatic baseline', 'Per-section input dimensions'],
            missing_policy='No imputation of filtered genes/spots; record actual retention even if below 50%',
            input_files={p.name:sha256(p) for p in sorted(inputs.iterdir())}, dna_given_to_inference=False, model_calls=0,
            formal_dna_scoring=False)
        write_json(section_run/'protocol.json', ck)
        sections.append(dict(id=dataset, section_id=section, patient_id='P2', accession=gsm,
            manifest=str(manifest.relative_to(ROOT)), manifest_sha256=sha256(manifest), shape=meta['prepared_shape'],
            information_tier='rna_reference_free', shared_wes_reference='P2_tumor_normal_WES',
            rep1_equivalent_cna_scoring_ready=False, copykat_run=str(section_run.relative_to(ROOT))))
        print(json.dumps(preparation), flush=True)
        del source, reread, matrix, selected_counts, roundtrip
    write_json(truth_dir/'catalog.json', dict(status='format_verified', scientific_status='provisional',
        patient_id='P2', cases=truth_cases, source_vcf_sha256=sha256(vcf), total_copy_records=258,
        missing_minor_copy_records=20, wgd_truth_available=False))
    # P6-compatible multi-section protocol, without silently turning provisional DNA into accepted truth.
    prototype = json.loads((ROOT/'configs/real_benchmark_p6_full_dna.json').read_text())
    protocol = {k: deepcopy(v) for k,v in prototype.items() if k != 'datasets'}
    protocol['scope'] = 'Three P2 ST sections, one patient, reference-free RNA execution; provisional patient FACETS linked separately; no formal DNA accuracy claims.'
    protocol['datasets'] = []
    for section in sections:
        entry = dict(id=section['id'], observation=section['manifest'], patient_id='P2', section_id=section['section_id'], evaluations=[])
        for task in prototype['required_tasks']:
            evaluation = {'task':task}
            if task not in ('clonal_evolution', 'cna_resolution', 'computational_efficiency'):
                evaluation.update(unavailable_kind='blocked', unavailable_reason='No accepted matched evidence for this task. P2 bulk FACETS remains provisional and no independent spot labels or frozen tumor-region aggregation are available.')
            entry['evaluations'].append(evaluation)
        protocol['datasets'].append(entry)
    write_json(protocol_path, protocol)
    panel_dir.mkdir(parents=True)
    write_json(panel_dir/'catalog.json', dict(status='verified', patient_id='P2', independent_patients=1,
        sections=sections, shared_wes=dict(id='P2_tumor_normal_WES', facets_vcf=str(vcf.relative_to(ROOT)),
            facets_vcf_sha256=sha256(vcf), scientific_status='provisional_low_purity', truth_catalog=str((truth_dir/'catalog.json').relative_to(ROOT))),
        protocol=str(protocol_path.relative_to(ROOT)), protocol_sha256=sha256(protocol_path)))
    write_json(run_root/'preparation.json', dict(status='verified', sections=sections,
        input_contract='P6-compatible h5ad_csr_view + axes + manifest; MatrixMarket to pinned official CopyKAT',
        inference_started=False, source_modified=False))
    print(json.dumps({'status':'prepared', 'run_root':str(run_root), 'sections':len(sections)}), flush=True)


if __name__ == '__main__':
    main()
