"""Prepare source-verified additional HRA000437 development regions.

Source files are immutable. Outputs are fresh, complete-count derivatives. DNA
is evaluator-only; no per-spot, clone, absolute-copy or WGD truth is invented.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import gzip
import json
import math
import os
import subprocess

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from .contracts import ObservationManifest
from .gsa_hcc_identity import _sources
from .observations import ObservationReader, inspect_observations, local_file
from .paths import resolve_artifact
from .spacna_hcc_observations import (GENCODE_SHA, GENCODE_URL, POSITION_COLUMNS,
    gene_annotation, select_genes)
from .spacna_hcc_truth import _argument, inspect_facets, read_vcf, vcf_header
from .util import read_json, sha256, write_json


SOURCE_ROOT = '/srv/input-provider/spatial_cnv/data/hcc/HCC-1'
MANIFEST_SHA = '0629b636665a506099c76daf11690532629be2a58968b76668ce99ac16916f8d'
PRODUCER_SHA = 'f9e7d327619445e2e89770667fbd713f523d7db69e36b8e06cb4118fd72fba03'
IDENTITY_KIND = 'zzh_hcc_expansion_v1'
# directory, historical integer SNP neighborhood, normal section (T only)
CASES = {
    'CHC-1L': ('result_chc_1l', 231, None),
    'CHC-1T': ('result_chc_1t', 231, 'CHC-1N'),
    'HCC-3L': ('result_3l', 172, None),
    'HCC-3T': ('result_3t', 172, 'HCC-3N'),
    'HCC-4L': ('result_4l', 172, None),
    'HCC-4T': ('result_4t', 172, 'HCC-4N'),
    'ICC-1L': ('result_icc_l', 163, None),
}
UNVERIFIED_SPATIAL = {'CHC-1L', 'ICC-1L'}


def _fresh(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path.resolve()


def _inside(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Artifact must remain under its authorized root')
    return path


def _bound(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256(path)}


def _check_bound(record, root=None):
    path = resolve_artifact(record['path']).resolve()
    if root is not None:
        _inside(path, root)
    if sha256(path) != record['sha256']:
        raise ValueError('Bound artifact bytes changed: ' + str(path))
    return path


def verified_sources(root, source, manifest, *, only=None):
    """Verify the exact reviewed acquisition allowlist, never a replacement list."""
    root = Path(root).resolve()
    source, manifest = _inside(source, root), _inside(manifest, root)
    if sha256(manifest) != MANIFEST_SHA:
        raise ValueError('Reviewed 84-file source manifest SHA differs')
    entries = json.loads(manifest.read_text(encoding='utf-8-sig'))
    if len(entries) != 84 or sum(row['size'] for row in entries) != 1336292692:
        raise ValueError('Unexpected source acquisition scope')
    files = {}
    for row in entries:
        name = row['relative_destination']
        path = _inside(source / name, source)
        if name in files or row['source_absolute_path'] != SOURCE_ROOT + '/' + name:
            raise ValueError('Duplicate source or source/destination mismatch')
        if path.is_symlink() or not path.is_file():
            raise ValueError('Acquired sources must be regular files')
        if only is None or name in only:
            if path.stat().st_size != row['size'] or sha256(path) != row['sha256']:
                raise ValueError('Acquired source hash/size mismatch: ' + name)
        files[name] = path
    if only is not None and not set(only) <= set(files):
        raise ValueError('Required source absent from reviewed manifest')
    return files


def _official_record(runs, samples, accession, name, modality, patient, individual):
    run = runs.get(accession, {})
    sample = samples.get(run.get('sampleAcc'), {})
    if (run.get('expTitle') != name + '_' + modality or run.get('runTitle') != name + '_' + modality
            or run.get('strategyName') != ('WES' if modality == 'WES' else 'OTHER')
            or run.get('studyId') != 662 or sample.get('studyId') != 662
            or sample.get('sampleName') != name or sample.get('name') != patient
            or sample.get('accession') != individual or run.get('biosampleAcc') != sample.get('biosampleAcc')):
        raise ValueError('Official donor/region/modality linkage mismatch')
    return {'run_accession': accession, 'sample_accession': run['sampleAcc'],
        'biosample_accession': sample['biosampleAcc'], 'sample_name': name,
        'individual_accession': individual, 'modality': modality,
        'sample_title': sample.get('sampleTitle'), 'sample_description': sample.get('sampleDesc')}


def official_case(root, dataset):
    if dataset not in CASES:
        raise ValueError('Unknown expanded HCC dataset')
    _, pairing, runs, samples, links, evidence = _sources(root)
    rows = [row for row in pairing['cases'] if row['dataset_id'] == dataset]
    if len(rows) != 1 or rows[0].get('status') != 'verified':
        raise ValueError('Unique verified official pairing required')
    case = rows[0]
    patient, individual = case['patient_id'], case['individual_accession']
    st_name = dataset.replace('CHC-', 'cHC-')
    st = [_official_record(runs, samples, case['st_run_accession'], st_name, 'ST', patient, individual)]
    if case['st_sample_accession'] != st[0]['sample_accession'] or st_name + '.tar.gz' not in links:
        raise ValueError('ST accession/download declaration mismatch')
    normal_section = CASES[dataset][2]
    if normal_section:
        normal_name = normal_section.replace('CHC-', 'cHC-')
        if case['rna_normal_dataset_id'] != normal_section or normal_name + '.tar.gz' not in links:
            raise ValueError('Same-patient RNA calibration source mismatch')
        normal_st = _official_record(runs, samples, case['rna_normal_run_accession'], normal_name, 'ST', patient, individual)
        if any('normal section' not in str(normal_st[key]).lower() for key in ('sample_title', 'sample_description')):
            raise ValueError('Official metadata must explicitly identify the N RNA normal section')
        st.append(normal_st)
    tumor = _official_record(runs, samples, case['wes_tumor_accession'], case['wes_tumor_sample_name'], 'WES', patient, individual)
    normal = _official_record(runs, samples, case['wes_normal_accession'], case['wes_normal_sample_name'], 'WES', patient, individual)
    if (tumor['sample_accession'] != case['wes_tumor_sample_accession']
            or normal['sample_accession'] != case['wes_normal_sample_accession']):
        raise ValueError('WES pairing differs from official records')
    return case, st, tumor, normal, evidence


def facets_plan(root, source, manifest, rscript, output):
    """Create a prospective plan; this function does not execute FACETS."""
    root = Path(root).resolve()
    files = verified_sources(root, source, manifest)
    producer = root / 'data/spacna_hcc/source/metadata/cnv_facets.R'
    if sha256(producer) != PRODUCER_SHA:
        raise ValueError('Original proven FACETS producer changed')
    rscript = _inside(rscript, root.parent)
    output = _inside(output, root)
    if output.exists():
        raise FileExistsError('FACETS reruns need a fresh output directory')
    jobs = []
    for dataset, (directory, nbhd, _) in CASES.items():
        case, _, _, _, _ = official_case(root, dataset)
        prefix = 'wes/result_hg19/' + directory + '/'
        pileup, historical = files[prefix + '.csv.gz'], files[prefix + '.vcf.gz']
        header = vcf_header(read_vcf(historical))
        normal_bam, tumor_bam = case['remote_wes_normal_bam'], case['remote_wes_tumor_bam']
        command = header.get('cnv_facets.RCommand', '')
        if (f'-n {normal_bam} ' not in command or f'-t {tumor_bam} ' not in command
                or '/vcf19/common_all_20180423_chr.vcf.gz' not in command
                or int(float(header.get('est_insert_size', 'nan'))) != nbhd):
            raise ValueError('Historical paired-source/SNP-neighborhood mismatch')
        argv = [str(rscript), str(producer), '--pileup', str(pileup), '--gbuild', 'hg19',
            '--nbhd-snp', str(nbhd), '--rnd-seed', normal_bam + ' ' + tumor_bam,
            '--depth', '25', '4000', '--cval', '25', '150', '--no-cov-plot', '--out', str(output / dataset)]
        jobs.append({'dataset_id': dataset, 'patient_id': case['patient_id'], 'argv': argv,
            'pileup': _bound(pileup), 'historical_vcf': _bound(historical),
            'producer': _bound(producer), 'normal_bam_seed_only': normal_bam,
            'tumor_bam_seed_only': tumor_bam, 'nbhd_snp': nbhd,
            'genome_build': 'GRCh37', 'scientific_status': 'not_executed'})
    return {'kind': 'zzh_hcc_correct_build_facets_plan_v1', 'source_manifest': _bound(manifest),
        'runtime_entrypoint': _bound(rscript),
        'source_root': str(Path(source).resolve()), 'output': str(output), 'genome_build': 'GRCh37',
        'jobs': jobs, 'source_mutation_allowed': False, 'bam_access_required': False}


def run_facets_plan(root, plan_path, *, timeout=1800):
    """Execute only an explicitly prepared plan in a fresh BioAlgo directory."""
    root = Path(root).resolve()
    plan = read_json(plan_path)
    if plan.get('kind') != 'zzh_hcc_correct_build_facets_plan_v1':
        raise ValueError('Expected explicit FACETS preparation plan')
    expected = facets_plan(root, plan['source_root'], _check_bound(plan['source_manifest'], root),
        plan['jobs'][0]['argv'][0], plan['output'])
    if plan != expected:
        raise ValueError('FACETS plan changed or is stale')
    output = _fresh(plan['output'])
    temporary = _fresh(output / 'tmp')
    env = {key: value for key, value in os.environ.items() if key not in {'LLM_API_KEY', 'OPENAI_API_KEY'}}
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        R_ENVIRON_USER='/dev/null', R_PROFILE_USER='/dev/null', TMPDIR=str(temporary))
    runs = []
    for job in plan['jobs']:
        dataset = job['dataset_id']
        started = datetime.now(timezone.utc).isoformat()
        log = output / (dataset + '.log')
        with log.open('w') as handle:
            try:
                result = subprocess.run(job['argv'], stdout=handle, stderr=subprocess.STDOUT, timeout=timeout, cwd=root, env=env)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
        vcf = output / (dataset + '.vcf.gz')
        run = {'dataset_id': dataset, 'argv': job['argv'], 'exit_code': code,
            'started_at': started, 'finished_at': datetime.now(timezone.utc).isoformat(),
            'pileup_sha256': job['pileup']['sha256'], 'producer_sha256': job['producer']['sha256'],
            'runtime_entrypoint': plan['runtime_entrypoint'],
            'log_sha256': sha256(log), 'vcf_sha256': sha256(vcf) if vcf.exists() else None}
        runs.append(run)
        write_json(output / (dataset + '.run.json'), run)
        receipt = {'status': 'completed' if len(runs) == len(CASES) and code == 0 else 'running' if code == 0 else 'failed',
            'genome_build': 'GRCh37', 'plan': _bound(plan_path), 'runs': runs}
        write_json(output / 'run.json', receipt)
        if code != 0:
            raise RuntimeError('FACETS did not complete: ' + dataset)
    return receipt


def export_normal_counts(root, source, manifest, rscript, output):
    root = Path(root).resolve()
    files = verified_sources(root, source, manifest)
    script = root / 'scripts/export_zzh_hcc_normal_counts.R'
    output = _fresh(_inside(output, root))
    rscript = _inside(rscript, root.parent)
    records = []
    for section in sorted({row[2] for row in CASES.values() if row[2]}):
        source_rds = files['spatial/' + section + '/seurat_object.rds']
        target = output / section
        command = [str(rscript), str(script), str(source_rds), str(target), str(root.parent)]
        env = {key: value for key, value in os.environ.items() if key not in {'LLM_API_KEY', 'OPENAI_API_KEY'}}
        env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', R_ENVIRON_USER='/dev/null', R_PROFILE_USER='/dev/null')
        completed = subprocess.run(command, text=True, capture_output=True, timeout=900, cwd=root, env=env)
        if completed.returncode:
            raise RuntimeError('Normal RNA counts export failed: ' + section + ': ' + completed.stderr[-2000:])
        summary = read_export_summary(target / 'export.tsv')
        if (summary.get('full_available_counts_exported') is not True or summary.get('normalized_data_used') is not False
                or summary.get('rows_subsampled') != 0 or summary.get('genes_subsampled') != 0
                or summary.get('count_axis_roundtrip_verified') is not True):
            raise ValueError('RDS export omitted counts or used normalized data')
        record = {'status': 'completed', 'section': section, 'source': _bound(source_rds),
            'source_manifest': _bound(manifest), 'producer': _bound(script), 'runtime_entrypoint': _bound(rscript), 'argv': command,
            'files': {path.name: sha256(path) for path in sorted(target.iterdir()) if path.is_file()},
            'exit_code': 0, 'summary': summary}
        write_json(target / 'receipt.json', record)
        records.append(record)
    return write_json(output / 'catalog.json', {'status': 'completed', 'sections': records})


def read_export_summary(path):
    with Path(path).open() as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    if not rows or any(set(row) != {'field', 'value'} for row in rows) or len({row['field'] for row in rows}) != len(rows):
        raise ValueError('Invalid normal counts export metadata')
    result = {row['field']: row['value'] for row in rows}
    for key in ('genes', 'spots', 'stored_nonzero', 'counts_total', 'rows_subsampled', 'genes_subsampled'):
        result[key] = int(result[key])
    for key in ('coordinates_exported', 'full_available_counts_exported', 'normalized_data_used', 'count_axis_roundtrip_verified'):
        if result[key] not in {'TRUE', 'FALSE'}:
            raise ValueError('Invalid export metadata boolean')
        result[key] = result[key] == 'TRUE'
    if (result.get('status') != 'exported' or result.get('assay') not in {'RNA', 'Spatial'}
            or result.get('count_slot') not in {result['assay'] + '@counts', result['assay'] + '@layers$counts'}):
        raise ValueError('Explicit raw RNA counts export required')
    return result


def _integer_matrix(path, genes, barcodes):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rb') as handle:
        raw = mmread(handle)
    if (not sparse.issparse(raw) or raw.shape != (len(genes), len(barcodes))
            or not np.isfinite(raw.data).all() or (raw.data < 0).any()
            or not np.equal(raw.data, np.floor(raw.data)).all() or (raw.data >= 2**63).any()):
        raise ValueError('Complete nonnegative integer feature-by-barcode counts required')
    if not genes or not barcodes or len(set(barcodes)) != len(barcodes):
        raise ValueError('Nonempty axes and unique barcodes required')
    counts = raw.astype(np.int64).T.tocsr()
    counts.sum_duplicates()
    if (counts.data < 0).any():
        raise ValueError('Integer count overflow during duplicate summation')
    counts.eliminate_zeros()
    counts.sort_indices()
    return counts


def normal_reference_provenance(index_path, tumor_rows, normal_ids, official_normal):
    """Retain all officially identified N rows, auditing incomplete old indices.

    The original index list is evidence of an earlier calibration selection,
    not the authoritative N count axis. The pinned GSA description explicitly
    supplies normal-section identity for the complete source RDS.
    """
    if (official_normal.get('modality') != 'ST'
            or not official_normal.get('sample_name', '').endswith('N')
            or any('normal section' not in str(official_normal.get(key)).lower()
                   for key in ('sample_title', 'sample_description'))):
        raise ValueError('Verified official normal-section metadata required for all-row calibration')
    values = np.loadtxt(index_path, dtype=np.float64, ndmin=1)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or not np.equal(values, np.floor(values)).all()
            or len(np.unique(values)) != len(values)
            or (values < tumor_rows).any() or (values >= tumor_rows + len(normal_ids)).any()):
        raise ValueError('Legacy normal indices must uniquely identify rows inside the matched N section')
    indices = values.astype(np.int64)
    expected = np.arange(tumor_rows, tumor_rows + len(normal_ids))
    missing = np.setdiff1d(expected, indices)
    return {'policy': 'all_rows_of_official_same_patient_normal_section',
        'official_normal_record': official_normal, 'legacy_index_source': _bound(index_path),
        'legacy_index_count': len(indices), 'complete_normal_count_rows': len(normal_ids),
        'legacy_indices_cover_all_normal_rows': np.array_equal(np.sort(indices), expected),
        'additional_normal_rows_preserved': len(missing),
        'additional_normal_source_indices': missing.tolist(),
        'additional_normal_barcodes': [normal_ids[i - tumor_rows] for i in missing],
        'source_annotation_rewritten': False, 'source_rows_subsampled': 0,
        'reference_scope': 'RNA calibration only; official section identity is not independent per-spot diploidy truth'}


def internal_reference_with_provenance(ids, annotation, normal_indices):
    """Use only concordant source RNA references, preserving every input row."""
    labels = pd.read_csv(annotation, sep='\t', header=None, names=['barcode', 'label'])
    if (labels.barcode.duplicated().any() or set(labels.barcode) != set(ids)
            or not set(labels.label) <= {'normal', 'unknown'}):
        raise ValueError('Exact unique source barcode calibration annotations required')
    annotated = labels.set_index('barcode').loc[ids].label.eq('normal').to_numpy()
    values = np.loadtxt(normal_indices, dtype=np.float64, ndmin=1)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or not np.equal(values, np.floor(values)).all() or len(np.unique(values)) != len(values)
            or (values < 0).any() or (values >= len(ids)).any()):
        raise ValueError('Unique integer source normal indices inside the complete barcode axis required')
    indexed = np.zeros(len(ids), bool)
    indexed[values.astype(np.int64)] = True
    reference = annotated & indexed
    if not reference.any() or reference.all():
        raise ValueError('Concordant RNA references and non-calibration rows are required')
    disagreements = [{'source_row': int(i), 'barcode': ids[i], 'annotation_normal': bool(annotated[i]),
        'legacy_normal_index': bool(indexed[i]), 'used_for_calibration': False}
        for i in np.flatnonzero(annotated != indexed)]
    return reference, {'policy': 'intersection_of_source_normal_annotation_and_original_normal_indices',
        'annotation_source': _bound(annotation), 'legacy_index_source': _bound(normal_indices),
        'complete_source_count_rows': len(ids), 'annotation_normal_rows': int(annotated.sum()),
        'legacy_normal_index_rows': int(indexed.sum()), 'concordant_reference_rows': int(reference.sum()),
        'annotation_index_disagreements': disagreements, 'source_annotation_rewritten': False,
        'source_rows_subsampled': 0,
        'reference_scope': 'Source-concordant RNA calibration only; neither reference nor other rows have independent per-spot tumor/diploidy truth'}


def _coordinates(path, ids):
    positions = pd.read_csv(path, header=None, names=POSITION_COLUMNS)
    if positions.barcode.duplicated().any() or set(ids) - set(positions.barcode):
        raise ValueError('Complete unique source coordinate join required')
    positions = positions.set_index('barcode').loc[ids]
    coords = positions[['pxl_col_in_fullres', 'pxl_row_in_fullres']].to_numpy(float)
    tissue = positions.in_tissue.to_numpy(float)
    if not np.isfinite(coords).all() or not np.isin(tissue, [0, 1]).all():
        raise ValueError('Invalid measured coordinates or tissue flags')
    return coords, tissue.astype(bool)


def read_tumor(files, section):
    prefix = 'spatial/' + section + '/'
    with gzip.open(files[prefix + 'filtered_feature_bc_matrix/features.tsv.gz'], 'rt') as handle:
        features = list(csv.reader(handle, delimiter='\t'))
    with gzip.open(files[prefix + 'filtered_feature_bc_matrix/barcodes.tsv.gz'], 'rt') as handle:
        ids = [line.strip() for line in handle]
    if any(len(row) != 3 for row in features) or len({row[0] for row in features}) != len(features):
        raise ValueError('Unique 10x feature identifiers required')
    counts = _integer_matrix(files[prefix + 'filtered_feature_bc_matrix/matrix.mtx.gz'], features, ids)
    if section in UNVERIFIED_SPATIAL:
        # Neutral placeholders are explicitly unavailable, never a measured map.
        # The supplemental executor must enforce the RNA-only spatial mask.
        coords, tissue, spatial_valid = np.zeros((len(ids), 2)), np.ones(len(ids), bool), False
    else:
        coords, tissue = _coordinates(files[prefix + 'spatial/tissue_positions_list.csv'], ids)
        spatial_valid = True
    return {'section': section, 'ids': ids, 'features': features, 'counts': counts,
        'coordinates': coords, 'spatial_valid': spatial_valid, 'keep': tissue & (np.asarray(counts.sum(axis=1)).ravel() > 0),
        'feature_mapping': []}


def map_normal_features(names, tumor_features):
    """Exact Ensembl ID or unique exact symbol; never fuzzy or positional joins."""
    by_id, by_symbol = defaultdict(list), defaultdict(list)
    for row in tumor_features:
        by_id[row[0]].append(row)
        by_symbol[row[1]].append(row)
    features, mappings, mapped_ids = [], [], set()
    for name in names:
        candidates = by_id.get(name) or by_symbol.get(name, [])
        if len(candidates) == 1:
            feature = candidates[0]
            if feature[0] in mapped_ids:
                raise ValueError('Multiple normal features map to one tumor Ensembl ID')
            mapped_ids.add(feature[0])
            reason = 'exact_ensembl_id' if name == feature[0] else 'unique_exact_symbol'
        else:
            feature = ['UNMAPPED_NORMAL:' + name, name, 'Gene Expression']
            reason = 'ambiguous_symbol' if candidates else 'unmapped_symbol'
        features.append(feature)
        mappings.append({'source_name': name, 'mapped_gene_id': feature[0], 'decision': reason})
    return features, mappings


def read_normal(root, files, manifest, exports, section, tumor_features):
    directory = Path(exports) / section
    receipt_path = directory / 'receipt.json'
    receipt = read_json(receipt_path)
    source = files['spatial/' + section + '/seurat_object.rds']
    if (receipt.get('status') != 'completed' or receipt.get('section') != section or receipt.get('exit_code') != 0
            or receipt.get('source') != _bound(source) or receipt.get('source_manifest') != _bound(manifest)
            or receipt.get('producer') != _bound(Path(root) / 'scripts/export_zzh_hcc_normal_counts.R')):
        raise ValueError('Normal RDS export provenance mismatch')
    for name, digest in receipt['files'].items():
        if sha256(_inside(directory / name, directory)) != digest:
            raise ValueError('Exported normal counts artifact changed')
    required = {'counts.mtx', 'features.txt', 'barcodes.txt', 'export.tsv'}
    if not required <= set(receipt['files']):
        raise ValueError('Complete normal count export files must be bound')
    names = (directory / 'features.txt').read_text().splitlines()
    ids = (directory / 'barcodes.txt').read_text().splitlines()
    features, mapping = map_normal_features(names, tumor_features)
    counts = _integer_matrix(directory / 'counts.mtx', names, ids)
    summary = receipt['summary']
    if (summary['genes'] != len(names) or summary['spots'] != len(ids)
            or int(summary['counts_total']) != int(counts.sum())
            or not summary['full_available_counts_exported'] or summary['normalized_data_used']
            or summary.get('count_axis_roundtrip_verified') is not True
            or summary != read_export_summary(directory / 'export.tsv')):
        raise ValueError('Normal export count axes/totals differ from source summary')
    pos = 'spatial/' + section + '/spatial/tissue_positions_list.csv'
    if pos in files:
        coords, tissue = _coordinates(files[pos], ids)
        spatial_valid = True
    elif (directory / 'coordinates.tsv').exists():
        positions = pd.read_csv(directory / 'coordinates.tsv', sep='\t')
        if positions.barcode.duplicated().any() or list(positions.barcode) != ids:
            raise ValueError('RDS measured coordinate rows differ from counts')
        coords = positions[['x', 'y']].to_numpy(float)
        if not np.isfinite(coords).all():
            raise ValueError('Nonfinite source RDS coordinates')
        tissue, spatial_valid = np.ones(len(ids), bool), True
    else:
        coords, tissue, spatial_valid = np.zeros((len(ids), 2)), np.ones(len(ids), bool), False
    return {'section': section, 'ids': ids, 'features': features, 'counts': counts,
        'coordinates': coords, 'spatial_valid': spatial_valid, 'keep': tissue & (np.asarray(counts.sum(axis=1)).ravel() > 0),
        'feature_mapping': mapping, 'export_receipt': receipt_path}


def join_count_axes(pieces):
    """Preserve all available source counts on an explicit feature union."""
    features, index = [], {}
    for piece in pieces:
        for row in piece['features']:
            if row[0] in index:
                if features[index[row[0]]] != row:
                    raise ValueError('Conflicting source feature definitions')
            else:
                index[row[0]] = len(features)
                features.append(row)
    matrices = []
    for piece in pieces:
        columns = np.asarray([index[row[0]] for row in piece['features']])
        matrix = piece['counts'].tocoo()
        aligned = sparse.csr_matrix((matrix.data, (matrix.row, columns[matrix.col])),
            shape=(len(piece['ids']), len(features)), dtype=np.int64)
        if int(aligned.sum()) != int(piece['counts'].sum()):
            raise ValueError('Count union changed source total')
        matrices.append(aligned)
    return sparse.vstack(matrices, format='csr'), features


def prepare_observations(root, source, manifest, exports, output):
    import anndata as ad
    from PIL import Image
    root, source, manifest, exports = map(lambda p: Path(p).resolve(), (root, source, manifest, exports))
    files = verified_sources(root, source, manifest)
    output = _fresh(_inside(output, root))
    gtf = root / 'data/spacna_hcc/references/gencode.v19.annotation.gtf.gz'
    if sha256(gtf) != GENCODE_SHA:
        raise ValueError('Pinned GENCODE v19 GRCh37 annotation required')
    annotation = gene_annotation(gtf)
    catalog = []
    for dataset, (_, _, normal_section) in CASES.items():
        case, official_st, _, _, _ = official_case(root, dataset)
        tumor = read_tumor(files, dataset)
        pieces = [tumor]
        nt = len(tumor['ids'])
        normal_provenance = None
        if normal_section:
            normal = read_normal(root, files, manifest, exports, normal_section, tumor['features'])
            pieces.append(normal)
            normal_provenance = normal_reference_provenance(files['spatial/' + dataset + '/normal.csv'],
                nt, normal['ids'], official_st[1])
            reference = np.r_[np.zeros(nt, bool), np.ones(len(normal['ids']), bool)]
        else:
            reference, normal_provenance = internal_reference_with_provenance(tumor['ids'], files['spatial/' + dataset + '/annotation.txt'],
                files['spatial/' + dataset + '/normal.csv'])
        counts, features = join_count_axes(pieces)
        ids = [(piece['section'] + ':' + barcode if len(pieces) > 1 else barcode)
               for piece in pieces for barcode in piece['ids']]
        sections = np.asarray([piece['section'] for piece in pieces for _ in piece['ids']])
        retained = np.concatenate([piece['keep'] for piece in pieces])
        coordinates = np.concatenate([piece['coordinates'] for piece in pieces])
        spatial_valid = np.concatenate([np.full(len(piece['ids']), piece['spatial_valid'], bool) for piece in pieces])
        rows = np.flatnonzero(retained)
        genes, gene_records = select_genes(features, np.asarray(counts[rows].sum(axis=0)).ravel(), annotation)
        # A missing RDS feature is not evidence of a measured zero. Keep the
        # complete raw union, but calibration uses only explicit common axes.
        common = set.intersection(*(set(row[0] for row in piece['features']) for piece in pieces))
        for index in genes:
            if features[index][0] not in common:
                gene_records[index]['decision'] = 'not_in_every_source_feature_axis'
        genes = np.asarray([index for index in genes if features[index][0] in common], dtype=np.int64)
        if not len(genes) or not reference[rows].any() or not (~reference[rows]).any():
            raise ValueError('Complete common feature domain needs reference and evaluation rows')
        destination = _fresh(output / dataset)
        ad.AnnData(X=counts, obs=pd.DataFrame(index=pd.Index(ids, name='barcode')),
            var=pd.DataFrame({'gene_id': [r[0] for r in features], 'symbol': [r[1] for r in features]},
                index=pd.Index([str(i) for i in range(len(features))], name='source_feature_index'))).write_h5ad(
                    destination / 'source_counts.h5ad', compression='gzip')
        selected = [gene_records[i] for i in genes]
        np.savez_compressed(destination / 'axes.npz', source_row_indices=rows, source_gene_indices=genes,
            spot_ids=np.asarray(ids)[rows], section_ids=sections[rows], reference_mask=reference[rows],
            coordinates=coordinates[rows], spatial_valid_mask=spatial_valid[rows],
            gene_ids=np.asarray([r['gene_id'] for r in selected]), chromosomes=np.asarray([r['chromosome'] for r in selected]),
            starts=np.asarray([r['start'] for r in selected], np.int64), ends=np.asarray([r['end'] for r in selected], np.int64))
        pd.DataFrame(gene_records).to_csv(destination / 'gene_selection.tsv', sep='\t', index=False)
        pd.DataFrame({'source_row': np.arange(len(ids)), 'spot_id': ids, 'section_id': sections,
            'retained': retained, 'rna_calibration_reference': reference, 'spatial_coordinates_verified': spatial_valid}).to_csv(
                destination / 'spot_selection.tsv', sep='\t', index=False)
        for piece in pieces:
            if piece['feature_mapping']:
                pd.DataFrame(piece['feature_mapping']).to_csv(destination / (piece['section'] + '-feature-mapping.tsv'), sep='\t', index=False)
        source_names = [name for name in files if any(name.startswith('spatial/' + piece['section'] + '/') for piece in pieces)]
        source_files = {name: {'name': str(files[name]), 'sha256': sha256(files[name])} for name in source_names}
        source_files.update(source_manifest={'name': str(manifest), 'sha256': MANIFEST_SHA},
                            gene_annotation={'name': str(gtf), 'sha256': GENCODE_SHA})
        if normal_provenance is not None:
            normal_policy_path = write_json(destination / 'normal_reference_provenance.json', normal_provenance)
            source_files['normal_reference_provenance'] = {'name': str(normal_policy_path), 'sha256': sha256(normal_policy_path)}
        for piece in pieces:
            if piece.get('export_receipt'):
                export_receipt = piece['export_receipt']
                source_files[piece['section'] + '_export_receipt'] = {'name': str(export_receipt), 'sha256': sha256(export_receipt)}
                for name, digest in read_json(export_receipt)['files'].items():
                    source_files[piece['section'] + '_export_' + name] = {'name': str(export_receipt.parent / name), 'sha256': digest}
        all_coords = bool(spatial_valid[rows].all())
        actual_he = len(pieces) == 1 and all_coords
        meta = {'schema_version': '1.0', 'id': dataset, 'dataset_id': dataset, 'origin': 'real', 'real_data': True,
            'arrays_file': 'axes.npz', 'arrays_sha256': sha256(destination / 'axes.npz'),
            'storage_format': 'h5ad_csr_view', 'counts_file': 'source_counts.h5ad',
            'counts_sha256': sha256(destination / 'source_counts.h5ad'), 'count_mask_kind': 'all_assayed',
            'genome_build': 'GRCh37', 'interval_convention': '0-based-half-open', 'counts_units': 'integer_gene_counts',
            'coordinate_units': 'section_local_full_resolution_image_pixel' if all_coords else 'mixed_or_unavailable_see_spatial_valid_mask',
            'morphology_kind': 'actual_he' if actual_he else 'absent', 'information_tier': 'rna_supplied_reference',
            'reference_provenance': ('Only concordant source RNA normal annotations and normal.csv indices calibrate; all source disagreements are recorded and every eligible row retained'
                if not normal_section else 'All available same-patient ' + normal_section + ' raw transcript counts; GSA explicitly identifies the normal section; legacy normal.csv coverage differences are recorded'),
            'source_count_shape': list(counts.shape), 'prepared_shape': [len(rows), len(genes)],
            'annotation_source': GENCODE_URL, 'annotation_sha256': GENCODE_SHA, 'source_files': source_files,
            'relative_signal_units': 'log2_relative_expression',
            'selection': 'All nonempty source rows with verified in-tissue flags where available; all uniquely mapped expressed autosomal genes explicitly present in every contributing count feature axis; no size cap',
            'source_quality_policy': 'verified_section_local_coordinates' if all_coords else 'rna_only_spatial_unverified',
            'evaluation_eligibility': 'Development-only same-patient same-region matched adjacent bulk RNA/DNA total-copy concordance',
            'missing_resources': [] if all_coords else ['Verified spatial coordinates for every input row'],
            'limitations': ['All sections from the same donor share the development partition; N rows only calibrate expression.',
                'The complete available source count union is preserved; absent RDS features are excluded explicitly from the common assayed domain, never imputed as measured zeros.',
                'Normal references are RNA-derived, not independent per-spot tumor labels.',
                'Source annotation/index disagreements remain uncertain RNA calibration; non-calibration rows are not independently verified tumor cells.',
                'Spatial methods must never connect different section_ids or rows with false spatial_valid_mask.',
                'Unverified coordinates are explicit neutral placeholders; original suspect image/coordinate files remain host-side provenance.',
                'Adjacent bulk WES provides no per-spot DNA, clone, absolute-copy or historical WGD truth.']}
        if actual_he:
            image = files['spatial/' + dataset + '/spatial/tissue_hires_image.png']
            scale = float(read_json(files['spatial/' + dataset + '/spatial/scalefactors_json.json'])['tissue_hires_scalef'])
            with Image.open(image) as im:
                width, height = im.size
            pixels = coordinates[rows] * scale
            if not math.isfinite(scale) or scale <= 0 or (pixels < 0).any() or (pixels[:, 0] >= width).any() or (pixels[:, 1] >= height).any():
                raise ValueError('H&E scale/coordinate binding lies outside source image')
            meta.update(image_path=str(image), image_sha256=sha256(image), coordinate_to_hires_scale=scale)
        ObservationManifest.model_validate(meta)
        observation = write_json(destination / 'manifest.json', meta)
        with ObservationReader(observation) as reader:
            for start, stop, block in reader.blocks(128):
                if (block != counts[rows[start:stop]][:, genes]).nnz:
                    raise ValueError('Full prepared counts differ from acquired source union')
        check = inspect_observations(observation, destination / 'verification', block_rows=128)
        preparation = {'status': 'verified', 'dataset_id': dataset, 'patient_id': case['patient_id'],
            'section_id': dataset, 'source_root': str(source), 'source_manifest': _bound(manifest),
            'source_sections': [piece['section'] for piece in pieces], 'shape': meta['prepared_shape'],
            'dense_entries': len(rows) * len(genes), 'source_count_shape': list(counts.shape),
            'source_count_total': int(counts.sum()), 'normal_reference_provenance': normal_provenance,
            'reference_rows': int(reference[rows].sum()), 'scored_rows': int((~reference[rows]).sum()),
            'counts_total': check['total_counts'], 'complete_available_source_counts_preserved': True,
            'size_subsampling': False, 'count_axis_roundtrip_verified': True,
            'gene_decisions': dict(Counter(row['decision'] for row in gene_records)),
            'spatial_coordinates_verified_rows': int(spatial_valid[rows].sum()),
            'observation_manifest_sha256': sha256(observation)}
        write_json(destination / 'preparation.json', preparation)
        catalog.append({**preparation, 'observation': str(observation)})
    result = {'status': 'verified', 'datasets': catalog, 'independent_patients': 4,
        'scored_sections': 7, 'partition': 'development', 'genome_build': 'GRCh37'}
    write_json(output / 'catalog.json', result)
    return result


def verified_facets_execution(root, source, manifest, reruns, dataset):
    root, source, manifest, reruns = map(lambda p: Path(p).resolve(), (root, source, manifest, reruns))
    directory, nbhd, _ = CASES[dataset]
    prefix = 'wes/result_hg19/' + directory + '/'
    files = verified_sources(root, source, manifest, only={prefix + '.csv.gz', prefix + '.vcf.gz'})
    case, _, _, _, _ = official_case(root, dataset)
    historical = files[prefix + '.vcf.gz']
    old = vcf_header(read_vcf(historical))
    receipt_path = _inside(reruns / 'run.json', root)
    receipt = read_json(receipt_path)
    if receipt.get('status') != 'completed' or receipt.get('genome_build') != 'GRCh37':
        raise ValueError('Completed explicit GRCh37 FACETS execution required')
    matches = [item for item in receipt['runs'] if item.get('dataset_id') == dataset]
    if len(matches) != 1:
        raise ValueError('Unique dated per-case execution receipt required')
    run = matches[0]
    producer = root / 'data/spacna_hcc/source/metadata/cnv_facets.R'
    paths = {'pileup': files[prefix + '.csv.gz'], 'vcf': reruns / (dataset + '.vcf.gz'),
        'log': reruns / (dataset + '.log'), 'producer': producer}
    if run.get('exit_code') != 0 or not run.get('started_at') or not run.get('finished_at'):
        raise ValueError('FACETS did not successfully execute')
    for key, path in paths.items():
        if sha256(path) != run.get(key + '_sha256'):
            raise ValueError('FACETS computation input/output hash mismatch: ' + key)
    if sha256(producer) != PRODUCER_SHA:
        raise ValueError('FACETS producer differs from proven source')
    normal, tumor = case['remote_wes_normal_bam'], case['remote_wes_tumor_bam']
    argv = run['argv']
    if (_argument(argv, '--gbuild') != 'hg19' or _argument(argv, '--nbhd-snp') != str(nbhd)
            or _argument(argv, '--rnd-seed') != normal + ' ' + tumor
            or _argument(argv, '--depth', 2) != ['25', '4000'] or _argument(argv, '--cval', 2) != ['25', '150']
            or Path(_argument(argv, '--pileup')).resolve() != paths['pileup']
            or Path(_argument(argv, '--out')).resolve() != reruns / dataset
            or '--unmatched' in argv or '-u' in argv or '--no-cov-plot' not in argv):
        raise ValueError('FACETS rerun parameters differ from reviewed same-patient model')
    runtime = _inside(argv[0], root.parent)
    if run.get('runtime_entrypoint') != _bound(runtime):
        raise ValueError('FACETS runtime entrypoint hash differs from recorded execution')
    if Path(argv[1]).resolve() != producer:
        raise ValueError('Execution used another FACETS producer')
    command = old.get('cnv_facets.RCommand', '')
    if (f'-n {normal} ' not in command or f'-t {tumor} ' not in command
            or '/vcf19/common_all_20180423_chr.vcf.gz' not in command
            or int(float(old.get('est_insert_size', 'nan'))) != nbhd):
        raise ValueError('Historical source pairing/neighborhood changed')
    log = paths['log'].read_text()
    if any(token not in log for token in ('Preprocessing sample', 'Processing sample', 'Fitting model', 'Writing output', 'R version')):
        raise ValueError('Execution log lacks actual completed FACETS fitting')
    text = read_vcf(paths['vcf'])
    new = vcf_header(text)
    if new.get('reference') != 'hg19' or '--gbuild hg19' not in new.get('cnv_facets.RCommand', ''):
        raise ValueError('New VCF does not record explicit correct-build computation')
    from .benchmark_grch37 import chromosome_info
    info, build_provenance = chromosome_info(root)
    qc, segments = inspect_facets(text, {key: row['len'] for key, row in info.items()})
    qc['warnings'] = [message.replace('HCC-1L and HCC-1T', dataset + ' and other same-patient sections') for message in qc['warnings']]
    execution = {'files': {key: _bound(path) for key, path in paths.items()}, 'receipt': _bound(receipt_path),
        'historical_vcf': _bound(historical), 'argv': argv, 'started_at': run['started_at'],
        'finished_at': run['finished_at'], 'exit_code': 0, 'nbhd_snp': nbhd,
        'runtime_entrypoint': _bound(runtime),
        'random_seed': sum(map(ord, normal + ' ' + tumor)), 'normal_bam_seed_only': normal,
        'tumor_bam_seed_only': tumor, 'new_command': new['cnv_facets.RCommand']}
    return text, qc, segments, execution, build_provenance


def prepare_truth(root, source, manifest, reruns, observations, output):
    root, observations = Path(root).resolve(), Path(observations).resolve()
    output = _fresh(_inside(output, root))
    cases = []
    for dataset in CASES:
        case, _, _, _, _ = official_case(root, dataset)
        text, qc, segments, execution, build_provenance = verified_facets_execution(root, source, manifest, reruns, dataset)
        observation = observations / dataset / 'manifest.json'
        om = read_json(observation)
        if om.get('dataset_id') != dataset or om.get('genome_build') != 'GRCh37' or not om.get('real_data'):
            raise ValueError('Prepared observation identity or genome build differs')
        vcf = output / (dataset + '.facets.hg19.vcf')
        vcf.write_text(text)
        qc_path = write_json(output / (dataset + '.qc.json'), {**qc, 'segments': segments})
        truth = {'kind': 'matched_bulk_dna', 'dataset_id': dataset, 'section_id': dataset,
            'patient_id': case['patient_id'], 'genome_build': 'GRCh37', 'interval_convention': '1-based-inclusive',
            'facets_vcf': vcf.name, 'sha256': sha256(vcf), 'pairing_source': case['source_url'],
            'pairing': case, 'source_root': str(Path(source).resolve()), 'source_manifest': _bound(manifest),
            'execution': execution, 'observation_manifest': str(observation),
            'observation_manifest_sha256': sha256(observation), 'reference_provenance': build_provenance,
            'qc_file': qc_path.name, 'qc_sha256': sha256(qc_path), 'qc_status': qc['status'],
            'reference_scope': 'Same-patient same-region adjacent bulk WES total-copy model estimates',
            'primary_scoring_chromosomes': [str(c) for c in range(1, 23)], 'per_spot_truth_available': False,
            'clone_truth_available': False, 'wgd_truth_available': False, 'limitations': qc['warnings']}
        truth_path = write_json(output / (dataset + '.truth.json'), truth)
        from .real_benchmark import checked_facets_truth
        checked_facets_truth(truth_path, require_minor=False, supported_builds=('GRCh37',))
        cases.append({'dataset_id': dataset, 'patient_id': case['patient_id'], 'truth': str(truth_path),
            'truth_sha256': sha256(truth_path), 'qc_status': qc['status']})
    result = {'status': 'verified', 'cases': cases, 'independent_patients': 4,
        'scored_sections': 7, 'genome_build': 'GRCh37', 'wgd_truth_available': False}
    write_json(output / 'catalog.json', result)
    return result


def verify_complete_source_derivation(root, files, manifest, observation, official_st):
    """Recompute all count/row/gene joins before identity admission, blockwise."""
    observation = Path(observation)
    obs = read_json(observation)
    dataset, normal_section = obs['dataset_id'], CASES[obs['dataset_id']][2]
    tumor = read_tumor(files, dataset)
    pieces, normal_provenance = [tumor], None
    if normal_section:
        export_receipt = obs['source_files'][normal_section + '_export_receipt']['name']
        exports = _inside(resolve_artifact(export_receipt), root).parent.parent
        normal = read_normal(root, files, manifest, exports, normal_section, tumor['features'])
        pieces.append(normal)
        normal_provenance = normal_reference_provenance(files['spatial/' + dataset + '/normal.csv'],
            len(tumor['ids']), normal['ids'], official_st[1])
        reference = np.r_[np.zeros(len(tumor['ids']), bool), np.ones(len(normal['ids']), bool)]
    else:
        reference, normal_provenance = internal_reference_with_provenance(tumor['ids'], files['spatial/' + dataset + '/annotation.txt'],
            files['spatial/' + dataset + '/normal.csv'])
    counts, features = join_count_axes(pieces)
    rows = np.flatnonzero(np.concatenate([piece['keep'] for piece in pieces]))
    annotation = gene_annotation(Path(root) / 'data/spacna_hcc/references/gencode.v19.annotation.gtf.gz')
    genes, records = select_genes(features, np.asarray(counts[rows].sum(axis=0)).ravel(), annotation)
    common = set.intersection(*(set(row[0] for row in piece['features']) for piece in pieces))
    genes = np.asarray([index for index in genes if features[index][0] in common], dtype=np.int64)
    ids = np.asarray([(piece['section'] + ':' + barcode if len(pieces) > 1 else barcode)
                     for piece in pieces for barcode in piece['ids']])
    sections = np.asarray([piece['section'] for piece in pieces for _ in piece['ids']])
    coordinates = np.concatenate([piece['coordinates'] for piece in pieces])
    spatial_valid = np.concatenate([np.full(len(piece['ids']), piece['spatial_valid'], bool) for piece in pieces])
    expected = {'spot_ids': ids[rows], 'section_ids': sections[rows], 'reference_mask': reference[rows],
        'coordinates': coordinates[rows], 'spatial_valid_mask': spatial_valid[rows],
        'gene_ids': np.asarray([records[i]['gene_id'] for i in genes]),
        'chromosomes': np.asarray([records[i]['chromosome'] for i in genes]),
        'starts': np.asarray([records[i]['start'] for i in genes]), 'ends': np.asarray([records[i]['end'] for i in genes])}
    normal_policy = obs['source_files'].get('normal_reference_provenance')
    recorded_policy = (read_json(_inside(resolve_artifact(normal_policy['name']), observation.parent))
                       if normal_policy else None)
    if recorded_policy != normal_provenance:
        raise ValueError('Normal reference policy differs from official source and original index coverage')
    with ObservationReader(observation) as reader:
        if (reader.h5 is None or tuple(reader.x.attrs['shape']) != counts.shape
                or not np.array_equal(reader.rows, rows) or not np.array_equal(reader.cols, genes)
                or any(not np.array_equal(reader.axes.get(key), value) for key, value in expected.items())):
            raise ValueError('Prepared axes do not preserve the complete eligible source rows and genes')
        # Also check source rows/genes outside the candidate view: all available
        # counts must survive in the archival H5AD, including excluded features.
        for start in range(0, counts.shape[0], 128):
            stop = min(start + 128, counts.shape[0])
            lo, hi = int(reader.ptr[start]), int(reader.ptr[stop])
            block = sparse.csr_matrix((reader.x['data'][lo:hi], reader.x['indices'][lo:hi],
                reader.ptr[start:stop + 1] - lo), shape=(stop - start, counts.shape[1]))
            if (block != counts[start:stop]).nnz:
                raise ValueError('Archived full counts differ from the immutable source union')
    return {'source_count_shape': list(counts.shape), 'source_count_total': int(counts.sum()),
        'shape': [len(rows), len(genes)], 'dense_entries': len(rows) * len(genes),
        'reference_rows': int(reference[rows].sum()), 'scored_rows': int((~reference[rows]).sum()),
        'normal_reference_provenance': normal_provenance}


def derive_expansion_identity(root, observation, truth_manifest):
    """Re-derive donor/region and all transitive source/computation bindings."""
    root = Path(root).resolve()
    observation, truth_manifest = _inside(observation, root), _inside(truth_manifest, root)
    obs = read_json(observation)
    dataset = obs.get('dataset_id')
    if dataset not in CASES or obs.get('id') != dataset or obs.get('genome_build') != 'GRCh37' or obs.get('real_data') is not True:
        raise ValueError('Supported real GRCh37 expansion observation required')
    case, st, tumor, normal, evidence = official_case(root, dataset)
    preparation_path = observation.parent / 'preparation.json'
    preparation = read_json(preparation_path)
    manifest = _check_bound(preparation['source_manifest'], root)
    source = _inside(preparation['source_root'], root)
    sections = [dataset] + ([CASES[dataset][2]] if CASES[dataset][2] else [])
    source_files = obs.get('source_files', {})
    raw_names = {name for name in source_files if name.startswith('spatial/')}
    files = verified_sources(root, source, manifest, only=raw_names)
    expected_raw = {name for name in files if any(name.startswith('spatial/' + section + '/') for section in sections)}
    if raw_names != expected_raw or source_files.get('source_manifest') != {'name': str(manifest), 'sha256': MANIFEST_SHA}:
        raise ValueError('Observation does not bind every retained section source')
    if (preparation.get('status') != 'verified' or preparation.get('source_sections') != sections
            or preparation.get('observation_manifest_sha256') != sha256(observation)
            or preparation.get('size_subsampling') is not False or preparation.get('count_axis_roundtrip_verified') is not True
            or preparation.get('complete_available_source_counts_preserved') is not True):
        raise ValueError('Complete source-derived preparation receipt required')
    expected_gtf = root / 'data/spacna_hcc/references/gencode.v19.annotation.gtf.gz'
    if source_files.get('gene_annotation') != {'name': str(expected_gtf), 'sha256': GENCODE_SHA}:
        raise ValueError('Observation annotation is not pinned native GRCh37')
    for name, item in source_files.items():
        path = _inside(resolve_artifact(item['name'], base=observation.parent), root)
        if sha256(path) != item['sha256'] or (name in raw_names and path != files[name]):
            raise ValueError('Observation source bytes or acquisition identity changed: ' + name)
        evidence[str(path)] = item['sha256']
        if name.endswith('_export_receipt'):
            exported = read_json(path)
            _check_bound(exported['source'], root)
            if exported['producer'] != _bound(root / 'scripts/export_zzh_hcc_normal_counts.R'):
                raise ValueError('Normal RDS extraction producer changed')
            evidence[exported['producer']['path']] = exported['producer']['sha256']
            runtime = _check_bound(exported['runtime_entrypoint'], root.parent)
            evidence[str(runtime)] = exported['runtime_entrypoint']['sha256']
            if (exported['status'] != 'completed' or exported['exit_code'] != 0
                    or exported['source_manifest'] != _bound(manifest)
                    or exported['summary']['full_available_counts_exported'] is not True
                    or exported['summary']['normalized_data_used'] is not False
                    or exported['summary'].get('count_axis_roundtrip_verified') is not True):
                raise ValueError('Normal calibration RDS provenance is incomplete')
            for filename, digest in exported['files'].items():
                child = _inside(path.parent / filename, path.parent)
                if sha256(child) != digest:
                    raise ValueError('Normal RDS derived data changed')
                evidence[str(child)] = digest
    full_derivation = verify_complete_source_derivation(root, files, manifest, observation, st)
    if any(preparation.get(key) != value for key, value in full_derivation.items()):
        raise ValueError('Preparation receipt differs from complete source count and axis derivation')
    with ObservationReader(observation) as reader:
        axis = reader.axes
        if set(axis['section_ids'].astype(str)) != set(sections):
            raise ValueError('Prepared section axes differ from official sources')
        if not axis['reference_mask'].any() or not (~axis['reference_mask']).any():
            raise ValueError('Both RNA calibration and scored rows required')
        if CASES[dataset][2] and not np.array_equal(axis['reference_mask'], axis['section_ids'].astype(str) == CASES[dataset][2]):
            raise ValueError('Only the same-patient N section may calibrate this T input')
        if (axis.get('spatial_valid_mask') is None or axis['spatial_valid_mask'].dtype != bool
                or axis['spatial_valid_mask'].shape != (reader.shape[0],)):
            raise ValueError('Explicit coordinate validity mask required')
        if dataset in UNVERIFIED_SPATIAL and (axis['spatial_valid_mask'].any() or obs.get('morphology_kind') != 'absent'):
            raise ValueError('Cross-patient image/coordinate mismatch cannot be declared valid')
        if not CASES[dataset][2]:
            with gzip.open(files['spatial/' + dataset + '/filtered_feature_bc_matrix/barcodes.tsv.gz'], 'rt') as handle:
                raw_ids = [line.strip() for line in handle]
            refs, _ = internal_reference_with_provenance(raw_ids, files['spatial/' + dataset + '/annotation.txt'], files['spatial/' + dataset + '/normal.csv'])
            positions = {name: i for i, name in enumerate(raw_ids)}
            if any(name not in positions for name in axis['spot_ids'].astype(str)) or not np.array_equal(
                    axis['reference_mask'], refs[[positions[name] for name in axis['spot_ids'].astype(str)]]):
                raise ValueError('L RNA normal annotations differ from observation references')
    for field in ('arrays', 'counts'):
        path = local_file(observation.parent, obs[field + '_file'])
        if sha256(path) != obs[field + '_sha256']:
            raise ValueError('Prepared observation bytes changed')
        evidence[str(path)] = obs[field + '_sha256']
    truth = read_json(truth_manifest)
    reruns = Path(truth['execution']['receipt']['path']).parent
    text, qc, segments, execution, _ = verified_facets_execution(root, source, manifest, reruns, dataset)
    if (truth.get('kind') != 'matched_bulk_dna' or truth.get('patient_id') != case['patient_id']
            or truth.get('dataset_id') != dataset or truth.get('section_id') != dataset or truth.get('genome_build') != 'GRCh37'
            or truth.get('observation_manifest_sha256') != sha256(observation)
            or Path(truth.get('observation_manifest', '')).resolve() != observation
            or truth.get('execution') != execution or truth.get('pairing') != case
            or truth.get('source_manifest') != _bound(manifest) or Path(truth['source_root']).resolve() != source
            or any(truth.get(key) is not False for key in ('per_spot_truth_available', 'clone_truth_available', 'wgd_truth_available'))):
        raise ValueError('Matched truth differs from verified source, pairing or actual correct-build execution')
    vcf = local_file(truth_manifest.parent, truth['facets_vcf'])
    qc_path = local_file(truth_manifest.parent, truth['qc_file'])
    if (vcf.read_text() != text or sha256(vcf) != truth['sha256'] or sha256(qc_path) != truth['qc_sha256']
            or read_json(qc_path) != {**qc, 'segments': segments}):
        raise ValueError('Truth derivative/QC differs from actual FACETS output')
    for record in list(execution['files'].values()) + [execution['receipt'], execution['historical_vcf']]:
        path = _check_bound(record, root)
        evidence[str(path)] = record['sha256']
    runtime = _check_bound(execution['runtime_entrypoint'], root.parent)
    evidence[str(runtime)] = execution['runtime_entrypoint']['sha256']
    receipt = read_json(execution['receipt']['path'])
    if receipt.get('plan'):
        path = _check_bound(receipt['plan'], root)
        evidence[str(path)] = receipt['plan']['sha256']
    for path in (observation, preparation_path, truth_manifest, vcf, qc_path):
        evidence[str(path)] = sha256(path)
    return {'schema_version': '1.0', 'identity_kind': IDENTITY_KIND, 'study_id': 'HRA000437',
        'patient_id': case['patient_id'], 'source_patient_label': case['patient_id'],
        'individual_accession': case['individual_accession'], 'dataset_id': dataset, 'section_id': dataset,
        'status': 'verified', 'observation_manifest_sha256': sha256(observation),
        'truth_manifest_path': str(truth_manifest), 'truth_manifest_sha256': sha256(truth_manifest),
        'complete_source_derivation': full_derivation,
        'official_st_records': st, 'official_wes_tumor': tumor, 'official_wes_normal': normal,
        'identity_basis': 'Pinned official GSA donor/region joins and reviewed source SHA256s; complete count derivation; actual explicit hg19 FACETS rerun',
        'identity_scope': 'Development-only donor/region correspondence and adjacent bulk WES; RNA annotation/index disagreements remain calibration uncertainty and non-calibration rows are not verified tumor cells; no spot DNA or molecular fingerprint claim',
        'genotype_identity_fingerprint_performed': False, 'evidence_files': evidence}


def checked_expansion_identity(root, path, observation):
    path = Path(path).resolve()
    meta = read_json(path)
    expected = derive_expansion_identity(root, observation, meta['truth_manifest_path'])
    if meta != expected:
        raise ValueError('Expanded HCC identity differs from source/observation/truth evidence')
    evidence = dict(expected['evidence_files'])
    evidence[str(path)] = sha256(path)
    return meta, evidence


def prepare_identities_and_protocol(root, observations, truth, output, *, image, include_hcc1=True, hcc1_protocol=None):
    root, observations, truth = map(lambda p: Path(p).resolve(), (root, observations, truth))
    output = _fresh(_inside(output, root))
    entries = []
    for dataset in CASES:
        observation = observations / dataset / 'manifest.json'
        truth_path = truth / (dataset + '.truth.json')
        identity = derive_expansion_identity(root, observation, truth_path)
        path = write_json(output / (dataset + '.identity.json'), identity)
        entries.append({'id': dataset, 'observation': str(observation), 'identity': str(path),
            'patient_id': identity['patient_id'], 'section_id': dataset, 'partition': 'development',
            'evaluations': [{'task': 'cna_profile', 'truth': str(truth_path), 'parameters': {'bin_size': 100000}},
                            {'task': 'computational_efficiency'}]})
    if include_hcc1:
        hcc1_protocol = _inside(resolve_artifact(hcc1_protocol or 'configs/real_benchmark_spacna_hcc1.json', root=root), root)
        old = read_json(hcc1_protocol)
        if ({item['id'] for item in old['datasets']} != {'HCC-1L', 'HCC-1T'} or len(old['datasets']) != 2
                or any(item.get('patient_id') != 'HCC-1' or item.get('partition') != 'development'
                       or item.get('section_id') != item['id'] for item in old['datasets'])):
            raise ValueError('Existing HCC-1 protocol must preserve two same-patient development regions')
        entries = old['datasets'] + entries
    result = {'schema_version': '1.0', 'image': image, 'timeout_seconds': 1800,
        'scope': 'HRA000437 same-region adjacent bulk RNA/DNA development evidence; five independent patients including existing HCC-1. RNA annotation/index disagreements remain uncertain calibration; non-calibration rows are not independently verified tumor cells. No per-spot DNA, clone, absolute-copy or WGD truth. Frozen primary qualification criteria remain unchanged.',
        'required_tasks': ['cna_profile', 'computational_efficiency'], 'datasets': entries}
    protocol_path = write_json(output / 'protocol.json', result)
    if include_hcc1:
        write_json(output / 'protocol.sources.json', {'existing_hcc1_protocol': _bound(hcc1_protocol),
            'prepared_protocol': _bound(protocol_path), 'original_sources_rewritten': False})
    return result


def prepare_all(root, source, manifest, exports, reruns, output, *, image, hcc1_protocol=None):
    root = Path(root).resolve()
    output = _fresh(_inside(output, root))
    observations = prepare_observations(root, source, manifest, exports, output / 'observations')
    truth = prepare_truth(root, source, manifest, reruns, output / 'observations', output / 'truth')
    protocol = prepare_identities_and_protocol(root, output / 'observations', output / 'truth', output / 'identities',
        image=image, hcc1_protocol=hcc1_protocol)
    result = {'status': 'prepared_and_source_verified', 'source_manifest': _bound(manifest),
        'observations': observations, 'truth': truth, 'protocol': _bound(output / 'identities/protocol.json'),
        'independent_patients_with_existing_hcc1': 5, 'scored_regions_with_existing_hcc1': len(protocol['datasets']),
        'partition': 'development', 'scientific_algorithm_qualification_claimed': False}
    write_json(output / 'preparation.json', result)
    return result
