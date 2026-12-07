from copy import deepcopy
from pathlib import Path
import gzip
import json
import shutil
import subprocess

import numpy as np
import pytest
from scipy import sparse
from scipy.io import mmwrite

from bioalgo import zzh_hcc_expansion as expansion
from bioalgo.util import sha256


def test_normal_feature_alignment_does_not_impute_or_guess():
    tumor = [['ENSG1', 'A', 'Gene Expression'], ['ENSG2', 'DUP', 'Gene Expression'],
             ['ENSG3', 'DUP', 'Gene Expression']]
    features, mapping = expansion.map_normal_features(['A', 'DUP', 'OTHER'], tumor)
    assert features[0][0] == 'ENSG1'
    assert mapping[1]['decision'] == 'ambiguous_symbol'
    assert mapping[2]['decision'] == 'unmapped_symbol'
    assert all(row[0].startswith('UNMAPPED_NORMAL:') for row in features[1:])
    with pytest.raises(ValueError, match='Multiple normal features'):
        expansion.map_normal_features(['A', 'ENSG1'], tumor)


def test_sparse_union_preserves_counts_without_positional_gene_join():
    first = {'ids': ['t'], 'features': [['ENSG2', 'B', 'Gene Expression'], ['ENSG1', 'A', 'Gene Expression']],
             'counts': sparse.csr_matrix([[2, 3]])}
    normal = {'ids': ['n'], 'features': [['ENSG1', 'A', 'Gene Expression'], ['UNMAPPED_NORMAL:Z', 'Z', 'Gene Expression']],
              'counts': sparse.csr_matrix([[5, 7]])}
    matrix, features = expansion.join_count_axes([first, normal])
    assert [row[0] for row in features] == ['ENSG2', 'ENSG1', 'UNMAPPED_NORMAL:Z']
    assert np.array_equal(matrix.toarray(), [[2, 3, 0], [0, 5, 7]])
    assert matrix.sum() == first['counts'].sum() + normal['counts'].sum()
    bad = deepcopy(normal)
    bad['features'][0][1] = 'another-symbol'
    with pytest.raises(ValueError, match='Conflicting source'):
        expansion.join_count_axes([first, bad])


def test_noninteger_normalized_counts_are_rejected(tmp_path):
    path = tmp_path / 'counts.mtx'
    mmwrite(path, sparse.csr_matrix([[1, 2.5]]))
    with pytest.raises(ValueError, match='nonnegative integer'):
        expansion._integer_matrix(path, ['g'], ['s1', 's2'])


@pytest.mark.parametrize('dataset', ['CHC-1L', 'ICC-1L'])
def test_known_cross_patient_coordinate_copy_cannot_be_declared_measured(tmp_path, dataset):
    files = {}
    prefix = 'spatial/' + dataset + '/filtered_feature_bc_matrix/'
    for name, content in [('features.tsv.gz', 'ENSG1\tA\tGene Expression\n'),
                          ('barcodes.tsv.gz', 'barcode1\nbarcode2\n')]:
        path = tmp_path / name
        with gzip.open(path, 'wt') as handle:
            handle.write(content)
        files[prefix + name] = path
    matrix = tmp_path / 'matrix.mtx.gz'
    with gzip.open(matrix, 'wb') as handle:
        mmwrite(handle, sparse.csr_matrix([[2, 3]], dtype=np.int64))
    files[prefix + 'matrix.mtx.gz'] = matrix
    # Deliberately do not provide the suspect image/coordinate paths. Neither
    # their presence nor duplicated geometry may become observation evidence.
    piece = expansion.read_tumor(files, dataset)
    assert piece['spatial_valid'] is False
    assert not piece['coordinates'].any()
    assert piece['counts'].sum() == 5 and piece['keep'].all()


def test_official_patient_join_rejects_another_donor():
    run = {'sampleAcc': 'S', 'expTitle': 'A_ST', 'runTitle': 'A_ST', 'strategyName': 'OTHER',
           'studyId': 662, 'biosampleAcc': 'B'}
    sample = {'sampleName': 'A', 'name': 'OTHER_PATIENT', 'accession': 'I', 'studyId': 662, 'biosampleAcc': 'B'}
    with pytest.raises(ValueError, match='donor/region'):
        expansion._official_record({'R': run}, {'S': sample}, 'R', 'A', 'ST', 'EXPECTED_PATIENT', 'I')


def test_all_seven_official_cases_use_four_patients():
    source = Path('/mnt/d/BioAlgo/cna_wgd_agent')
    if not (source / 'data/spacna_hcc/pairing.json').exists():
        pytest.skip('Pinned official source dataset is not present on this test host')
    identities = [expansion.official_case(source, dataset) for dataset in expansion.CASES]
    assert {row[0]['patient_id'] for row in identities} == {'cHC-1', 'HCC-3', 'HCC-4', 'ICC-1'}
    for case, spatial, tumor, normal, evidence in identities:
        individual = case['individual_accession']
        assert all(record['individual_accession'] == individual for record in spatial + [tumor, normal])
        assert len(evidence) >= 5


def test_facets_plan_preserves_individual_seed_and_integer_neighborhood(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    producer = root / 'data/spacna_hcc/source/metadata/cnv_facets.R'
    producer.parent.mkdir(parents=True)
    producer.write_text('# test producer\n')
    monkeypatch.setattr(expansion, 'PRODUCER_SHA', sha256(producer))
    rscript = tmp_path / 'runtime/Rscript'
    rscript.parent.mkdir()
    rscript.write_text('#!/bin/sh\n')
    manifest = root / 'source-manifest.json'
    manifest.write_text('[]')
    files = {}
    case_records = {}
    for dataset, (directory, nbhd, _) in expansion.CASES.items():
        prefix = 'wes/result_hg19/' + directory + '/'
        source = root / 'source' / prefix
        source.mkdir(parents=True)
        normal, tumor = '/original/normal.bam', '/original/' + dataset + '.bam'
        old = source / '.vcf.gz'
        with gzip.open(old, 'wt') as handle:
            handle.write('##reference=hg38\n##est_insert_size=' + str(nbhd + 0.79) + '\n')
            handle.write('##cnv_facets.RCommand=producer -t ' + tumor + ' -n ' + normal +
                         ' -vcf /vcf19/common_all_20180423_chr.vcf.gz -o original\n')
        pileup = source / '.csv.gz'
        pileup.write_bytes(b'original-pileup')
        files[prefix + '.csv.gz'] = pileup
        files[prefix + '.vcf.gz'] = old
        case_records[dataset] = {'patient_id': dataset[:-1], 'remote_wes_normal_bam': normal, 'remote_wes_tumor_bam': tumor}
    monkeypatch.setattr(expansion, 'verified_sources', lambda *a, **kw: files)
    monkeypatch.setattr(expansion, 'official_case', lambda r, d: (case_records[d], None, None, None, None))
    plan = expansion.facets_plan(root, root / 'source', manifest, rscript, root / 'new-reruns')
    assert not (root / 'new-reruns').exists()
    assert len(plan['jobs']) == 7 and plan['bam_access_required'] is False
    expected = {'CHC-1L': 231, 'CHC-1T': 231, 'HCC-3L': 172, 'HCC-3T': 172,
                'HCC-4L': 172, 'HCC-4T': 172, 'ICC-1L': 163}
    for job in plan['jobs']:
        argv = job['argv']
        assert argv[argv.index('--gbuild') + 1] == 'hg19'
        assert int(argv[argv.index('--nbhd-snp') + 1]) == expected[job['dataset_id']]
        assert argv[argv.index('--rnd-seed') + 1] == '/original/normal.bam /original/' + job['dataset_id'] + '.bam'
        assert '--unmatched' not in argv


@pytest.mark.parametrize('assay_name', ['RNA', 'Spatial', 'ambiguous'])
def test_rds_export_reads_raw_counts_without_seurat_or_downsampling(tmp_path, assay_name):
    rscript = shutil.which('Rscript')
    if not rscript:
        pytest.skip('Rscript is unavailable')
    dependency = subprocess.run([rscript, '-e', "quit(status=if(requireNamespace('Matrix',quietly=TRUE))0 else 2)"],
                                capture_output=True, text=True)
    if dependency.returncode:
        pytest.skip('Matrix is unavailable')
    source = tmp_path / 'normal.rds'
    create = tmp_path / 'fixture.R'
    create.write_text("library(Matrix)\nsetClass('FixtureAssay',slots=c(counts='dgCMatrix'))\n"
        "setClass('FixtureSeurat',slots=c(assays='list',images='list'))\n"
        "m<-as(Matrix(matrix(c(1,0,2,3,4,0),nrow=2),sparse=TRUE),'dgCMatrix')\n"
        "rownames(m)<-c('A','B');colnames(m)<-c('b1','b2','b3')\n"
        "assays<-setNames(list(new('FixtureAssay',counts=m)), '" + ('RNA' if assay_name == 'ambiguous' else assay_name) + "')\n"
        "assays[['SCT']]<-new('FixtureAssay',counts=m*100)\n"
        + ("assays[['Spatial']]<-new('FixtureAssay',counts=m)\n" if assay_name == 'ambiguous' else '') +
        "x<-new('FixtureSeurat',assays=assays,images=list())\n"
        "saveRDS(x,commandArgs(TRUE)[1])\n")
    subprocess.run([rscript, str(create), str(source)], check=True, capture_output=True, text=True)
    script = Path(__file__).parents[1] / 'scripts/export_zzh_hcc_normal_counts.R'
    target = tmp_path / 'exported'
    proc = subprocess.run([rscript, str(script), str(source), str(target), str(tmp_path)], capture_output=True, text=True)
    if assay_name == 'ambiguous':
        assert proc.returncode != 0 and 'Exactly one explicit' in proc.stderr
        assert not target.exists()
        return
    assert proc.returncode == 0, proc.stderr
    summary = expansion.read_export_summary(target / 'export.tsv')
    assert summary['spots'] == 3 and summary['genes'] == 2 and summary['counts_total'] == 10
    assert summary['normalized_data_used'] is False and summary['full_available_counts_exported'] is True
    assert summary['assay'] == assay_name and summary['count_slot'] == assay_name + '@counts'
    assert summary['count_axis_roundtrip_verified'] is True
    matrix = expansion._integer_matrix(target / 'counts.mtx', ['A', 'B'], ['b1', 'b2', 'b3'])
    assert matrix.shape == (3, 2) and matrix.sum() == 10


def test_complete_normal_calibration_audits_short_legacy_indices(tmp_path):
    source = tmp_path / 'normal.csv'
    source.write_text('3\n4\n')
    official = {'modality': 'ST', 'sample_name': 'HCC-3N',
        'sample_title': 'Hepatocellular carcinoma normal section',
        'sample_description': 'Spatial transcriptomics data of a hepatocellular carcinoma normal section'}
    record = expansion.normal_reference_provenance(source, 3, ['n1', 'n2', 'n3'], official)
    assert record['complete_normal_count_rows'] == 3
    assert record['additional_normal_source_indices'] == [5]
    assert record['additional_normal_barcodes'] == ['n3']
    assert record['legacy_indices_cover_all_normal_rows'] is False
    assert source.read_text() == '3\n4\n'
    bad = dict(official, sample_description='Tumor section')
    with pytest.raises(ValueError, match='normal-section metadata'):
        expansion.normal_reference_provenance(source, 3, ['n1', 'n2', 'n3'], bad)
    source.write_text('2\n3\n')
    with pytest.raises(ValueError, match='inside the matched N section'):
        expansion.normal_reference_provenance(source, 3, ['n1', 'n2', 'n3'], official)


def test_internal_reference_intersection_preserves_and_exposes_source_disagreements(tmp_path):
    annotation, indices = tmp_path / 'annotation.txt', tmp_path / 'normal.csv'
    annotation.write_text('a\tnormal\nb\tunknown\nc\tnormal\nd\tunknown\n')
    indices.write_text('0\n1\n')
    mask, record = expansion.internal_reference_with_provenance(['a', 'b', 'c', 'd'], annotation, indices)
    assert mask.tolist() == [True, False, False, False]
    assert record['complete_source_count_rows'] == 4 and record['source_rows_subsampled'] == 0
    assert [row['barcode'] for row in record['annotation_index_disagreements']] == ['b', 'c']
    assert record['annotation_index_disagreements'][0]['legacy_normal_index'] is True
    assert record['annotation_index_disagreements'][1]['annotation_normal'] is True
    indices.write_text('0\n0\n')
    with pytest.raises(ValueError, match='Unique integer source normal indices'):
        expansion.internal_reference_with_provenance(['a', 'b', 'c', 'd'], annotation, indices)


def test_identity_roundtrip_checks_all_rows_and_archival_excluded_features(tmp_path, monkeypatch):
    import h5py
    root = tmp_path / 'project'
    root.mkdir()
    gtf = root / 'data/spacna_hcc/references/gencode.v19.annotation.gtf.gz'
    gtf.parent.mkdir(parents=True)
    gtf.write_bytes(b'fixture-annotation')
    monkeypatch.setattr(expansion, 'GENCODE_SHA', sha256(gtf))
    monkeypatch.setattr(expansion, 'gene_annotation', lambda _: {'ENSG1': {('1', 0, 10)}, 'ENSG2': {('1', 20, 30)}})
    monkeypatch.setattr(expansion, 'CASES', {'HCC-3T': ('result_3t', 172, 'HCC-3N')})
    legacy = root / 'normal.csv'
    legacy.write_text('3\n')
    files = {'spatial/HCC-3T/normal.csv': legacy}
    monkeypatch.setattr(expansion, 'verified_sources', lambda *a, **kw: files)
    official = {'modality': 'ST', 'sample_name': 'HCC-3N', 'sample_title': 'A normal section',
                'sample_description': 'A normal section'}
    official_st = [{}, official]
    monkeypatch.setattr(expansion, 'official_case', lambda *a: ({'patient_id': 'HCC-3'}, official_st, {}, {}, {}))
    exports = root / 'exports/HCC-3N'
    exports.mkdir(parents=True)
    receipt = exports / 'receipt.json'
    receipt.write_text('{"files": {}}')
    tumor = {'section': 'HCC-3T', 'ids': ['t1', 't2', 'empty'],
        'features': [['ENSG1', 'A', 'Gene Expression'], ['ENSG2', 'B', 'Gene Expression']],
        'counts': sparse.csr_matrix([[4, 0], [0, 5], [0, 0]]),
        'keep': np.array([True, True, False]), 'coordinates': np.array([[1, 1], [2, 2], [3, 3]]),
        'spatial_valid': True, 'feature_mapping': []}
    normal = {'section': 'HCC-3N', 'ids': ['n1', 'n2'],
        'features': [['ENSG1', 'A', 'Gene Expression'], ['UNMAPPED_NORMAL:Z', 'Z', 'Gene Expression']],
        'counts': sparse.csr_matrix([[1, 8], [2, 0]]), 'keep': np.ones(2, bool),
        'coordinates': np.zeros((2, 2)), 'spatial_valid': False, 'feature_mapping': [], 'export_receipt': receipt}
    monkeypatch.setattr(expansion, 'read_tumor', lambda *a: tumor)
    monkeypatch.setattr(expansion, 'read_normal', lambda *a: normal)
    source_manifest = root / 'manifest.json'
    source_manifest.write_text('[]')
    output = root / 'prepared'
    catalog = expansion.prepare_observations(root, root, source_manifest, exports.parent, output)
    observation = output / 'HCC-3T/manifest.json'
    assert catalog['datasets'][0]['source_count_shape'] == [5, 3]
    expected = expansion.verify_complete_source_derivation(root, files, source_manifest, observation, official_st)
    assert expected['shape'] == [4, 1] and expected['dense_entries'] == 4
    assert expected['reference_rows'] == 2 and expected['source_count_total'] == 20
    meta = json.loads(observation.read_text())
    assert meta['morphology_kind'] == 'absent'
    # A fabricated source-count change outside the scored/common gene domain
    # must fail even if an operator recomputes the outer file hash.
    archived = observation.parent / meta['counts_file']
    with h5py.File(archived, 'r+') as h5:
        data = h5['X/data'][:]
        data[1] += 1  # ENSG2 is excluded from the common feature view.
        h5['X/data'][:] = data
    meta['counts_sha256'] = sha256(archived)
    observation.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='Archived full counts'):
        expansion.verify_complete_source_derivation(root, files, source_manifest, observation, official_st)
    with h5py.File(archived, 'r+') as h5:
        data[1] -= 1
        h5['X/data'][:] = data
    axes_path = observation.parent / meta['arrays_file']
    with np.load(axes_path, allow_pickle=False) as stored:
        axes = {key: stored[key] for key in stored.files}
    for key in ('source_row_indices', 'spot_ids', 'section_ids', 'reference_mask', 'coordinates', 'spatial_valid_mask'):
        axes[key] = np.delete(axes[key], 1, axis=0)
    np.savez_compressed(axes_path, **axes)
    meta.update(counts_sha256=sha256(archived), arrays_sha256=sha256(axes_path), prepared_shape=[3, 1])
    observation.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='complete eligible source rows'):
        expansion.verify_complete_source_derivation(root, files, source_manifest, observation, official_st)
