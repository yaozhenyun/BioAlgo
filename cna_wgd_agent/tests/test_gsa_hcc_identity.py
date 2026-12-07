"""Reject donor/region relabelling and stale files in the HCC identity gate."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from bioalgo.gsa_hcc_identity import CORE_FILES, REMOTE, SNAPSHOTS, derive_gsa_identity
from bioalgo.sample_identity import checked_identity
from bioalgo.util import read_json, sha256, write_json


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def hcc_identity(tmp_path):
    base = tmp_path / 'data/spacna_hcc'
    metadata = base / 'source/metadata'
    metadata.mkdir(parents=True)
    # Reuse the actual pinned official tables; no synthetic study identity is accepted.
    for name in SNAPSHOTS:
        shutil.copyfile(ROOT / 'data/spacna_hcc/source/metadata' / name, metadata / name)
    shutil.copyfile(ROOT / 'data/spacna_hcc/pairing.json', base / 'pairing.json')
    files, source_files = [], {}
    for section in ('HCC-1T', 'HCC-1N'):
        for name in CORE_FILES:
            relative = section + '/' + name
            path = base / 'source' / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(('Engineering fixture source only: ' + relative).encode())
            files.append({'path': relative, 'remote_path': REMOTE + '/spatial/' + relative,
                          'bytes': path.stat().st_size, 'sha256': sha256(path)})
            source_files[relative] = {'name': str(path), 'sha256': sha256(path)}
    acquisition = write_json(base / 'source/acquisition.json',
        {'status': 'verified', 'remote_root': REMOTE, 'files': files})
    source_files['acquisition_receipt'] = {'name': str(acquisition), 'sha256': sha256(acquisition)}
    gtf = base / 'references/gencode.v19.annotation.gtf.gz'
    gtf.parent.mkdir()
    gtf.write_bytes(b'Engineering fixture annotation only')
    source_files['gene_annotation'] = {'name': str(gtf), 'sha256': sha256(gtf)}
    directory = base / 'observations/HCC-1T'
    directory.mkdir(parents=True)
    axes = directory / 'axes.npz'
    np.savez(axes, section_ids=np.asarray(['HCC-1T', 'HCC-1N']), reference_mask=np.asarray([False, True]))
    counts = directory / 'counts.h5ad'
    counts.write_bytes(b'Engineering fixture observation bytes only')
    observation = write_json(directory / 'manifest.json', {'id': 'HCC-1T', 'dataset_id': 'HCC-1T',
        'real_data': True, 'genome_build': 'GRCh37', 'arrays_file': axes.name, 'arrays_sha256': sha256(axes),
        'counts_file': counts.name, 'counts_sha256': sha256(counts), 'annotation_sha256': sha256(gtf),
        'source_files': source_files})
    identity = write_json(tmp_path / 'identity.json', derive_gsa_identity(tmp_path, observation))
    return tmp_path, observation, identity


def test_gsa_identity_joins_regions_to_one_official_patient_and_freezes_source_bytes(hcc_identity):
    root, observation, identity = hcc_identity
    meta, evidence = checked_identity(root, identity, observation)
    assert meta['study_id'] == 'HRA000437' and meta['patient_id'] == 'HCC-1'
    assert meta['individual_accession'] == 'HRI077812' and meta['section_id'] == 'HCC-1T'
    assert [row['run_accession'] for row in meta['official_st_records']] == ['HRR172342', 'HRR172340']
    assert meta['official_wes_tumor']['run_accession'] == 'HRR172365'
    assert meta['official_wes_normal']['run_accession'] == 'HRR172362'
    assert str(root / 'data/spacna_hcc/pairing.json') in evidence
    assert str(root / 'data/spacna_hcc/source/HCC-1N/filtered_feature_bc_matrix/matrix.mtx.gz') in evidence
    assert meta['genotype_identity_fingerprint_performed'] is False


@pytest.mark.parametrize('field,value', [('individual_accession', 'HRI077815'),
    ('section_id', 'HCC-1L'), ('observation_manifest_sha256', '0' * 64)])
def test_swapped_individual_section_or_observation_binding_is_rejected(hcc_identity, field, value):
    root, observation, identity = hcc_identity
    meta = read_json(identity)
    meta[field] = value
    write_json(identity, meta)
    with pytest.raises(ValueError, match='identity manifest differs'):
        checked_identity(root, identity, observation)


def test_pairing_cannot_replace_official_patient_or_tumor_region(hcc_identity):
    root, observation, identity = hcc_identity
    pairing_path = root / 'data/spacna_hcc/pairing.json'
    pairing = read_json(pairing_path)
    next(row for row in pairing['cases'] if row['dataset_id'] == 'HCC-1T')['wes_tumor_accession'] = 'HRR172364'
    write_json(pairing_path, pairing)
    with pytest.raises(ValueError, match='Pairing differs'):
        checked_identity(root, identity, observation)


def test_relabelled_acquisition_section_is_rejected_even_with_updated_receipt_hash(hcc_identity):
    root, observation, _ = hcc_identity
    receipt = root / 'data/spacna_hcc/source/acquisition.json'
    acquisition = read_json(receipt)
    acquisition['files'][0]['remote_path'] = acquisition['files'][0]['remote_path'].replace('spatial/HCC-1T/', 'spatial/HCC-3T/')
    write_json(receipt, acquisition)
    obs = read_json(observation)
    obs['source_files']['acquisition_receipt']['sha256'] = sha256(receipt)
    write_json(observation, obs)
    with pytest.raises(ValueError, match='another section'):
        derive_gsa_identity(root, observation)


def test_changed_official_table_or_st_source_bytes_are_rejected(hcc_identity):
    root, observation, _ = hcc_identity
    path = root / 'data/spacna_hcc/source/HCC-1T/filtered_feature_bc_matrix/matrix.mtx.gz'
    old = path.read_bytes()
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='source bytes changed'):
        derive_gsa_identity(root, observation)
    path.write_bytes(old)
    metadata = root / 'data/spacna_hcc/source/metadata/HRA000437_individuals.json'
    metadata.write_text(metadata.read_text().replace('HRI077812', 'HRI077815'))
    with pytest.raises(ValueError, match='metadata bytes'):
        derive_gsa_identity(root, observation)


def test_N_cannot_enter_scored_T_rows(hcc_identity):
    root, observation, _ = hcc_identity
    axes = observation.parent / 'axes.npz'
    np.savez(axes, section_ids=np.asarray(['HCC-1T', 'HCC-1N']), reference_mask=np.asarray([True, False]))
    obs = read_json(observation)
    obs['arrays_sha256'] = sha256(axes)
    write_json(observation, obs)
    with pytest.raises(ValueError, match='only provide calibration'):
        derive_gsa_identity(root, observation)
