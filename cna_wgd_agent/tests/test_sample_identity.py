"""Source identity checks: filename prefixes must never determine patient splits."""
import gzip
from pathlib import Path

import pytest

from bioalgo.sample_identity import checked_identity, geo_identity, verified_geo_sources
from bioalgo.util import read_json, sha256, write_json


def fixture(tmp_path):
    series = 'GSE288483'
    gsm = 'GSM8768680'
    base = tmp_path / 'data/st_cnabench/public' / series
    base.mkdir(parents=True)
    soft = base / (series + '_family.soft.gz')
    filename = gsm + '_Pt1-2_matrix.mtx.gz'
    with gzip.open(soft, 'wt') as stream:
        stream.write('^SAMPLE = ' + gsm + '\n!Sample_title = Ovarian cancer, Patient2\n'
                     '!Sample_supplementary_file_1 = ftp://example.test/' + filename + '\n')
    write_json(soft.with_suffix(soft.suffix + '.download.json'), {'status': 'completed', 'sha256': sha256(soft),
        'url': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE288nnn/GSE288483/soft/GSE288483_family.soft.gz'})
    observation = write_json(tmp_path / 'observation.json', {'dataset_id': gsm + '_Pt1-2',
        'source_files': {'matrix': {'name': filename, 'sha256': 'fixture'}}})
    source, evidence = verified_geo_sources(tmp_path, series)
    identity = write_json(tmp_path / 'identity.json', dict(geo_identity(series, gsm, source[gsm]),
        schema_version='1.0', dataset_id=gsm + '_Pt1-2', section_id=gsm + '_Pt1-2',
        observation_manifest_sha256=sha256(observation), evidence_files=evidence))
    return observation, identity, soft


def test_ov_identity_uses_patient_title_not_filename(tmp_path):
    observation, identity, _ = fixture(tmp_path)
    meta, evidence = checked_identity(tmp_path, identity, observation)
    assert meta['patient_id'] == 'GSE288483:Patient2'
    assert meta['dataset_id'].endswith('Pt1-2')
    assert len(evidence) == 3


def test_cscc_replicates_share_patient_from_explicit_characteristics():
    for rep in (1, 2, 3):
        result = geo_identity('GSE144240', 'fixture', {'title': [f'P2_ST_rep{rep}'],
            'characteristics_ch1': ['tissue: cSCC', 'patient number: P2']})
        assert result['patient_id'] == 'GSE144240:P2'
    with pytest.raises(ValueError, match='must agree'):
        geo_identity('GSE144240', 'fixture', {'title': ['P2_ST_rep1'], 'characteristics_ch1': ['patient number: P5']})


@pytest.mark.parametrize('field,value', [('patient_id', 'GSE288483:Patient1'),
    ('dataset_id', 'other'), ('section_id', 'other'), ('observation_manifest_sha256', 'changed')])
def test_mismatched_identity_rejected(tmp_path, field, value):
    observation, identity, _ = fixture(tmp_path)
    meta = read_json(identity)
    meta[field] = value
    write_json(identity, meta)
    with pytest.raises(ValueError):
        checked_identity(tmp_path, identity, observation)


def test_changed_geo_source_rejected(tmp_path):
    observation, identity, soft = fixture(tmp_path)
    with gzip.open(soft, 'wt') as out:
        out.write('modified')
    with pytest.raises(ValueError, match='receipt'):
        checked_identity(tmp_path, identity, observation)


def test_other_sample_file_cannot_be_relabelled_as_this_patient(tmp_path):
    observation, identity, _ = fixture(tmp_path)
    obs = read_json(observation)
    obs['source_files']['matrix']['name'] = 'different.mtx.gz'
    write_json(observation, obs)
    meta = read_json(identity)
    meta['observation_manifest_sha256'] = sha256(observation)
    write_json(identity, meta)
    with pytest.raises(ValueError, match='not declared'):
        checked_identity(tmp_path, identity, observation)


def test_expanded_hcc_dispatch_precedes_original_hcc1_handler(tmp_path, monkeypatch):
    from bioalgo import zzh_hcc_expansion, gsa_hcc_identity
    identity = write_json(tmp_path / 'expanded.json', {'identity_kind': 'zzh_hcc_expansion_v1', 'study_id': 'HRA000437'})
    expected = ({'verified': 'expanded'}, {})
    monkeypatch.setattr(zzh_hcc_expansion, 'checked_expansion_identity', lambda *args: expected)
    monkeypatch.setattr(gsa_hcc_identity, 'checked_gsa_identity', lambda *args: pytest.fail('Expanded case reached HCC-1 handler'))
    assert checked_identity(tmp_path, identity, tmp_path / 'observation.json') == expected
