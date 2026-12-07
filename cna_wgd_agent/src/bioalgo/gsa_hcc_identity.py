"""HCC-1 identity from pinned GSA run/sample/individual records and source bytes.

This verifies declared donor and region metadata. It does not claim molecular
fingerprinting or byte equivalence to an independently downloaded GSA archive.
"""
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from .observations import local_file
from .paths import resolve_artifact
from .util import read_json, sha256, write_json


STUDY = 'HRA000437'
PATIENT = 'HCC-1'
INDIVIDUAL = 'HRI077812'
REMOTE = '/srv/input-provider/spatial_cnv/data/hcc/HCC-1'
SNAPSHOTS = {
    'HRA000437_runs.json': (
        'https://ngdc.cncb.ac.cn/gsa-human/ajaxb/runinstudy?accession=HRA000437&pageSize=100&pageNo=1',
        '1a3140f34a0b87a51ac038271b4f41bdbb4f201e768cdd175daebb80c0b6b377'),
    'HRA000437_individuals.json': (
        'https://ngdc.cncb.ac.cn/gsa-human/ajaxb/indinstudy?accession=HRA000437&pageSize=100&pageNo=1',
        'b0c64e099fc624499c2a3ba0de64497138665793204bf301293cad471c57c49f'),
    'livercancer-st-data.htm': (
        'http://lifeome.net/supp/livercancer-st/data.htm',
        '2f4533c00a951c5841801712a5ea221f92c7e5d34efe8e90afa65cb47aa123dc'),
    'HRR172364_run.html': (
        'https://ngdc.cncb.ac.cn/gsa-human/browse/runDetail/HRR172364',
        'b8934b5dbb8027afc24ea1d8aa9f79905533f58511e4ff5c9cd0f7305779d89f'),
}
ST_RUNS = {'HCC-1N': 'HRR172340', 'HCC-1L': 'HRR172341', 'HCC-1T': 'HRR172342'}
CASES = {'HCC-1L': ('HRR172364', 'HCC-1-L.Tumor'), 'HCC-1T': ('HRR172365', 'HCC-1-T')}
CORE_FILES = ('filtered_feature_bc_matrix/matrix.mtx.gz', 'filtered_feature_bc_matrix/features.tsv.gz',
              'filtered_feature_bc_matrix/barcodes.tsv.gz', 'spatial/tissue_positions_list.csv',
              'spatial/scalefactors_json.json', 'spatial/tissue_hires_image.png')


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = set()

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.hrefs.update(value for key, value in attrs if key == 'href' and value)


def _unique(rows, key):
    result = {}
    for row in rows:
        value = row.get(key)
        if not value or value in result:
            raise ValueError('Missing or duplicate official GSA ' + key)
        result[value] = row
    return result


def _sources(root):
    base = Path(root).resolve() / 'data/spacna_hcc'
    pairing_path = base / 'pairing.json'
    pairing = read_json(pairing_path)
    if pairing.get('study_accession') != STUDY or pairing.get('status') != 'verified':
        raise ValueError('Verified HRA000437 pairing required')
    declared = _unique(pairing.get('metadata_sources', []), 'path')
    if set(declared) != {'data/spacna_hcc/source/metadata/' + name for name in SNAPSHOTS}:
        raise ValueError('Exact independently acquired GSA metadata sources required')
    evidence = {str(pairing_path): sha256(pairing_path)}
    for name, (url, digest) in SNAPSHOTS.items():
        path = base / 'source/metadata' / name
        record = declared['data/spacna_hcc/source/metadata/' + name]
        if record.get('url') != url or record.get('sha256') != digest or sha256(path) != digest:
            raise ValueError('Pinned official GSA metadata bytes or source URL changed')
        evidence[str(path)] = digest
    runs = read_json(base / 'source/metadata/HRA000437_runs.json')
    individuals = read_json(base / 'source/metadata/HRA000437_individuals.json')
    for doc, field in ((runs, 'runViews'), (individuals, 'individualViews')):
        if doc.get('accession') != STUDY or doc.get('totalCount') != 49 or len(doc.get(field, [])) != 49:
            raise ValueError('Complete official HRA000437 tables required')
    links = _Links()
    links.feed((base / 'source/metadata/livercancer-st-data.htm').read_text())
    return base, pairing, _unique(runs['runViews'], 'runAcc'), _unique(individuals['individualViews'], 'sampleAcc'), links.hrefs, evidence


def _record(runs, samples, run, name, modality):
    row = runs.get(run, {})
    sample = samples.get(row.get('sampleAcc'), {})
    strategy = 'WES' if modality == 'WES' else 'OTHER'
    if (row.get('expTitle') != name + '_' + modality or row.get('runTitle') != name + '_' + modality
            or row.get('strategyName') != strategy or row.get('studyId') != 662
            or sample.get('sampleName') != name or sample.get('name') != PATIENT
            or sample.get('accession') != INDIVIDUAL or sample.get('studyId') != 662
            or row.get('biosampleAcc') != sample.get('biosampleAcc')):
        raise ValueError('Official GSA run, sample, individual or region mismatch')
    return {'run_accession': run, 'sample_accession': row['sampleAcc'],
            'biosample_accession': row['biosampleAcc'], 'sample_name': name,
            'individual_accession': sample['accession'], 'modality': modality}


def derive_gsa_identity(root, observation):
    """Recheck source table joins and bind all contributing prepared/source files."""
    observation = resolve_artifact(observation, base=Path(root)).resolve()
    obs = read_json(observation)
    dataset = obs.get('dataset_id')
    if dataset not in CASES or obs.get('id') != dataset or not obs.get('real_data') or obs.get('genome_build') != 'GRCh37':
        raise ValueError('Supported HCC-1 real GRCh37 observation required')
    base, pairing, runs, samples, links, evidence = _sources(root)
    sections = [dataset] if dataset == 'HCC-1L' else [dataset, 'HCC-1N']
    st = [_record(runs, samples, ST_RUNS[section], section, 'ST') for section in sections]
    tumor_run, tumor_name = CASES[dataset]
    tumor = _record(runs, samples, tumor_run, tumor_name, 'WES')
    normal = _record(runs, samples, 'HRR172362', 'HCC-1-N', 'WES')
    cases = [case for case in pairing.get('cases', []) if case.get('dataset_id') == dataset]
    if len(cases) != 1:
        raise ValueError('One HCC region pairing required')
    case = cases[0]
    expected_pair = {'patient_id': PATIENT, 'individual_accession': INDIVIDUAL,
        'st_run_accession': st[0]['run_accession'], 'st_sample_accession': st[0]['sample_accession'],
        'wes_tumor_accession': tumor_run, 'wes_tumor_sample_accession': tumor['sample_accession'],
        'wes_normal_accession': normal['run_accession'], 'wes_normal_sample_accession': normal['sample_accession'],
        'source_url': SNAPSHOTS['HRA000437_runs.json'][0],
        'individual_source_url': SNAPSHOTS['HRA000437_individuals.json'][0]}
    if case.get('status') != 'verified' or any(case.get(key) != value for key, value in expected_pair.items()):
        raise ValueError('Pairing differs from official GSA donor/region records')
    if any(section + '.tar.gz' not in links for section in sections):
        raise ValueError('ST sample not declared in the original study download index')
    source = base / 'source'
    acquisition_path = source / 'acquisition.json'
    acquisition = read_json(acquisition_path)
    if acquisition.get('status') != 'verified' or acquisition.get('remote_root') != REMOTE:
        raise ValueError('Verified acquisition from the inspected HCC source required')
    acquired = _unique(acquisition.get('files', []), 'path')
    source_files = obs.get('source_files', {})
    required = {section + '/' + name for section in sections for name in CORE_FILES}
    if not required <= set(source_files) or not {'acquisition_receipt', 'gene_annotation'} <= set(source_files):
        raise ValueError('Observation lacks source-bound ST counts, barcodes or coordinates')
    evidence[str(acquisition_path)] = sha256(acquisition_path)
    for key, item in source_files.items():
        path = resolve_artifact(item['name'], base=observation.parent).resolve()
        digest = sha256(path)
        if digest != item.get('sha256'):
            raise ValueError('Observation source bytes changed: ' + key)
        if key == 'acquisition_receipt':
            if path != acquisition_path or digest != evidence[str(acquisition_path)]:
                raise ValueError('Observation acquisition receipt differs')
        elif key == 'gene_annotation':
            if path != base / 'references/gencode.v19.annotation.gtf.gz' or digest != obs.get('annotation_sha256'):
                raise ValueError('Observation annotation binding differs')
        else:
            row = acquired.get(key, {})
            if (path != (source / key).resolve() or not path.is_relative_to(source)
                    or digest != row.get('sha256') or path.stat().st_size != row.get('bytes', row.get('size'))):
                raise ValueError('Observation source differs from acquired bytes: ' + key)
            if not key.startswith('metadata/'):
                if key.split('/', 1)[0] not in sections or row.get('remote_path') != REMOTE + '/spatial/' + key:
                    raise ValueError('ST acquisition belongs to another section')
        evidence[str(path)] = digest
    for field in ('arrays', 'counts'):
        path = local_file(observation.parent, obs[field + '_file'])
        if sha256(path) != obs.get(field + '_sha256'):
            raise ValueError('Prepared observation bytes changed: ' + field)
        evidence[str(path)] = obs[field + '_sha256']
    with np.load(local_file(observation.parent, obs['arrays_file']), allow_pickle=False) as axes:
        section_axis, refs = axes['section_ids'].astype(str), axes['reference_mask']
        if set(section_axis) != set(sections) or refs.dtype != bool or refs.shape != section_axis.shape:
            raise ValueError('Prepared observation section/reference axes differ')
        if dataset == 'HCC-1T' and not np.array_equal(refs, section_axis == 'HCC-1N'):
            raise ValueError('HCC-1N must only provide calibration in the HCC-1T input')
        if not refs.any() or not (~refs).any():
            raise ValueError('HCC observation needs calibration and scored rows')
    evidence[str(observation)] = sha256(observation)
    return {'schema_version': '1.0', 'study_id': STUDY, 'patient_id': PATIENT,
        'source_patient_label': PATIENT, 'individual_accession': INDIVIDUAL,
        'dataset_id': dataset, 'section_id': dataset, 'status': 'verified',
        'observation_manifest_sha256': sha256(observation), 'official_st_records': st,
        'official_wes_tumor': tumor, 'official_wes_normal': normal,
        'identity_basis': 'Pinned official GSA run/sample/individual joins; original study ST download names; hash-verified acquired and prepared bytes',
        'identity_scope': 'Donor and anatomical region metadata; adjacent bulk WES, not per-spot or molecular fingerprint identity',
        'source_file_identity_scope': 'Server acquisition under official sample-labelled directories; independently downloaded archive byte equivalence not established',
        'genotype_identity_fingerprint_performed': False, 'evidence_files': evidence}


def checked_gsa_identity(root, path, observation):
    path = Path(path).resolve()
    meta, expected = read_json(path), derive_gsa_identity(root, observation)
    if meta != expected:
        raise ValueError('GSA identity manifest differs from verified source or observation')
    evidence = dict(expected['evidence_files'])
    evidence[str(path)] = sha256(path)
    return meta, evidence


def prepare_hcc_identities(root, observations, output):
    """Create fresh identity manifests only after both region checks succeed."""
    root, observations, output = Path(root), Path(observations), Path(output)
    if output.exists():
        raise FileExistsError('Fresh HCC identity output directory required')
    records = {dataset: derive_gsa_identity(root, observations / dataset / 'manifest.json') for dataset in CASES}
    output.mkdir(parents=True)
    cases = []
    for dataset, record in records.items():
        path = write_json(output / (dataset + '.identity.json'), record)
        checked_gsa_identity(root, path, observations / dataset / 'manifest.json')
        cases.append({'dataset_id': dataset, 'patient_id': PATIENT, 'section_id': dataset,
            'identity': str(path.resolve()), 'identity_sha256': sha256(path)})
    catalog = {'status': 'verified', 'study_id': STUDY, 'independent_patient_count': 1, 'cases': cases,
        'identity_scope': records['HCC-1L']['identity_scope'], 'genotype_identity_fingerprint_performed': False}
    write_json(output / 'catalog.json', catalog)
    return catalog
