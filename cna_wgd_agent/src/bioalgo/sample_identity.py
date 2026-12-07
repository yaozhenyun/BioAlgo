"""Patient/section identity from acquired official study metadata."""
import gzip
import re
from pathlib import Path

from .util import read_json, sha256

SERIES = {'GSE144240', 'GSE288483'}


def soft_samples(path):
    samples, current = {}, None
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.startswith('^SAMPLE = '):
                accession = line.strip().split(' = ', 1)[1]
                if accession in samples:
                    raise ValueError('Duplicate GEO sample')
                current = samples[accession] = {}
            elif current is not None and line.startswith('!Sample_') and ' = ' in line:
                key, value = line.strip().split(' = ', 1)
                current.setdefault(key.removeprefix('!Sample_'), []).append(value)
    return samples


def geo_identity(series, gsm, metadata):
    titles = metadata.get('title', [])
    if len(titles) != 1:
        raise ValueError('Exactly one GEO title required')
    title = titles[0]
    if series == 'GSE144240':
        values = [v.removeprefix('patient number: ') for v in metadata.get('characteristics_ch1', [])
                  if v.startswith('patient number: ')]
        match = re.fullmatch(r'(P\d+)_ST_rep\d+', title)
        if not match or values != [match[1]]:
            raise ValueError('GEO ST title and explicit patient characteristic must agree')
        patient = match[1]
        source = 'GEO characteristics_ch1 patient number, crosschecked with ST title'
    elif series == 'GSE288483':
        match = re.fullmatch(r'Ovarian cancer, Patient(\d+)', title)
        if not match:
            raise ValueError('Unrecognized GEO ovarian patient title')
        patient = 'Patient' + match[1]
        source = 'GEO sample title; Pt1/Pt2 supplementary filename prefixes are not patient identity'
    else:
        raise ValueError('Unsupported GEO series')
    return {'study_id': series, 'geo_accession': gsm, 'patient_id': series + ':' + patient,
            'source_patient_label': patient, 'geo_title': title, 'identity_basis': source}


def verified_geo_sources(root, series):
    if series not in SERIES:
        raise ValueError('Unsupported GEO series')
    base = Path(root) / 'data/st_cnabench/public' / series
    soft = base / (series + '_family.soft.gz')
    receipt = soft.with_suffix(soft.suffix + '.download.json')
    record = read_json(receipt)
    digest = sha256(soft)
    expected_url = f'https://ftp.ncbi.nlm.nih.gov/geo/series/{series[:-3]}nnn/{series}/soft/{series}_family.soft.gz'
    if record.get('status') != 'completed' or record.get('sha256') != digest or record.get('url') != expected_url:
        raise ValueError('Verified official GEO metadata receipt required')
    return soft_samples(soft), {str(soft.resolve()): digest, str(receipt.resolve()): sha256(receipt)}


def checked_identity(root, path, observation):
    path, observation = Path(path), Path(observation)
    meta = read_json(path)
    if meta.get('identity_kind') == 'zzh_hcc_expansion_v1':
        from .zzh_hcc_expansion import checked_expansion_identity
        return checked_expansion_identity(root, path, observation)
    if meta.get('study_id') == 'HRA000437':
        from .gsa_hcc_identity import checked_gsa_identity
        return checked_gsa_identity(root, path, observation)
    series, gsm = meta.get('study_id'), meta.get('geo_accession')
    source, evidence = verified_geo_sources(root, series)
    if gsm not in source:
        raise ValueError('GEO sample missing from source metadata')
    expected = geo_identity(series, gsm, source[gsm])
    if meta.get('schema_version') != '1.0' or any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError('Sample identity differs from acquired GEO metadata')
    obs = read_json(observation)
    dataset = obs.get('dataset_id')
    if (meta.get('observation_manifest_sha256') != sha256(observation) or meta.get('dataset_id') != dataset
            or meta.get('section_id') != dataset or not str(dataset).startswith(gsm + '_')):
        raise ValueError('Identity is not bound to this observation')
    source_files = obs.get('source_files', {})
    # Bind the prepared files to official sample supplementary declarations.
    supplementary = {v.rsplit('/', 1)[-1] for k, values in source[gsm].items()
                     if k.startswith('supplementary_file') for v in values}
    if not source_files or any(f.get('name') not in supplementary for f in source_files.values()):
        raise ValueError('Observation source files are not declared for this GEO sample')
    if meta.get('evidence_files') != evidence:
        raise ValueError('Sample identity source hashes changed')
    evidence[str(path.resolve())] = sha256(path)
    return meta, evidence
