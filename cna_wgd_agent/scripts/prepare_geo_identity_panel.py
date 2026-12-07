"""Bind all 20 prepared GEO sections to source-verified patient identities."""
import json
from pathlib import Path

from bioalgo.benchmark_suite import TASKS
from bioalgo.sample_identity import checked_identity, geo_identity, verified_geo_sources
from bioalgo.util import read_json, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/st_cnabench/identities/GEO'
PROTOCOL = ROOT / 'configs/real_benchmark_geo_complete.json'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    image = read_json(ROOT / 'configs/real_benchmark_spatch_qc100.json')['image']
    protocol = {'schema_version': '1.0', 'image': image, 'timeout_seconds': 600,
        'scope': 'All 20 prepared public GEO sections with original selection; source-verified patient identities. Public evaluation, not unseen validation. No independent DNA accuracy until matched truth is acquired.',
        'required_tasks': sorted(TASKS), 'datasets': []}
    rows = []
    for series in ('GSE144240', 'GSE288483'):
        source, evidence = verified_geo_sources(ROOT, series)
        catalog = read_json(ROOT / 'data/st_cnabench/observations' / series / 'catalog.json')
        if not catalog.get('complete'):
            raise ValueError('Incomplete observation catalog')
        for case in catalog['datasets']:
            dataset = case['dataset_id']
            gsm = dataset.split('_', 1)[0]
            observation = ROOT / 'data/st_cnabench/observations' / series / dataset / 'manifest.json'
            meta = dict(geo_identity(series, gsm, source[gsm]), schema_version='1.0', dataset_id=dataset,
                section_id=dataset, observation_manifest_sha256=sha256(observation), evidence_files=evidence)
            path = OUT / (dataset + '.json')
            write_json(path, meta)
            checked_identity(ROOT, path, observation)
            evaluations = []
            for task in sorted(TASKS):
                entry = {'task': task}
                if task in {'computational_efficiency', 'clonal_evolution', 'cna_resolution'}:
                    pass
                elif task in {'cn_loh', 'published_cn_loh'}:
                    entry.update(unavailable_kind='unsupported', unavailable_reason='Prepared RNA-count inputs have no allele-specific evidence; no matched CN-LOH truth acquired.')
                elif task == 'subclone_detection_organ':
                    entry.update(unavailable_kind='unsupported', unavailable_reason='This application is section-level; organ evaluation requires a jointly processed multi-section input and matched clone definitions.')
                else:
                    entry.update(unavailable_kind='blocked', unavailable_reason='No matched independent reference for this prepared GEO section. Other-patient DNA, marker-derived labels and unrelated RNA consensus cannot substitute.')
                evaluations.append(entry)
            protocol['datasets'].append({'id': dataset, 'observation': str(observation.relative_to(ROOT)),
                'patient_id': meta['patient_id'], 'section_id': dataset, 'identity': str(path.relative_to(ROOT)),
                'partition': 'evaluation', 'evaluations': evaluations})
            rows.append({'dataset_id': dataset, 'study_id': series, 'patient_id': meta['patient_id'],
                'section_id': dataset, 'identity': str(path.relative_to(ROOT)), 'identity_sha256': sha256(path),
                'observation': str(observation.relative_to(ROOT)), 'observation_manifest_sha256': sha256(observation),
                'shape': case['shape']})
    if PROTOCOL.exists():
        raise ValueError('Refusing to overwrite an existing protocol')
    write_json(PROTOCOL, protocol)
    catalog = {'status': 'verified', 'datasets': rows, 'patients': len({r['patient_id'] for r in rows}),
        'protocol': str(PROTOCOL.relative_to(ROOT)), 'protocol_sha256': sha256(PROTOCOL),
        'policy': 'Patient identity from official GEO fields, not filename prefixes. Public evaluation is not unseen validation.'}
    write_json(OUT / 'catalog.json', catalog)
    print(json.dumps({'status': 'verified', 'sections': len(rows), 'patients': catalog['patients']}), flush=True)


if __name__ == '__main__':
    main()
