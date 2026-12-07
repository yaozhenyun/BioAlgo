"""Compose all currently prepared small-data inputs, preserving every QC100 view."""
from copy import deepcopy
import json
from pathlib import Path

import yaml

from bioalgo.benchmark_rna_proxy import SHARES
from bioalgo.benchmark_suite import TASKS
from bioalgo.util import read_json, sha256, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root / 'configs/real_benchmark_public_complete.json'
    live_path = root / 'configs/live_public_benchmark.yaml'
    receipt = root / 'data/st_cnabench/public_panel_20260924.json'
    if any(p.exists() for p in (destination, live_path, receipt)):
        raise FileExistsError('Refusing to overwrite an existing public panel')
    paths = [root / 'configs' / name for name in (
        'real_benchmark_geo_complete.json', 'real_benchmark_p6_full_dna.json',
        'real_benchmark_spatch_qc100.json', 'live_sparse_benchmark.yaml')]
    catalog_path = root / 'data/st_cnabench/observations/SPATCH_COAD_QC100/catalog.json'
    geo, p6, spatch = map(read_json, paths[:3])
    catalog = read_json(catalog_path)
    if (len(geo['datasets']) != 20 or len(p6['datasets']) != 1
            or len(spatch['datasets']) != 1 or catalog.get('status') != 'complete'
            or len(catalog['datasets']) != 12):
        raise ValueError('Expected all 20 GEO sections, one full P6 and 12 QC100 views')
    if len({p['image'] for p in (geo, p6, spatch)}) != 1:
        raise ValueError('Component protocols must use the same pinned Docker image')
    cases = deepcopy(geo['datasets'] + p6['datasets'])
    provenance, seen = {}, set()
    for record in catalog['datasets']:
        share, resolution = record['id'].removeprefix('SPATCH_COAD_QC100_').rsplit('_', 1)
        if share not in SHARES or resolution not in {'native', '16um', '32um'} or (share, resolution) in seen:
            raise ValueError('Unexpected or duplicate QC100 section/resolution')
        seen.add((share, resolution))
        observation = root / record['manifest']
        if sha256(observation) != record['manifest_sha256']:
            raise ValueError('Prepared observation changed')
        case = deepcopy(spatch['datasets'][0])
        case.update(id=record['id'], observation=record['manifest'], section_id=share)
        cases.append(case)
        provenance[record['id']] = {'platform': record['platform'], 'resolution': resolution,
                                    'section_id': share, 'manifest_sha256': record['manifest_sha256']}
    for case in cases:
        entries = {e['task']: e for e in case['evaluations']}
        missing = TASKS - entries.keys()
        if missing - {'published_cn_loh', 'published_mouse_clone_correlation'}:
            raise ValueError('Unexpected task missing from source protocol')
        for task in missing:
            entries[task] = {'task': task, 'unavailable_kind': 'unsupported',
                             'unavailable_reason': ('Mouse supplementary reference outputs do not supply matched truth for this human RNA input.'
                                if task == 'published_mouse_clone_correlation' else
                                'No paired published CN-LOH reference or allele-aware candidate input is available.')}
        case['evaluations'] = [entries[t] for t in sorted(TASKS)]
    protocol = {'schema_version': '1.0', 'image': geo['image'], 'timeout_seconds': 600,
                'scope': 'All 33 currently prepared small-data input views: 20 GEO sections, one full P6 with matched bulk DNA, and four SPATCH technologies at native/16um/32um resolution. Same-section resolution views are paired technical analyses, not independent patients. SPATCH is a full-tissue extension, not exact paper ROI reproduction. Public evaluation; no unseen-validation claim.',
                'required_tasks': sorted(TASKS), 'datasets': cases}
    live = yaml.safe_load(paths[3].read_text())
    live.update(name='live-public-benchmark', real_benchmark_protocol=str(destination.relative_to(root)))
    write_json(destination, protocol)
    live_path.write_text(yaml.safe_dump(live, sort_keys=False), encoding='utf-8')
    write_json(receipt, {'status': 'prepared', 'datasets': len(cases), 'task_declarations': len(cases) * len(TASKS),
                        'source_sha256': {str(p.relative_to(root)): sha256(p) for p in [*paths, catalog_path]},
                        'protocol': str(destination.relative_to(root)), 'protocol_sha256': sha256(destination),
                        'live_config': str(live_path.relative_to(root)), 'live_config_sha256': sha256(live_path),
                        'spatch_views': provenance,
                        'exclusions': ['Legacy capped P6 and older non-QC100 views are preserved but superseded by complete current views.',
                                       'Reference-only published outputs have no paired executable RNA input here; use their dedicated task suites.',
                                       'Unavailable controlled/raw-heavy cohorts and exact unpublished ROIs remain unscored.'],
                        'execution_status': 'Not run; use benchmark plan before run-candidates or live generation.'})
    print(json.dumps({'status': 'prepared', 'datasets': len(cases), 'tasks': len(cases) * len(TASKS),
                      'protocol': str(destination), 'live_config': str(live_path)}, indent=2), flush=True)


if __name__ == '__main__':
    main()
