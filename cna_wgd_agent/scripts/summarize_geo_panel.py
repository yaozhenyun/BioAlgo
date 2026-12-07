"""Summarize every declared GEO application, including failed and unscored work."""
import argparse
from collections import Counter
import json
from pathlib import Path

import pandas as pd

from bioalgo.benchmark_ranking import rank_benchmark
from bioalgo.util import read_json, sha256, stable_hash, write_json


def checked(path, digest):
    path = Path(path)
    if sha256(path) != digest:
        raise ValueError('Report artifact changed: ' + str(path))
    return read_json(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source, out = args.run.resolve(), args.output.resolve()
    result = read_json(source / 'result.json')
    frozen, panel = read_json(source / 'protocol.json'), read_json(source / 'candidates.json')
    if result['status'] == 'running' or len(result['applications']) != result['planned_pairs']:
        raise ValueError('Wait for a terminal, fully accounted panel; do not summarize a partial live file')
    if stable_hash(frozen) != result['protocol_sha256'] or stable_hash(panel) != result['candidate_panel_sha256']:
        raise ValueError('Protocol or candidate panel hash changed')
    planned = frozen['protocol']['datasets']
    cases = {r['id']: r for r in planned}
    ids = frozen['source_verified_identities']
    if set(cases) != set(ids) or set(cases) != {r['id'] for r in result['datasets']}:
        raise ValueError('Missing planned or source-verified dataset')
    methods = [r['id'] for r in panel]
    if Counter((r['dataset'], r['method']) for r in result['applications']) != Counter((d, m) for d in cases for m in methods):
        raise ValueError('Application matrix differs from frozen plan')
    out.mkdir(parents=True, exist_ok=False)
    applications, tasks, resources, reports = [], [], [], []
    for row in result['applications']:
        app = checked(row['application'], row['application_sha256'])
        record = {'dataset_id': row['dataset'], 'study_id': ids[row['dataset']]['study_id'],
            'patient_id': ids[row['dataset']]['patient_id'], 'method': row['method'],
            'status': row['status'], 'execution_status': app['status'], 'reason': row.get('reason'),
            'candidate_origin': app['candidate_origin'], 'candidate_sha256': app['candidate_sha256'],
            'api_calls': app['api_calls'], 'profile_available': row['profile_available']}
        if row['profile_available']:
            path = Path(row['application']).parent / 'profile/profile.json'
            profile = read_json(path)
            if sha256(path.parent / profile['profile']) != profile['sha256']:
                raise ValueError('Profile table changed')
            record.update(profile_sha256=sha256(path), spots_eligible=profile['spots_eligible'],
                genes_total=profile['genes_total'], genes_retained=profile['genes_retained'],
                retained_observations=profile['retention_gate']['retained_observations'],
                input_observations=profile['retention_gate']['input_observations'])
        applications.append(record)
    for case in result['datasets']:
        suite_path = Path(case['suite'])
        suite = checked(suite_path, case['suite_sha256'])
        if sorted(r['task'] for r in suite['evaluations']) != sorted(frozen['protocol']['required_tasks']):
            raise ValueError('A required task disappeared')
        resource = None
        for row in suite['evaluations']:
            tasks.append({'dataset_id': case['id'], 'task': row['task'], 'status': row['status'],
                'reason': row.get('reason'), 'result_sha256': row.get('result_sha256')})
            if row['task'] == 'computational_efficiency' and row.get('result'):
                path = suite_path.parent / row['result']
                report = checked(path, row['result_sha256'])
                resource = {'path': str(path), 'sha256': row['result_sha256']}
                for measurement in report['measurements']:
                    resources.append(dict(measurement, dataset_id=case['id'], study_id=ids[case['id']]['study_id'],
                        patient_id=ids[case['id']]['patient_id']))
        reports.append({'dataset_id': case['id'], 'study_id': ids[case['id']]['study_id'], 'reports': {
            'computational_efficiency': resource or {'status': 'blocked', 'unavailable_reason': 'No valid resource report'}}})
    pd.DataFrame(applications).to_csv(out / 'applications.tsv', sep='\t', index=False)
    pd.DataFrame(tasks).to_csv(out / 'task_coverage.tsv', sep='\t', index=False)
    pd.DataFrame(resources).to_csv(out / 'resources.tsv', sep='\t', index=False)
    spec = {'schema_version': '1.0', 'methods': methods,
        'comparison_protocol': 'Exploratory resource comparison of two fixed engineering reference configurations on every planned GEO section; same pinned Docker image, 1 CPU and 1 GiB per job. Equal-study aggregation. Single run per pair, no robust speed superiority or biological-accuracy claim. Public datasets are not unseen validation.',
        'groups': [{'id': 'measured-resources', 'metrics': [
            {'task': 'computational_efficiency', 'metric': 'runtime_sec'},
            {'task': 'computational_efficiency', 'metric': 'peak_rss_kib'}], 'datasets': reports}]}
    write_json(out / 'ranking_spec.json', spec)
    ranking = rank_benchmark(out / 'ranking_spec.json', out / 'resource_ranking')
    summary = {'status': result['status'], 'source_run': str(source), 'source_result_sha256': sha256(source / 'result.json'),
        'datasets': len(cases), 'patients': len({v['patient_id'] for v in ids.values()}),
        'studies': sorted({v['study_id'] for v in ids.values()}), 'planned_pairs': result['planned_pairs'],
        'application_states': dict(Counter(r['status'] for r in applications)),
        'task_states': dict(Counter(r['status'] for r in tasks)), 'declared_task_evaluations': len(tasks),
        'resource_ranking_status': ranking['status'], 'api_calls': result['api_calls'],
        'locally_executed_published_methods': False, 'independent_dna_accuracy_established': False,
        'scope': 'Complete declared public execution matrix; blocked/unsupported biology remains visible',
        'limitations': ['Engineering references, not new bioalgo algorithm development.',
            'Missing matched independent truth prevents biological accuracy claims.',
            'Resource measurements are single-run exploratory comparisons.']}
    write_json(out / 'result.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
