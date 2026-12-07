"""Score existing frozen P6 relative predictions against newly acquired DNA.

No inference or model calls; unsupported optional outputs remain explicit.
"""
import argparse
import json
from pathlib import Path
import shutil

from bioalgo.benchmark_suite import run_suite
from bioalgo.datasets import dataset_registry
from bioalgo.orchestrator import snapshot_code
from bioalgo.paths import resolve_artifact
from bioalgo.real_benchmark import export_profile
from bioalgo.real_execution import freeze_protocol, verify_frozen
from bioalgo.util import read_json, sha256, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=root / 'runs/benchmark-p6-full-20260924')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    previous, output = args.source_run.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError('Fresh DNA evaluation directory required')
    original_result_hash = sha256(previous / 'result.json')
    original = read_json(previous / 'result.json')
    old_protocol = read_json(previous / 'protocol.json')
    for name, digest in old_protocol['files'].items():
        if sha256(resolve_artifact(name, base=root)) != digest:
            raise ValueError('Original input protocol has changed')
    frozen = freeze_protocol(root, root / 'configs/real_benchmark_p6_full_dna.json')
    case, = frozen['protocol']['datasets']
    if len(original['datasets']) != 1 or original['datasets'][0]['id'] != case['id']:
        raise ValueError('Only the recorded full P6 section is supported')
    panel = {item['id']: item for item in read_json(previous / 'candidates.json')}
    if {row['method'] for row in original['applications']} != set(panel):
        raise ValueError('Original planned candidate denominator differs')
    if any(row['status'] != 'completed' for row in original['applications']):
        raise ValueError('Replay requires the previously completed relative-only panel')
    output.mkdir(parents=True)
    snapshot_code(root, output)
    shutil.copyfile(__file__, output / 'replay_script.py')
    write_json(output / 'protocol.json', frozen)
    profiles, measurements, receipts = {}, {}, []
    for row in original['applications']:
        method = row['method']
        app_path = resolve_artifact(row['application'], base=root)
        if sha256(app_path) != row['application_sha256']:
            raise ValueError('Historical application changed')
        app = read_json(app_path)
        candidate = panel[method]
        if sha256(resolve_artifact(candidate['code_artifact'], base=root)) != candidate['code_sha256'] or app['candidate_sha256'] != candidate['code_sha256']:
            raise ValueError('Frozen candidate code changed')
        if app['observation_manifest_sha256'] != sha256(Path(case['observation'])):
            raise ValueError('Recorded prediction is not for the complete P6 input')
        if any(item.get('status') == 'completed' for item in row.get('optional_outputs', {}).values()):
            raise ValueError('Optional outputs require the full run-candidates evaluation path, not this relative-only replay')
        prediction = resolve_artifact(app['prediction'], base=root)
        if sha256(prediction) != app['validation']['prediction_manifest_sha256']:
            raise ValueError('Historical prediction manifest changed')
        # Revalidate every binary buffer and re-export from frozen predictions.
        export_profile(case['observation'], prediction, output / method / 'profile',
                       patient_id=case['patient_id'], section_id=case['section_id'])
        original_profile = app_path.parent / 'profile/profile.tsv'
        fresh_profile = output / method / 'profile/profile.tsv'
        if sha256(fresh_profile) != sha256(original_profile):
            raise ValueError('Re-export differs from the original frozen sample profile')
        profiles[method] = str(output / method / 'profile/profile.json')
        measurements[method] = str(app_path.parent / 'measurement/measurement.json')
        receipts.append({'method': method, 'application_sha256': sha256(app_path),
            'prediction_manifest_sha256': sha256(prediction), 'profile_sha256': sha256(fresh_profile),
            'candidate_sha256': candidate['code_sha256'], 'reexport_matches_original': True})
    entries = []
    for item in case['evaluations']:
        entry = dict(item, id='p6-' + item['task'].replace('_', '-'))
        if item.get('unavailable_reason'):
            pass
        elif item['task'] == 'cna_profile':
            entry['inputs'] = profiles
        elif item['task'] == 'computational_efficiency':
            entry['inputs'] = measurements
        else:
            entry.pop('truth', None)
            entry.update(unavailable_kind='unsupported', unavailable_reason='These frozen relative-only candidates did not emit the optional outputs required by this task.')
        entries.append(entry)
    spec = write_json(output / 'suite.json', {'schema_version': '1.0', 'required_tasks': frozen['protocol']['required_tasks'], 'evaluations': entries})
    result = run_suite(root, spec, output / 'suite')
    verify_frozen(frozen)
    if sha256(previous / 'result.json') != original_result_hash:
        raise ValueError('Historical result changed during replay')
    registry = dataset_registry(root)
    write_json(output / 'registry.json', registry)
    cna = read_json(output / 'suite/p6-cna-profile/result.json')
    record = {'status': result['status'], 'counts': result['counts'], 'source_run': str(previous),
        'source_result_sha256': original_result_hash, 'source_result_unchanged': True, 'inference_reruns': 0,
        'api_calls': 0, 'predictions': receipts, 'suite_result_sha256': sha256(output / 'suite/result.json'),
        'cna_status': cna['status'], 'common_bins': cna['common_bins'], 'truth_bins': cna['truth_bins'],
        'common_truth_coverage': cna['common_truth_coverage'], 'metrics': cna['metrics'],
        'scope': 'New matched bulk DNA scoring of previously frozen engineering outputs; no algorithm repair or patient-generalization claim'}
    write_json(output / 'result.json', record)
    print(json.dumps(record, indent=2), flush=True)
    if cna['status'] != 'completed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
