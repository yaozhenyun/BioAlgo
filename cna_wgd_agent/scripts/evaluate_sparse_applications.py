"""Connect completed sparse applications to staged ST-CNABench reports.

No independent truth is invented. This entry point reports feasibility/resources
and exports eligible RNA profiles, while recording unsupported/missing tasks.
"""
import argparse
import json
from pathlib import Path
import platform
import re
import shutil

from bioalgo.benchmark_suite import run_suite
from bioalgo.real_benchmark import export_profile
from bioalgo.paths import resolve_artifact
from bioalgo.util import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--application', action='append', required=True, help='MethodName=application.json')
    parser.add_argument('--patient-id', required=True)
    parser.add_argument('--section-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--same-host-session', action='store_true',
        help='Attest that legacy applications lacking a hardware snapshot were just executed on this inspected submission host')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    observation = json.loads(args.observation.read_text())
    observation_hash = sha256(args.observation)
    cpu_text = Path('/proc/cpuinfo').read_text()
    cpu = next((line.split(':', 1)[1].strip() for line in cpu_text.splitlines() if line.startswith('model name')), platform.processor())
    hardware = {'cpu_model': cpu, 'architecture': platform.machine(), 'kernel': platform.release(), 'cpu_limit': 1, 'memory_limit': '1g'}
    methods, profiles, feasibility = {}, {}, []
    for value in args.application:
        name, filename = value.split('=', 1)
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]*', name) or name in methods:
            raise ValueError('Invalid or duplicated method name')
        path = Path(filename)
        app = json.loads(path.read_text())
        if not app.get('hardware') and not args.same_host_session:
            raise ValueError('Missing execution hardware snapshot; historical hardware cannot be inferred from the current machine')
        if app['observation_manifest_sha256'] != observation_hash or app['status'] != 'completed':
            raise ValueError('This report requires completed matching applications; failed runs must be reported separately')
        prediction = resolve_artifact(app['prediction'])
        validation_path = prediction.parent / 'validation.json'
        validation = json.loads(validation_path.read_text())
        if validation != app['validation'] or sha256(prediction) != validation['prediction_manifest_sha256']:
            raise ValueError('Application prediction validation changed')
        record = app['job'].get('resource_measurement', {})
        if record.get('status') != 'captured':
            raise ValueError('Full GNU time resource capture required')
        perf = resolve_artifact(record['path'])
        if sha256(perf) != record['sha256']:
            raise ValueError('Original resource record changed')
        folder = output / name
        folder.mkdir()
        shutil.copyfile(perf, folder / 'run.perf')
        feasible = validation['performance_comparison_eligible']
        measurement = {'perf': 'run.perf', 'sha256': sha256(folder / 'run.perf'), 'dataset_id': observation['id'],
            'input_sha256': app['input_sha256'], 'hardware': app.get('hardware', hardware), 'execution_environment': app['image'],
            'hardware_provenance': app.get('hardware_provenance', 'Current submission host inspected immediately after same-session applications; explicitly attested by caller'),
            'measurement_scope': 'Candidate Python process including input hash checking, inference and prediction serialization; excludes host export and container startup',
            'measurement_tool': 'GNU time -v', 'memory_scope': 'algorithm_process_tree',
            'status': 'completed' if feasible else 'failed', 'execution_status': app['job']['status'],
            'feasibility': validation, 'candidate_sha256': app['candidate_sha256'], 'candidate_arguments': app['candidate_arguments'],
            'candidate_origin': app['candidate_origin'], 'application_sha256': sha256(path),
            'job_fingerprint': app['job']['fingerprint'],
            'limitation': 'Single local run per configuration; not a robust speed ranking or a paper runtime reproduction'}
        write_json(folder / 'measurement.json', measurement)
        methods[name] = str(folder / 'measurement.json')
        feasibility.append({'method': name, 'observation_manifest_sha256': observation_hash,
                            **validation, 'application_sha256': sha256(path)})
        if feasible:
            profile = export_profile(args.observation, prediction, folder / 'profile', patient_id=args.patient_id,
                                     section_id=args.section_id)
            profiles[name] = {'path': str(folder / 'profile/profile.json'), 'genes_retained': profile['genes_retained'],
                              'sha256': sha256(folder / 'profile/profile.json')}
    write_json(output / 'feasibility.json', {'dataset_id': observation['id'], 'methods': feasibility,
        'scope': 'Paper high-resolution preprocessing retention plus separately reported prediction callability'})
    tasks = ['cna_profile', 'cn_loh', 'tumor_normal', 'subclone_detection_in_slice', 'subclone_detection_organ',
             'subclone_genomic_profile', 'segmentation_accuracy', 'clonal_evolution', 'cna_resolution', 'computational_efficiency']
    evaluations = [{'id': 'resources', 'task': 'computational_efficiency', 'inputs': methods},
                  {'id': 'dna-profile', 'task': 'cna_profile', 'unavailable_kind': 'blocked',
                   'unavailable_reason': 'No independent matched DNA profile available for SPATCH. Paired scRNA requires a separately labeled RNA-proxy track; it is not DNA truth.'}]
    reasons = {'cn_loh': 'Relative RNA outputs contain no allele-specific CN-LOH probabilities.',
        'tumor_normal': 'These engineering configurations output no tumor classifications; source RNA annotations are not independent pathology truth.',
        'subclone_detection_in_slice': 'No clone labels emitted by these configurations.',
        'subclone_detection_organ': 'No multi-section clone labels emitted.',
        'subclone_genomic_profile': 'No predicted clone profiles or independent clone-specific DNA profiles available.',
        'segmentation_accuracy': 'No called CNA segments or independent segmentation truth available.',
        'clonal_evolution': 'No clone profiles or inferred trees emitted.',
        'cna_resolution': 'Gene smoothing windows are not called CNA segment lengths.'}
    evaluations.extend({'id': task.replace('_', '-'), 'task': task, 'unavailable_kind': 'unsupported',
                         'unavailable_reason': reason} for task, reason in reasons.items())
    spec = output / 'suite_spec.json'
    write_json(spec, {'schema_version': '1.0', 'required_tasks': tasks, 'evaluations': evaluations})
    suite = run_suite(root, spec, output / 'suite')
    report = {'status': suite['status'], 'dataset_id': observation['id'], 'profiles': profiles,
        'suite': str(output / 'suite/result.json'), 'suite_sha256': sha256(output / 'suite/result.json'),
        'scope': 'Staged real-input evaluation of explicitly supplied configurations. Feasibility/resources measured; no biological accuracy claimed.'}
    write_json(output / 'result.json', report)
    print(json.dumps(report), flush=True)
    return 0 if report['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
