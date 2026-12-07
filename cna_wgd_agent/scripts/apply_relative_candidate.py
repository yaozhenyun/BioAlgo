"""Run an explicit relative-CNA candidate locally in Docker on approved observations."""
import argparse
import json
from pathlib import Path
import shutil
import platform
import subprocess

import numpy as np

from bioalgo.execution import EnvironmentRegistry, EnvironmentSpec, JobRunner
from bioalgo.paths import resolve_artifact
from bioalgo.live import assemble_prediction, export_candidate_inputs
from bioalgo.util import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--image', help='Existing Docker image; resolved to an immutable local image ID')
    parser.add_argument('--measure-resources', action='store_true')
    parser.add_argument('--candidate-origin', choices=['build_time_reference', 'runtime_api_generated', 'external_baseline'], default='build_time_reference',
                        help='Default: application of a supplied frozen candidate, not newly generated in this run')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = args.candidate.resolve(strict=True)
    observation = args.observations.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / 'workspace'
    export_candidate_inputs(observation, workspace)
    shutil.copyfile(source, workspace / 'candidate.py')
    metadata = {'candidate': str(source), 'candidate_sha256': sha256(source),
                'candidate_origin': args.candidate_origin,
                'observation_manifest_sha256': sha256(observation),
                'input_sha256': sha256(workspace / 'input.npz'), 'api_calls': 0,
                'claim': 'Descriptive relative RNA signal only; no independent genomic or historical WGD accuracy.'}
    write_json(output / 'application.json', {**metadata, 'status': 'running'})
    registry = EnvironmentRegistry(root / 'configs/environments.json')
    environment_id = 'candidate-numpy'
    if args.image:
        image_id = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', args.image], text=True).strip()
        registry = EnvironmentRegistry(output / 'environments.json')
        environment_id = 'application-image'
        registry.register(EnvironmentSpec(id=environment_id, kind='docker', image=image_id))
    runner = JobRunner(output / 'jobs', registry)
    job = runner.submit_job(environment_id, workspace, 'candidate.py',
        args=['--input', '{workspace}/input.npz', '--output', '{output}/predictions.npz'],
        expected_artifacts=['predictions.npz'], job_id='apply-' + sha256(source)[:12], timeout=120,
        measure_resources=args.measure_resources)
    job = runner.wait(job['id'], timeout=135)
    status = {**metadata, 'status': job['status'], 'job': job}
    if job['status'] == 'completed':
        prediction = assemble_prediction(observation, Path(job['output_dir']) / 'predictions.npz',
                                         output / 'prediction', 'pooled-relative-cna', origin=args.candidate_origin)
        with np.load(Path(prediction).parent / 'predictions.npz', allow_pickle=False) as data:
            signal, mask = data['relative_cna'], data['callable_mask'].astype(bool)
            status.update(prediction=prediction, shape=list(signal.shape), coverage=float(mask.mean()),
                          finite_callable=bool(np.isfinite(signal[mask]).all()))
    measurement = job.get('resource_measurement', {})
    if measurement.get('status') == 'captured':
        perf = resolve_artifact(measurement['path'])
        if sha256(perf) != measurement['sha256']:
            raise ValueError('Resource artifact hash changed')
        directory = output / 'measurement'
        directory.mkdir()
        shutil.copyfile(perf, directory / 'run.perf')
        cpu_info = Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else ''
        cpu = next((line.split(':', 1)[1].strip() for line in cpu_info.splitlines() if line.startswith('model name')), platform.processor())
        om = json.loads(observation.read_text())
        manifest = {'perf': 'run.perf', 'sha256': sha256(directory / 'run.perf'),
            'dataset_id': om['id'], 'input_sha256': metadata['input_sha256'],
            'hardware': {'cpu_model': cpu, 'architecture': platform.machine(), 'kernel': platform.release(),
                         'cpu_limit': 1, 'memory_limit': '1g'},
            'execution_environment': job['spec']['environment']['image'],
            'measurement_scope': 'Python process including input loading, inference and prediction serialization; excludes container startup and host preparation',
            'measurement_tool': 'GNU time -v', 'memory_scope': 'algorithm_process_tree', 'status': job['status'],
            'candidate_sha256': metadata['candidate_sha256'], 'job_fingerprint': job['fingerprint']}
        write_json(directory / 'measurement.json', manifest)
        status['measurement_manifest'] = str(directory / 'measurement.json')
    write_json(output / 'application.json', status)
    print(json.dumps({k: v for k, v in status.items() if k != 'job'}, indent=2))
    return 0 if status['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
