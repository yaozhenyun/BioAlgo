"""Run an explicitly supplied portable-CSR candidate in the standard Docker sandbox."""
import argparse
import json
import platform
from pathlib import Path
import shutil
import subprocess

from bioalgo.execution import EnvironmentRegistry, EnvironmentSpec, JobRunner
from bioalgo.sparse_inputs import export_sparse_candidate_inputs
from bioalgo.sparse_predictions import assemble_sparse_prediction
from bioalgo.util import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--candidate-origin', choices=['build_time_reference', 'runtime_api_generated', 'external_baseline'], default='build_time_reference')
    parser.add_argument('--candidate-arg', action='append', default=[])
    args = parser.parse_args()
    image = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', args.image], text=True).strip()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / 'workspace'
    input_path = export_sparse_candidate_inputs(args.observation, workspace)
    shutil.copyfile(args.candidate, workspace / 'candidate.py')
    cpu_text = Path('/proc/cpuinfo').read_text()
    cpu = next((line.split(':', 1)[1].strip() for line in cpu_text.splitlines() if line.startswith('model name')), platform.processor())
    record = {'status': 'running', 'input_sha256': sha256(input_path), 'observation_manifest_sha256': sha256(args.observation),
        'candidate_sha256': sha256(args.candidate), 'candidate_origin': args.candidate_origin, 'api_calls': 0,
        'image': image, 'candidate_arguments': args.candidate_arg,
        'hardware': {'cpu_model': cpu, 'architecture': platform.machine(), 'kernel': platform.release(), 'cpu_limit': 1, 'memory_limit': '1g'},
        'hardware_provenance': 'WSL submission host inspected before this job; sandbox CPU/memory limits are from JobRunner'}
    write_json(output / 'application.json', record)
    registry = EnvironmentRegistry(output / 'environments.json')
    registry.register(EnvironmentSpec(id='sparse-candidate', kind='docker', image=image))
    runner = JobRunner(output / 'jobs', registry)
    job = runner.submit_job('sparse-candidate', workspace, 'candidate.py',
        args=['--input', '{workspace}/input.json', '--output', '{output}', *args.candidate_arg],
        expected_artifacts=['prediction.json', 'relative_cna.bin', 'callable_mask.bin', 'observation_indices.npy', 'gene_indices.npy'],
        job_id='sparse-candidate', timeout=600, measure_resources=True)
    job = runner.wait(job['id'], timeout=615)
    record.update(status=job['status'], job=job)
    if job['status'] == 'completed':
        try:
            prediction, validation = assemble_sparse_prediction(args.observation, job['output_dir'], output / 'prediction',
                input_sha256=record['input_sha256'], candidate_sha256=record['candidate_sha256'], origin=args.candidate_origin)
            record.update(prediction=prediction, validation=validation)
        except Exception as exc:
            record.update(status='rejected_output', error=str(exc))
    write_json(output / 'application.json', record)
    print(json.dumps({k: v for k, v in record.items() if k != 'job'}), flush=True)
    return 0 if record['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
