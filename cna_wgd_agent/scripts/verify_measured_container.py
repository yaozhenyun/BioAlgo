"""Exercise real container measurement through the native efficiency report.

This is an engineering smoke run, not a biological accuracy benchmark.
"""
import json
from pathlib import Path
import platform
import shutil
import subprocess
import uuid

from bioalgo.benchmark_efficiency import evaluate_efficiency
from bioalgo.execution import EnvironmentRegistry, EnvironmentSpec, JobRunner
from bioalgo.paths import resolve_artifact
from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    image = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}',
                                    'bioalgo-candidate:py312-measured-20260923'], text=True).strip()
    run = ROOT / 'runs' / ('benchmark-container-measurement-' + uuid.uuid4().hex[:10])
    workspace = run / 'candidate'
    workspace.mkdir(parents=True)
    script = workspace / 'main.py'
    script.write_text('import pathlib,sys\na = bytearray(8 * 1024**2)\n'
                      'pathlib.Path(sys.argv[1]).write_text(str(len(a)))\n')
    registry = EnvironmentRegistry(run / 'environments.json')
    registry.register(EnvironmentSpec(id='measured-container', kind='docker', image=image))
    runner = JobRunner(run / 'jobs', registry)
    job = runner.submit_job('measured-container', workspace, 'main.py', args=['{output}/result.txt'],
                            expected_artifacts=['result.txt'], timeout=30, measure_resources=True)
    job = runner.wait(job['id'])
    write_json(run / 'job-result.json', job)
    if job['status'] != 'completed':
        raise RuntimeError(runner.read_job_log(job['id']))
    measured = job['resource_measurement']
    source = resolve_artifact(measured['path'])
    if file_hash(source) != measured['sha256']:
        raise ValueError('Measured artifact changed')
    inputs = run / 'measurement'
    inputs.mkdir()
    shutil.copyfile(source, inputs / 'run.perf')
    manifest = inputs / 'measurement.json'
    write_json(manifest, {'perf': 'run.perf', 'sha256': file_hash(inputs / 'run.perf'),
        'dataset_id': 'engineering-smoke-no-biological-data', 'input_sha256': file_hash(script),
        'hardware': {'architecture': platform.machine(), 'cpu_limit': 1, 'memory_limit': '1g',
                     'host_kernel': platform.release()},
        'execution_environment': image, 'measurement_scope': 'Python interpreter and smoke script inside container',
        'measurement_tool': 'GNU time -v', 'memory_scope': 'algorithm_process_tree', 'status': job['status']})
    report = evaluate_efficiency(ROOT, {'Smoke': manifest}, run / 'efficiency')
    print(json.dumps({'run': str(run), 'status': job['status'], 'measurements': report['measurements']}))


if __name__ == '__main__':
    main()
