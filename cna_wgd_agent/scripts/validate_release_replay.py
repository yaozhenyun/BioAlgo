"""Small explicit Docker fixture for package verification, never a research result."""
import argparse
from pathlib import Path
import shutil
import subprocess

from bioalgo.autonomous_runtime import Journal
from bioalgo.autonomous_release import prepare_release_inputs, verify_staged_release, validate_published_release
from bioalgo.real_execution import apply_candidate
from bioalgo.simulation import generate_world
from bioalgo.util import sha256, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--image', required=True)
    args = parser.parse_args()
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    image = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', args.image], text=True).strip()
    source = root / 'fixture-source.py'
    source.write_text('''# Explicit fixed integration fixture, not a generated scientific algorithm.
import argparse
import numpy as np
p = argparse.ArgumentParser()
p.add_argument('--input')
p.add_argument('--output')
a = p.parse_args()
with np.load(a.input, allow_pickle=False) as d:
    values = np.log2((d['counts'].astype(float) + 1) / (np.mean(d['counts'], axis=0) + 1))
    calls = d['count_mask'].copy()
np.savez_compressed(a.output, relative_cna=values, callable_mask=calls)
''')
    candidate = {'id': 'fixture-release', 'code_artifact': str(source), 'code_sha256': sha256(source),
        'origin': 'runtime_api_generated', 'io_contract': 'npz_v1', 'arguments': []}
    # Origin enum is required by the executor; summary explicitly records that
    # this test source was a fixed fixture and no model was called.
    limits, timeout = {'memory_limit': '8g', 'cpu_limit': 1}, 60
    journal = Journal(root / 'stages')
    def original(out):
        world = generate_world(out / 'world', 246801, 'cna', split='evaluation', n_spots=24, n_genes=30)
        app = apply_candidate(world['observation_manifest'], candidate, out / 'original', image=image,
            timeout=timeout, execution_limits=limits)
        if app['status'] != 'completed':
            raise RuntimeError('Original fixture execution failed: ' + str(app))
        return {'seeds': [246801], 'rows': [{'candidate': candidate['id'], 'seed': 246801,
            'scenario': 'cna', 'failure': None, 'observation_manifest': world['observation_manifest'],
            'prediction': app['prediction'], 'application': app}]}
    validation = journal.stage('round-001-validation', {'fixed_integration_fixture': True}, original)
    pending, final = root / 'release-pending-000', root / 'release'
    pending.mkdir()
    shutil.copyfile(source, pending / 'candidate.py')
    inputs = prepare_release_inputs(candidate, candidate['code_sha256'], validation,
        root / 'stages/round-001-validation/complete.json', final, image=image,
        execution_limits=limits, timeout_seconds=timeout)
    name = 'round-001-release-verification'
    verified = journal.stage(name, inputs, lambda out: verify_staged_release(inputs, pending, out), resume_incomplete=True)
    receipt = root / 'stages' / name / 'complete.json'
    write_json(pending / 'release.json', {'status': 'qualified', 'rounds': 1,
        'candidate_sha256': candidate['code_sha256'], 'files': {'candidate.py': sha256(pending / 'candidate.py')},
        'verification': {'stage': name, 'receipt': str(receipt), 'sha256': sha256(receipt)},
        'fixture_only': True, 'scientific_qualification': False})
    pending.rename(final)
    replay = validate_published_release(final / 'release.json')
    assert replay == verified
    assert journal.stage(name, inputs, lambda out: (_ for _ in ()).throw(RuntimeError('Unexpected duplicate execution')), resume_incomplete=True) == verified
    result = {'status': 'passed', 'fixture_only': True, 'scientific_qualification': False,
        'api_calls': 0, 'actual_docker_executions': 2, 'image': image, 'execution_limits': limits,
        'comparison': verified['comparison'], 'candidate_sha256': sha256(source),
        'published_candidate_sha256': sha256(final / 'candidate.py'), 'atomic_rename_and_resume_verified': True}
    write_json(root / 'summary.json', result)
    print(result)


if __name__ == '__main__':
    main()
