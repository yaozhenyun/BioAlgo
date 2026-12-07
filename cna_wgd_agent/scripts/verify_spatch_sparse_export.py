"""Verify portable input inside Docker against the full canonical gene totals."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from bioalgo.execution import EnvironmentRegistry, EnvironmentSpec, JobRunner
from bioalgo.sparse_inputs import export_sparse_candidate_inputs
from bioalgo.util import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--verification', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--image', required=True)
    args = parser.parse_args()
    verification = json.loads(args.verification.read_text())
    if verification['status'] != 'completed' or verification['manifest_sha256'] != sha256(args.observation):
        raise ValueError('Canonical observation verification mismatch')
    totals_path = args.verification.parent / 'gene_totals.npy'
    if sha256(totals_path) != verification['gene_totals_sha256']:
        raise ValueError('Canonical totals changed')
    image = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', args.image], text=True).strip()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / 'workspace'
    target = export_sparse_candidate_inputs(args.observation, workspace)
    probe = Path(__file__).with_name('sparse_input_probe.py')
    shutil.copyfile(probe, workspace / 'probe.py')
    print(json.dumps({'status': 'exported', 'input': str(target), 'input_sha256': sha256(target)}), flush=True)
    registry = EnvironmentRegistry(output / 'environments.json')
    registry.register(EnvironmentSpec(id='sparse-probe', kind='docker', image=image))
    runner = JobRunner(output / 'jobs', registry)
    job = runner.submit_job('sparse-probe', workspace, 'probe.py',
        args=['--input', '{workspace}/input.json', '--output', '{output}'],
        expected_artifacts=['gene_totals.npy', 'counts_summary.json'], job_id='sparse-input-probe',
        timeout=600, measure_resources=True)
    job = runner.wait(job['id'], timeout=615)
    result = {'status': job['status'], 'job': job, 'input_sha256': sha256(target),
        'source_verification_sha256': sha256(args.verification), 'probe_sha256': sha256(probe),
        'observation_manifest_sha256': sha256(args.observation), 'image': image,
        'scope': 'Docker input transport and full-count conservation; not a CNA method or accuracy score'}
    if job['status'] == 'completed':
        produced = Path(job['output_dir'])
        if not np.array_equal(np.load(totals_path, allow_pickle=False), np.load(produced / 'gene_totals.npy', allow_pickle=False)):
            raise ValueError('Container-exported gene totals differ from canonical observations')
        actual = json.loads((produced / 'counts_summary.json').read_text())
        for key in ('shape', 'nnz', 'zero_count_rows', 'total_counts'):
            if actual[key] != verification[key]:
                raise ValueError('Container summary mismatch: ' + key)
        result.update(per_gene_conservation=True, **{k: actual[k] for k in ('shape', 'nnz', 'zero_count_rows', 'total_counts')})
    write_json(output / 'result.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'job'}), flush=True)
    return 0 if result['status'] == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
