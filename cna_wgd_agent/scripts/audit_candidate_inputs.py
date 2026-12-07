"""Exercise candidate input semantics inside Docker, without truth or model calls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from bioalgo.execution import EnvironmentRegistry, JobRunner
from bioalgo.util import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = args.candidate.resolve(strict=True)
    with np.load(args.input, allow_pickle=False) as data:
        original = {k: data[k] for k in data.files}
    write_json(output / 'manifest.json', {'candidate_sha256': sha256(source),
        'input_sha256': sha256(args.input), 'script_sha256': sha256(Path(__file__)),
        'tests': ['zero-depth rows abstain', 'genomic column permutation equivariance',
                  'masked-count invariance', 'masked entries uncallable', 'all-zero input abstention'],
        'truth_used': False})
    runner = JobRunner(output / 'jobs', EnvironmentRegistry(root / 'configs/environments.json'))
    prefix = hashlib.sha256(str(output).encode()).hexdigest()[:8]

    def execute(name, arrays):
        workspace = output / name
        workspace.mkdir()
        shutil.copyfile(source, workspace / 'candidate.py')
        np.savez_compressed(workspace / 'input.npz', **arrays)
        job = runner.submit_job('candidate-numpy', workspace, 'candidate.py',
            args=['--input', '{workspace}/input.npz', '--output', '{output}/predictions.npz'],
            expected_artifacts=['predictions.npz'], job_id=f'edge-{prefix}-{name}', timeout=120)
        job = runner.wait(job['id'], timeout=135)
        if job['status'] != 'completed':
            return None
        with np.load(Path(job['output_dir']) / 'predictions.npz', allow_pickle=False) as data:
            return {k: data[k] for k in ['relative_cna', 'callable_mask']}

    base = execute('original', original)
    zero = {k: v.copy() for k, v in original.items()}
    zero['counts'][0, :] = 0
    z = execute('zero', zero)
    permutation = np.random.default_rng(1729).permutation(original['counts'].shape[1])
    inverse = np.argsort(permutation)
    permuted = {k: v.copy() for k, v in original.items()}
    for key in ['counts', 'count_mask']:
        permuted[key] = permuted[key][:, permutation]
    for key in ['chromosomes', 'starts', 'ends', 'gene_ids']:
        permuted[key] = permuted[key][permutation]
    p = execute('permuted', permuted)
    masked = {k: v.copy() for k, v in original.items()}
    masked['count_mask'][:, ::7] = False
    masked['counts'][:, ::7] = 0
    m0 = execute('masked-zero', masked)
    masked['counts'][:, ::7] = 1000000
    m1 = execute('masked-large', masked)
    allzero = {k: v.copy() for k, v in original.items()}
    allzero['counts'][:] = 0
    az = execute('allzero', allzero)
    masked_equal = False
    masked_uncallable = False
    if m0 is not None and m1 is not None:
        common_mask = m0['callable_mask'].astype(bool) & m1['callable_mask'].astype(bool)
        masked_equal = bool(np.array_equal(m0['callable_mask'], m1['callable_mask']) and
                            np.allclose(m0['relative_cna'][common_mask], m1['relative_cna'][common_mask], atol=1e-6, rtol=0))
        masked_uncallable = bool(not m0['callable_mask'][:, ::7].any() and not m1['callable_mask'][:, ::7].any())
    equal = False
    difference = None
    if base is not None and p is not None:
        common = base['callable_mask'].astype(bool) & p['callable_mask'][:, inverse].astype(bool)
        difference = float(np.max(np.abs(base['relative_cna'][common] - p['relative_cna'][:, inverse][common]))) if common.any() else None
        equal = bool(np.array_equal(base['callable_mask'], p['callable_mask'][:, inverse]) and
                     difference is not None and difference < 1e-6)
    result = {'zero_depth_abstention': bool(z is not None and not z['callable_mask'][0].any()),
              'gene_permutation_equivariance': equal, 'max_common_prediction_difference': difference,
              'masked_count_invariance': masked_equal, 'masked_entries_uncallable': masked_uncallable,
              'all_zero_input_abstention': bool(az is not None and not az['callable_mask'].any()),
              'execution_failures': sum(x is None for x in [base, z, p, m0, m1, az])}
    write_json(output / 'result.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
