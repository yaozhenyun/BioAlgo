#!/usr/bin/env python3
"""Actual Docker bridge check using a declared engineering reference, no model."""
import argparse
from pathlib import Path

from bioalgo.contracts import CandidateSpec
from bioalgo.execution import EnvironmentRegistry, JobRunner
from bioalgo.live import _run_candidate
from bioalgo.orchestrator import snapshot_code
from bioalgo.real_execution import freeze_protocol, run_real_panel
from bioalgo.simulation import generate_world
from bioalgo.util import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    snapshot_code(root, output)
    source = root / 'algorithms/streaming_rna_reference_v1/candidate.py'
    candidate = CandidateSpec(id='StreamingFixture', name='Explicit engineering bridge verification',
        task_id='bridge-check', origin='build_time_reference',
        design='Existing unchanged engineering reference; not model generated or a published caller',
        code_artifact=str(source), code_sha256=sha256(source), environment_id='candidate-numpy',
        information_tier='rna_supplied_reference', supported_outputs=['relative_cna'],
        io_contract='bioalgo_csr_v1', observation_conversion='npz_to_csr').model_dump(mode='json')
    write_json(output / 'candidate.json', candidate)
    frozen = freeze_protocol(root, root / 'configs/real_benchmark_spatch_qc100.json')
    write_json(output / 'real_protocol.json', frozen)
    world = generate_world(output / 'simulation', 41, 'transcriptional', split='development', n_spots=48, n_genes=120)
    runner = JobRunner(output / 'jobs', EnvironmentRegistry(root / 'configs/environments.json'))
    pred, metrics, failure = _run_candidate(runner, 'candidate-numpy', candidate, world,
        output / 'simulation_result', 'simulation-csr', 120)
    if failure or not metrics['E1']['n_callable']:
        write_json(output / 'result.json', {'status': 'failed', 'failure': failure, 'metrics': metrics, 'api_calls': 0})
        raise RuntimeError(failure or 'No callable simulated predictions')
    write_json(output / 'simulation_result/result.json', {'prediction': pred, 'metrics': metrics})
    real = run_real_panel(root, frozen, [candidate], output / 'real_benchmark')
    result = {'status': 'verified' if real['completed_pairs'] == real['planned_pairs'] == 1 else 'failed',
        'scope': 'Actual Docker input/output integration using an unchanged build-time reference; no live model validation',
        'api_calls': 0, 'candidate_sha256': candidate['code_sha256'], 'io_contract': candidate['io_contract'],
        'simulation_called_entries': metrics['E1']['n_callable'], 'simulation_eligible_entries': metrics['E1']['n_eligible'],
        'real_completed_pairs': real['completed_pairs'], 'real_planned_pairs': real['planned_pairs'],
        'real_benchmark_status': real['status'], 'real_result_sha256': sha256(output / 'real_benchmark/result.json')}
    write_json(output / 'result.json', result)
    print(result, flush=True)
    if result['status'] != 'verified':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
