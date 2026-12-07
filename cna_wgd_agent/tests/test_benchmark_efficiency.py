import json
from pathlib import Path

import pytest

from bioalgo.benchmark_efficiency import evaluate_efficiency
from bioalgo.real_benchmark import file_hash

ROOT = Path(__file__).resolve().parents[1]


def measurement(folder, status='completed', exit_code=0):
    folder.mkdir()
    perf = folder / 'run.perf'
    perf.write_text('Elapsed (wall clock) time (h:mm:ss or m:ss): 1:02.50\n'
                    'Maximum resident set size (kbytes): 1048576\n'
                    f'Percent of CPU this job got: 100%\nExit status: {exit_code}\n')
    meta = {'perf': perf.name, 'sha256': file_hash(perf), 'dataset_id': 'fixture',
        'input_sha256': 'fixture-input', 'hardware': {'cpu': 'fixture', 'threads': 1},
        'execution_environment': 'fixture-only', 'measurement_scope': 'fit_and_predict',
        'measurement_tool': 'GNU time -v', 'memory_scope': 'algorithm_process_tree', 'status': status}
    path = folder / 'measurement.json'
    path.write_text(json.dumps(meta))
    return path


def test_success_and_timeout_are_separate(tmp_path):
    good = measurement(tmp_path / 'good')
    timeout = measurement(tmp_path / 'timeout', 'timed_out', 137)
    result = evaluate_efficiency(ROOT, {'Good': good, 'Timeout': timeout}, tmp_path / 'out')
    assert result['measurements'][0]['runtime_sec'] == 62.5
    assert result['measurements'][0]['memory_gib_unrounded'] == 1
    assert result['measurements'][1]['eligible_for_comparison'] is False
    assert (tmp_path / 'out/efficiency.png').is_file()


def test_all_failed_runs_still_reported_without_success_plot(tmp_path):
    fail = measurement(tmp_path / 'fail', 'failed', 1)
    result = evaluate_efficiency(ROOT, {'Failed': fail}, tmp_path / 'out')
    assert result['plot'] is None
    assert len(result['measurements']) == 1


def test_docker_client_memory_is_not_algorithm_memory(tmp_path):
    path = measurement(tmp_path / 'bad')
    meta = json.loads(path.read_text())
    meta['memory_scope'] = 'docker_cli'
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='Docker client'):
        evaluate_efficiency(ROOT, {'Bad': path}, tmp_path / 'out')


def test_different_hardware_rejected(tmp_path):
    first, second = measurement(tmp_path / 'one'), measurement(tmp_path / 'two')
    meta = json.loads(second.read_text())
    meta['hardware']['threads'] = 2
    second.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='identical inputs'):
        evaluate_efficiency(ROOT, {'One': first, 'Two': second}, tmp_path / 'out')
