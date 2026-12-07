import json
from pathlib import Path

import pytest

from bioalgo.benchmark_suite import run_suite
from bioalgo.real_benchmark import file_hash

ROOT = Path(__file__).resolve().parents[1]


def spec(tmp_path, unavailable=True):
    events = tmp_path / 'events.tsv'
    events.write_text('Unit\tChromosome\tStart\tEnd\n')
    manifest = tmp_path / 'segments.json'
    manifest.write_text(json.dumps({'segments': events.name, 'sha256': file_hash(events),
        'dataset_id': 'fixture', 'patient_id': 'fixture', 'genome_build': 'GRCh38',
        'analysis_unit': 'section', 'eligible_units': ['s'], 'event_definition': 'Fixture, zero calls',
        'interval_convention': '0-based-half-open', 'segment_kind': 'called_cna_events'}))
    entries = [{'id': 'resolution', 'task': 'cna_resolution', 'inputs': {'Fixture': manifest.name}}]
    if unavailable:
        entries.insert(0, {'id': 'missing-dna', 'task': 'cna_profile', 'unavailable_reason': 'DNA truth not acquired'})
    path = tmp_path / 'suite.json'
    path.write_text(json.dumps({'schema_version': '1.0', 'required_tasks': [x['task'] for x in entries], 'evaluations': entries}))
    return path


def test_blocked_accuracy_does_not_prevent_descriptive_task_or_become_pass(tmp_path):
    result = run_suite(ROOT, spec(tmp_path), tmp_path / 'out')
    assert result['status'] == 'partial'
    assert result['counts'] == {'blocked': 1, 'completed': 1}
    assert result['overall_accuracy_score'] is None
    assert result['evaluations'][0]['adapter_invoked'] is False
    report = tmp_path / 'out' / result['evaluations'][1]['result']
    assert file_hash(report) == result['evaluations'][1]['result_sha256']


def test_suite_cli_partial_is_nonzero(tmp_path, capsys):
    from bioalgo.cli import main
    assert main(['--project', str(ROOT), 'benchmark', 'suite', '--spec', str(spec(tmp_path)), '--output', str(tmp_path / 'out')]) == 2
    assert json.loads(capsys.readouterr().out)['status'] == 'partial'


def test_required_task_cannot_disappear_silently(tmp_path):
    path = spec(tmp_path, unavailable=False)
    meta = json.loads(path.read_text())
    meta['required_tasks'].append('tumor_normal')
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='Every required task'):
        run_suite(ROOT, path, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_corrupt_input_fails_one_task_without_success_claim(tmp_path):
    path = spec(tmp_path, unavailable=False)
    (tmp_path / 'events.tsv').write_text('corrupt')
    result = run_suite(ROOT, path, tmp_path / 'out')
    assert result['status'] == 'failed'
    assert result['counts'] == {'failed': 1}
    assert 'hash mismatch' in result['evaluations'][0]['reason']
