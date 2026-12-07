import json
from pathlib import Path

import pytest

from bioalgo.benchmark_resolution import evaluate_resolution
from bioalgo.real_benchmark import file_hash

ROOT = Path(__file__).resolve().parents[1]


def manifest(folder, rows):
    folder.mkdir()
    table = folder / 'events.tsv'
    table.write_text('Unit\tChromosome\tStart\tEnd\n' + rows)
    meta = {'segments': table.name, 'sha256': file_hash(table), 'dataset_id': 'fixture',
        'patient_id': 'fixture', 'genome_build': 'GRCh38', 'analysis_unit': 'section',
        'event_definition': 'Frozen fixture calls; no biological claim', 'eligible_units': ['s1', 's2'],
        'interval_convention': '0-based-half-open', 'segment_kind': 'called_cna_events'}
    path = folder / 'segments.json'
    path.write_text(json.dumps(meta))
    return path


def test_resolution_retains_zero_event_units_and_never_scores_accuracy(tmp_path):
    pred = manifest(tmp_path / 'pred', 's1\t1\t0\t20000\ns1\t1\t30000\t70000\n')
    result = evaluate_resolution(ROOT, {'Fixture': pred}, tmp_path / 'out')
    assert result['methods']['Fixture']['median_event_length_bp'] == 30000
    assert result['methods']['Fixture']['n_eligible_units'] == 2
    assert result['methods']['Fixture']['n_units_with_events'] == 1
    assert result['accuracy_score'] is None and result['ranking'] is None
    assert (tmp_path / 'out/resolution.png').stat().st_size > 0


def test_overlap_rejected_in_same_unit_after_chr_normalization(tmp_path):
    pred = manifest(tmp_path / 'pred', 's1\tchr1\t0\t20000\ns1\t1\t10000\t30000\n')
    with pytest.raises(ValueError, match='Overlapping'):
        evaluate_resolution(ROOT, {'Fixture': pred}, tmp_path / 'out')


def test_empty_calls_are_valid_descriptive_output(tmp_path):
    pred = manifest(tmp_path / 'pred', '')
    result = evaluate_resolution(ROOT, {'Fixture': pred}, tmp_path / 'out')
    assert result['methods']['Fixture']['n_events'] == 0
    assert result['methods']['Fixture']['median_event_length_bp'] is None
    assert result['plot'] is None


def test_methods_must_share_evaluation_units(tmp_path):
    first = manifest(tmp_path / 'first', '')
    second = manifest(tmp_path / 'second', '')
    meta = json.loads(second.read_text())
    meta['eligible_units'] = ['s1']
    second.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='same sample'):
        evaluate_resolution(ROOT, {'First': first, 'Second': second}, tmp_path / 'out')
