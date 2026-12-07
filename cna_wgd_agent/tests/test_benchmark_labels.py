"""Label alignment fixtures; not evidence of biological benchmark accuracy."""
import json
from pathlib import Path

import pytest

from bioalgo.benchmark_labels import evaluate_labels
from bioalgo.real_benchmark import file_hash

ROOT = Path(__file__).resolve().parents[1]


def fixtures(tmp_path, task):
    labels = ['0', '0', '0', '1', '1', '1'] if task == 'tumor_normal' else ['a', 'a', 'b', 'b', 'c', 'c']
    gt = tmp_path / 'gt.tsv'
    gt.write_text('Barcodes\tLabel\n' + ''.join(f's{i}\t{v}\n' for i, v in enumerate(labels)))
    coord = tmp_path / 'coords.tsv'
    coord.write_text('Barcodes\tx\ty\n' + ''.join(f's{i}\t{i}\t0\n' for i in range(6)))
    truth = {'labels': gt.name, 'sha256': file_hash(gt), 'dataset_id': 'fixture',
             'patient_id': 'fixture-patient', 'task': task, 'truth_kind': 'independent_clone_annotation' if task != 'tumor_normal' else 'independent_pathology',
             'pairing_source': 'Engineering fixture, no biological claim', 'coordinates': coord.name,
             'coordinates_sha256': file_hash(coord), 'coordinate_units': 'array_indices'}
    tm = tmp_path / 'truth.json'
    tm.write_text(json.dumps(truth))
    pred = tmp_path / 'pred.tsv'
    pred.write_text('Barcodes\tLabel\n' + ''.join(f's{i}\t{v}\n' for i, v in enumerate(labels[:5])))
    metadata = {'labels': pred.name, 'sha256': file_hash(pred), 'dataset_id': 'fixture',
                'patient_id': 'fixture-patient', 'task': task, 'calibration_ids': ['s0']}
    pm = tmp_path / 'pred.json'
    pm.write_text(json.dumps(metadata))
    return tm, pm


@pytest.mark.parametrize('task', ['tumor_normal', 'subclone_detection_in_slice', 'subclone_detection_organ'])
def test_alignment_preserves_abstention_denominator_and_excludes_calibration(tmp_path, task):
    truth, prediction = fixtures(tmp_path, task)
    result = evaluate_labels(ROOT, {'Fixture': prediction}, truth, tmp_path / 'output', task=task)
    assert result['n_truth'] == 6
    assert result['n_eligible'] == 5
    assert result['n_called']['Fixture'] == 4
    assert result['call_rate']['Fixture'] == pytest.approx(.8)
    assert result['n_shared_called'] == 4
    if task == 'tumor_normal':
        assert result['metrics'][0]['Accuracy'] == pytest.approx(1)
        assert result['metrics'][0]['Call_Rate'] == pytest.approx(.8)
    else:
        assert result['metrics']['ARI']['Fixture_Preds'] == pytest.approx(1)


def test_calibration_labels_not_accepted_as_truth(tmp_path):
    truth, prediction = fixtures(tmp_path, 'tumor_normal')
    meta = json.loads(truth.read_text())
    meta['truth_kind'] = 'marker_SPACET_calibration'
    truth.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='independent labels'):
        evaluate_labels(ROOT, {'Fixture': prediction}, truth, tmp_path / 'output', task='tumor_normal')


def test_organ_pathology_is_explicit_soft_concordance_not_clone_truth(tmp_path):
    truth, prediction = fixtures(tmp_path, 'subclone_detection_organ')
    meta = json.loads(truth.read_text())
    meta.update(truth_kind='pathology_grade_soft_reference', reference_role='pathology_grade_concordance',
                grading_system='Fixture categorical grades', annotation_provenance='Fixture pathologist consensus')
    truth.write_text(json.dumps(meta))
    result = evaluate_labels(ROOT, {'Fixture': prediction}, truth, tmp_path / 'output', task='subclone_detection_organ')
    assert result['reference_role'] == 'pathology_grade_concordance'
    assert result['metrics']['ARI']['Fixture_Preds'] == pytest.approx(1)
    assert result['call_rate']['Fixture'] == pytest.approx(.8)
    assert 'not validated clone identities' in result['scope']
    assert any('soft reference' in s for s in result['limitations'])


@pytest.mark.parametrize('task', ['tumor_normal', 'subclone_detection_in_slice'])
def test_soft_grades_cannot_be_used_as_tumor_or_in_slice_clone_truth(tmp_path, task):
    truth, prediction = fixtures(tmp_path, task)
    meta = json.loads(truth.read_text())
    meta['truth_kind'] = 'pathology_grade_soft_reference'
    truth.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='soft references only'):
        evaluate_labels(ROOT, {'Fixture': prediction}, truth, tmp_path / 'output', task=task)


def test_soft_grades_require_their_annotation_definition(tmp_path):
    truth, prediction = fixtures(tmp_path, 'subclone_detection_organ')
    meta = json.loads(truth.read_text())
    meta.update(truth_kind='pathology_grade_soft_reference', reference_role='pathology_grade_concordance')
    truth.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='grading system'):
        evaluate_labels(ROOT, {'Fixture': prediction}, truth, tmp_path / 'output', task='subclone_detection_organ')


def test_registered_but_unlabeled_spots_are_not_scored_as_wrong(tmp_path):
    truth, prediction = fixtures(tmp_path, 'tumor_normal')
    coordinates = tmp_path / 'coords.tsv'
    coordinates.write_text(coordinates.read_text() + 'unlabeled\t20\t0\n')
    tm = json.loads(truth.read_text())
    tm['coordinates_sha256'] = file_hash(coordinates)
    truth.write_text(json.dumps(tm))
    table = tmp_path / 'pred.tsv'
    table.write_text(table.read_text() + 'unlabeled\t1\n')
    pm = json.loads(prediction.read_text())
    pm['sha256'] = file_hash(table)
    prediction.write_text(json.dumps(pm))
    result = evaluate_labels(ROOT, {'Fixture': prediction}, truth, tmp_path / 'out', task='tumor_normal')
    assert result['n_eligible'] == 5 and result['n_called']['Fixture'] == 4
    assert result['n_predictions_without_truth']['Fixture'] == 1
    assert result['call_rate']['Fixture'] == pytest.approx(.8)


def test_registered_dna_requires_registration_provenance(tmp_path):
    truth, prediction = fixtures(tmp_path, 'subclone_detection_in_slice')
    meta = json.loads(truth.read_text())
    meta['truth_kind'] = 'registered_spatial_dna'
    truth.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='documented registration'):
        evaluate_labels(ROOT, {'Fixture': prediction}, truth, tmp_path / 'output', task='subclone_detection_in_slice')


@pytest.mark.parametrize('task', ['tumor_normal', 'subclone_detection_in_slice'])
def test_spatial_metrics_reject_unverified_coordinate_units(tmp_path, task):
    truth, prediction = fixtures(tmp_path, task)
    meta = json.loads(truth.read_text())
    meta['coordinate_units'] = 'original_registered_coordinate_units'
    truth.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='verified coordinate units'):
        evaluate_labels(ROOT, {'Fixture': prediction}, truth, tmp_path / 'output', task=task)
    assert not (tmp_path / 'output').exists()


@pytest.mark.parametrize('units', ['micrometers', 'pixels'])
def test_physical_coordinates_require_explicit_distance_threshold(tmp_path, units):
    truth, prediction = fixtures(tmp_path, 'subclone_detection_in_slice')
    meta = json.loads(truth.read_text())
    meta['coordinate_units'] = units
    truth.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='Explicit spatial threshold'):
        evaluate_labels(ROOT, {'Fixture': prediction}, truth, tmp_path / 'output', task='subclone_detection_in_slice')
    result = evaluate_labels(ROOT, {'Fixture': prediction}, truth, tmp_path / 'output',
                             task='subclone_detection_in_slice', spatial_threshold=2.1)
    assert result['coordinate_units'] == units
