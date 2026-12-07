import json
from pathlib import Path

import pandas as pd
import pytest

from bioalgo.benchmark_segmentation import _validate, score_segments, evaluate_segmentation
from bioalgo.real_benchmark import file_hash

ROOT = Path(__file__).resolve().parents[1]


def frame(intervals):
    return _validate(pd.DataFrame([['1', a, b] for a, b in intervals], columns=['Chromosome', 'Start', 'End']))


def test_half_reciprocal_overlap_is_inclusive_and_boundary_formula_has_factor_two():
    metric, rows, _ = score_segments(frame([(100, 200)]), frame([(150, 250)]), frame([(0, 300)]))
    assert metric['matching_rate'] == 1
    assert metric['mean_boundary_error'] == .5
    assert metric['altered_region_iou'] == pytest.approx(1 / 3)
    assert rows[0]['eligible_prediction_count'] == 1


def test_fragmentation_can_have_perfect_region_iou_but_no_recovered_segment():
    metric, _, _ = score_segments(frame([(100, 200)]), frame([(i, i + 20) for i in range(100, 200, 20)]), frame([(0, 300)]))
    assert metric['altered_region_iou'] == 1
    assert metric['matching_rate'] == 0
    assert metric['mean_boundary_error'] is None


def test_prediction_reuse_and_unmatched_truth_denominator_are_preserved():
    metric, _, _ = score_segments(frame([(0, 100), (100, 200), (300, 400)]), frame([(0, 200)]), frame([(0, 500)]))
    assert metric['n_matched_truth_events'] == 2
    assert metric['matching_rate'] == pytest.approx(2 / 3)
    assert metric['mean_boundary_error'] == .5


def test_dna_coverage_does_not_clip_segments_to_create_false_matches():
    metric, _, _ = score_segments(frame([(100, 200)]), frame([(100, 400)]), frame([(0, 300)]))
    assert metric['predicted_bp_outside_dna_coverage'] == 100
    assert metric['altered_region_iou'] == .5
    assert metric['matching_rate'] == 0


def test_empty_truth_and_prediction_do_not_become_perfect_accuracy():
    metric, _, _ = score_segments(frame([]), frame([]), frame([(0, 300)]))
    assert metric['matching_rate'] is None
    assert metric['mean_boundary_error'] is None
    assert metric['altered_region_iou'] is None


def test_multiple_eligible_pairs_preserved_with_deterministic_choice():
    metric, rows, pairs = score_segments(frame([(100, 200)]), frame([(150, 200), (100, 150)]), frame([(0, 300)]))
    assert metric['matching_rate'] == 1
    assert metric['mean_boundary_error'] == .25
    assert rows[0]['eligible_prediction_count'] == 2
    assert rows[0]['matched_prediction'] == 0
    assert len(pairs) == 2 and sum(pair['selected'] for pair in pairs) == 1


def fixtures(tmp_path, intervals):
    vcf = tmp_path / 'truth.vcf'
    vcf.write_text('##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
                  '1\t1\t.\tN\t<CNV>\t.\tPASS\tEND=100;TCN_EM=2;LCN_EM=1\n'
                  '1\t101\t.\tN\t<CNV>\t.\tPASS\tEND=200;TCN_EM=3;LCN_EM=1\n'
                  '1\t201\t.\tN\t<CNV>\t.\tPASS\tEND=300;TCN_EM=2;LCN_EM=1\n')
    truth = tmp_path / 'truth.json'
    truth.write_text(json.dumps({'kind': 'matched_bulk_dna', 'genome_build': 'GRCh38',
        'dataset_id': 'fixture', 'patient_id': 'fixture', 'pairing_source': 'Engineering fixture only',
        'interval_convention': '1-based-inclusive', 'facets_vcf': vcf.name, 'sha256': file_hash(vcf)}))
    pred = tmp_path / 'segments.tsv'
    pred.write_text('Unit\tChromosome\tStart\tEnd\n' + ''.join(f'fixture\t1\t{a}\t{b}\n' for a, b in intervals))
    manifest = tmp_path / 'pred.json'
    manifest.write_text(json.dumps({'segments': pred.name, 'sha256': file_hash(pred),
        'dataset_id': 'fixture', 'patient_id': 'fixture', 'genome_build': 'GRCh38',
        'interval_convention': '0-based-half-open', 'segment_kind': 'called_cna_events',
        'event_definition': 'Engineering fixture only', 'analysis_unit': 'section', 'eligible_units': ['fixture']}))
    return truth, manifest


def test_facets_one_based_conversion_exact_match_and_ranking_integration(tmp_path):
    from bioalgo.benchmark_ranking import rank_benchmark
    truth, pred = fixtures(tmp_path, [(100, 200)])
    result = evaluate_segmentation(ROOT, {'A': pred, 'B': pred}, truth, tmp_path / 'report')
    assert result['metrics']['A']['mean_boundary_error'] == 0
    assert result['metrics']['A']['truth_altered_bp'] == 100
    assert result['focal_event_recovery']['methods']['A']['focal_type1']['event_recall'] == 1
    assert result['focal_event_recovery']['methods']['A']['focal_type2']['truth_events'] == 1
    report = tmp_path / 'report/result.json'
    spec = tmp_path / 'ranking.json'
    spec.write_text(json.dumps({'schema_version': '1.0', 'methods': ['A', 'B'], 'comparison_protocol': 'Fixture only',
        'groups': [{'id': 'segments', 'metrics': [{'task': 'segmentation_accuracy', 'metric': m} for m in ['matching_rate', 'mean_boundary_error']],
            'datasets': [{'dataset_id': 'fixture', 'study_id': 'fixture',
                'reports': {'segmentation_accuracy': {'path': str(report), 'sha256': file_hash(report)}}}]}]}))
    ranked = rank_benchmark(spec, tmp_path / 'rank')
    assert ranked['groups'][0]['task_scores'] == {'A': .5, 'B': .5}
    from bioalgo.benchmark_focal import summarize_focal
    focal_spec = tmp_path / 'focal.json'
    focal_spec.write_text(json.dumps({'schema_version': '1.0', 'methods': ['A', 'B'],
        'comparison_protocol': 'Fixture only, segmentation report to event summary',
        'datasets': [{'dataset_id': 'fixture', 'path': str(report), 'sha256': file_hash(report)}]}))
    focal = summarize_focal(focal_spec, tmp_path / 'focal-summary')
    assert focal['status'] == 'completed'
    assert all(v['event_count_weighted_recall'] == 1 for v in focal['metrics'])


def test_no_calls_remains_zero_recovery_with_undefined_error(tmp_path):
    truth, pred = fixtures(tmp_path, [])
    result = evaluate_segmentation(ROOT, {'A': pred}, truth, tmp_path / 'report')
    assert result['status'] == 'partial'
    assert result['metrics']['A']['matching_rate'] == 0
    assert result['metrics']['A']['altered_region_iou'] == 0
    assert result['metrics']['A']['mean_boundary_error'] is None


def test_overlapping_prediction_events_rejected(tmp_path):
    truth, pred = fixtures(tmp_path, [(100, 200), (150, 250)])
    with pytest.raises(ValueError, match='Overlapping segments'):
        evaluate_segmentation(ROOT, {'A': pred}, truth, tmp_path / 'report')


def test_bulk_truth_cannot_be_assigned_to_spots(tmp_path):
    truth, pred = fixtures(tmp_path, [(100, 200)])
    meta = json.loads(pred.read_text())
    meta['analysis_unit'] = 'spot'
    pred.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='not spot accuracy'):
        evaluate_segmentation(ROOT, {'A': pred}, truth, tmp_path / 'report')


def test_suite_dispatches_segmentation(tmp_path):
    from bioalgo.benchmark_suite import run_suite
    truth, pred = fixtures(tmp_path, [(100, 200)])
    spec = tmp_path / 'suite.json'
    spec.write_text(json.dumps({'schema_version': '1.0', 'required_tasks': ['segmentation_accuracy'],
        'evaluations': [{'id': 'segments', 'task': 'segmentation_accuracy', 'inputs': {'A': pred.name}, 'truth': truth.name}]}))
    result = run_suite(ROOT, spec, tmp_path / 'out')
    assert result['status'] == 'completed'


@pytest.mark.parametrize('missing_field', ['LCN_EM', 'TCN_EM'])
def test_segment_truth_requires_total_but_not_minor_copy(tmp_path, missing_field):
    truth, pred = fixtures(tmp_path, [(100, 200)])
    vcf = tmp_path / 'truth.vcf'
    text = vcf.read_text().replace('LCN_EM=1', 'LCN_EM=.') if missing_field == 'LCN_EM' else vcf.read_text().replace('TCN_EM=3', 'TCN_EM=.')
    vcf.write_text(text)
    meta = json.loads(truth.read_text())
    meta['sha256'] = file_hash(vcf)
    truth.write_text(json.dumps(meta))
    if missing_field == 'TCN_EM':
        with pytest.raises(ValueError, match='impute'):
            evaluate_segmentation(ROOT, {'A': pred}, truth, tmp_path / 'out')
    else:
        result = evaluate_segmentation(ROOT, {'A': pred}, truth, tmp_path / 'out')
        assert result['metrics']['A']['matching_rate'] == 1
        assert result['metrics']['A']['mean_boundary_error'] == 0
