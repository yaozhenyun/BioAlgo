import json

import pandas as pd
import pytest

from bioalgo.benchmark_focal import POLICY, SCALES, annotate_focal_events, focal_recovery, summarize_focal
from bioalgo.datasets import BENCH_COMMIT
from bioalgo.util import sha256


def test_strict_length_boundaries_and_unknown_arm():
    events = pd.DataFrame({'Chromosome': ['1', '1', '1', 'missing'],
                          'Start': [0, 4_000_000, 10_000_000, 0],
                          'End': [2_999_999, 7_000_000, 12_500_000, 100]})
    annotated = annotate_focal_events(events, {'1': {'cen': 10_000_000, 'len': 20_000_000}})
    assert annotated.Focal_Type1.tolist() == [True, False, True, True]
    assert annotated.Focal_Type2[:3].tolist() == [False, False, False]
    assert pd.isna(annotated.Focal_Type2.iloc[3])
    metrics = focal_recovery(annotated, [{'truth_segment': i, 'matched_prediction': 0} for i in range(4)])
    assert metrics['all_events']['event_recall'] == 1
    assert metrics['focal_type2']['status'] == 'partial'
    assert metrics['focal_type2']['event_recall'] is None


def test_each_event_counts_once_regardless_of_length_or_number_of_matches():
    events = annotate_focal_events(pd.DataFrame({'Chromosome': ['1', '1'], 'Start': [0, 1000], 'End': [10, 100_000]}),
                                  {'1': {'cen': 1_000_000, 'len': 2_000_000}})
    metrics = focal_recovery(events, [{'truth_segment': 0, 'matched_prediction': 0},
                                      {'truth_segment': 1, 'matched_prediction': None}])
    assert metrics['all_events']['event_recall'] == .5
    assert metrics['focal_type1']['event_recall'] == .5
    with pytest.raises(ValueError, match='denominator'):
        focal_recovery(events, [{'truth_segment': 1, 'matched_prediction': 0}])


def prepare(tmp_path, counts):
    datasets = []
    for i, (n, a, b) in enumerate(counts):
        ds = f'd{i}'
        report = {'task': 'segmentation_accuracy', 'upstream_commit': BENCH_COMMIT,
                  'truth': {'dataset_id': ds, 'patient_id': ds, 'sha256': str(i) * 64},
                  'focal_event_recovery': {'policy': POLICY, 'definition_version': '1.0', 'methods': {
                      m: {s: {'truth_events': n, 'recovered_events': k, 'unknown_classification_events': 0,
                              'event_recall': k / n if n else None} for s in SCALES}
                      for m, k in [('A', a), ('B', b)]}}}
        path = tmp_path / f'{ds}.json'
        path.write_text(json.dumps(report))
        datasets.append({'dataset_id': ds, 'path': path.name, 'sha256': sha256(path)})
    spec = tmp_path / 'spec.json'
    spec.write_text(json.dumps({'schema_version': '1.0', 'methods': ['A', 'B'],
                               'comparison_protocol': 'Engineering fixtures only', 'datasets': datasets}))
    return spec


def test_event_count_weighting_is_not_equal_dataset_averaging(tmp_path):
    spec = prepare(tmp_path, [(1, 1, 0), (9, 0, 9)])
    result = summarize_focal(spec, tmp_path / 'out')
    assert result['status'] == 'completed'
    assert result['metrics'][0]['event_count_weighted_recall'] == .1
    assert result['metrics'][3]['event_count_weighted_recall'] == .9


def test_zero_event_sample_contributes_no_pseudo_performance(tmp_path):
    spec = prepare(tmp_path, [(0, 0, 0)])
    result = summarize_focal(spec, tmp_path / 'out')
    assert result['status'] == 'partial'
    assert all(v['event_count_weighted_recall'] is None for v in result['metrics'])


def modify_report(spec, index, edit):
    data = json.loads(spec.read_text())
    path = spec.parent / data['datasets'][index]['path']
    report = json.loads(path.read_text())
    edit(report)
    path.write_text(json.dumps(report))
    data['datasets'][index]['sha256'] = sha256(path)
    spec.write_text(json.dumps(data))


def test_missing_method_excludes_entire_dataset_not_just_that_method(tmp_path):
    spec = prepare(tmp_path, [(1, 1, 0), (9, 0, 9)])
    modify_report(spec, 1, lambda r: r['focal_event_recovery']['methods'].pop('B'))
    result = summarize_focal(spec, tmp_path / 'out')
    assert result['status'] == 'partial' and result['included_datasets'] == ['d0']
    assert all(v['truth_events'] == 1 for v in result['metrics'])


def test_legacy_bin_only_report_cannot_supply_event_recall(tmp_path):
    spec = prepare(tmp_path, [(1, 1, 0)])
    modify_report(spec, 0, lambda r: r.pop('focal_event_recovery'))
    assert summarize_focal(spec, tmp_path / 'out')['status'] == 'blocked'


def test_same_dna_reference_cannot_be_double_counted(tmp_path):
    spec = prepare(tmp_path, [(1, 1, 0), (1, 0, 1)])
    modify_report(spec, 1, lambda r: r['truth'].update(patient_id='d0', sha256='0' * 64))
    with pytest.raises(ValueError, match='repeated DNA'):
        summarize_focal(spec, tmp_path / 'out')


@pytest.mark.parametrize('field,value', [('truth_events', 1.5), ('recovered_events', 2), ('event_recall', .2)])
def test_invalid_counts_and_ratios_rejected(tmp_path, field, value):
    spec = prepare(tmp_path, [(1, 1, 0)])
    modify_report(spec, 0, lambda r: r['focal_event_recovery']['methods']['A']['all_events'].update({field: value}))
    with pytest.raises(ValueError):
        summarize_focal(spec, tmp_path / 'out')


def test_cli_missing_report_is_nonzero(tmp_path, capsys):
    from bioalgo.cli import main
    spec = prepare(tmp_path, [(1, 1, 0)])
    data = json.loads(spec.read_text())
    data['datasets'] = [{'dataset_id': 'd0', 'unavailable_reason': 'No actual segment calls'}]
    spec.write_text(json.dumps(data))
    assert main(['benchmark', 'focal-summary', '--spec', str(spec), '--output', str(tmp_path / 'out')]) == 2
    assert json.loads(capsys.readouterr().out)['status'] == 'blocked'


def test_focal_subset_cannot_contain_more_events_than_all_events(tmp_path):
    spec = prepare(tmp_path, [(1, 1, 0)])
    modify_report(spec, 0, lambda r: r['focal_event_recovery']['methods']['A']['focal_type1'].update(
        truth_events=2, recovered_events=1, event_recall=.5))
    with pytest.raises(ValueError, match='subsets exceed'):
        summarize_focal(spec, tmp_path / 'out')
