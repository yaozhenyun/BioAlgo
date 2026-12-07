import json
from pathlib import Path

import pytest

from bioalgo.benchmark_ranking import rank_benchmark
from bioalgo.datasets import BENCH_COMMIT
from bioalgo.real_benchmark import file_hash


def specification(tmp_path, values, *, metric='PCC', task='cna_profile', methods=None):
    methods = methods or ['A', 'B']
    datasets = []
    for i, (study, a, b) in enumerate(values):
        dataset = f'd{i}'
        report = {'status': 'completed', 'task': task, 'upstream_commit': BENCH_COMMIT,
                  'truth': {'dataset_id': dataset},
                  'metrics': [{'Method': m, 'Metric': metric, 'Value': v} for m, v in [('A', a), ('B', b)]]}
        if task == 'computational_efficiency':
            report.update(provenance={m: {'metadata': {'dataset_id': dataset}} for m in methods},
                          measurements=[{'model': m, metric: v, 'eligible_for_comparison': True} for m, v in [('A', a), ('B', b)]])
        path = tmp_path / f'{dataset}.json'
        path.write_text(json.dumps(report))
        datasets.append({'dataset_id': dataset, 'study_id': study,
                         'reports': {task: {'path': path.name, 'sha256': file_hash(path)}}})
    spec = {'schema_version': '1.0', 'methods': methods,
            'comparison_protocol': 'Engineering fixtures only; frozen identical comparison conditions',
            'groups': [{'id': 'test', 'metrics': [{'task': task, 'metric': metric}], 'datasets': datasets}]}
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    return path


def test_normal_rmse_direction_is_lower_better(tmp_path):
    path = specification(tmp_path, [('study', 0.1, 0.8)], metric='Normal_RMSE', task='normal_diploid_rmse')
    result = rank_benchmark(path, tmp_path / 'rank')
    assert result['groups'][0]['task_ranks']['A'] == 1
    assert result['groups'][0]['metrics']['normal_diploid_rmse/Normal_RMSE']['lower_is_better'] is True


def organ_specification(tmp_path, kinds):
    path = specification(tmp_path, [('study', 1, 0)] * len(kinds), task='subclone_detection_organ', metric='ARI')
    spec = json.loads(path.read_text())
    for index, kind in enumerate(kinds):
        report_path = tmp_path / f'd{index}.json'
        report = json.loads(report_path.read_text())
        report['truth']['truth_kind'] = kind
        report['metrics'] = {'ARI': {'A_Preds': 1, 'B_Preds': 0}}
        if kind == 'pathology_grade_soft_reference':
            report['reference_role'] = 'pathology_grade_concordance'
        report_path.write_text(json.dumps(report))
        spec['groups'][0]['datasets'][index]['reports']['subclone_detection_organ']['sha256'] = file_hash(report_path)
    path.write_text(json.dumps(spec))
    return path


def test_soft_pathology_ranking_discloses_concordance_role(tmp_path):
    path = organ_specification(tmp_path, ['pathology_grade_soft_reference'] * 2)
    group = rank_benchmark(path, tmp_path / 'out')['groups'][0]
    assert group['status'] == 'completed'
    assert group['reference_role'] == 'pathology_grade_concordance'
    assert group['task_scores'] == {'A': 1, 'B': 0}


def test_soft_and_independent_clone_references_cannot_share_one_rank(tmp_path):
    path = organ_specification(tmp_path, ['pathology_grade_soft_reference', 'independent_clone_annotation'])
    with pytest.raises(ValueError, match='Cannot mix pathology'):
        rank_benchmark(path, tmp_path / 'out')


def test_legacy_independent_clone_report_keeps_its_distinct_role(tmp_path):
    path = organ_specification(tmp_path, ['independent_clone_annotation'])
    result = rank_benchmark(path, tmp_path / 'out')
    assert result['groups'][0]['reference_role'] == 'independent_label_agreement'


def test_new_reference_tracks_cannot_be_collapsed_with_full_dna_accuracy(tmp_path):
    path = specification(tmp_path, [('study', 0.8, 0.1)], task='published_dna_correlation')
    spec = json.loads(path.read_text())
    spec['groups'][0]['metrics'].append({'task': 'rna_proxy_profile', 'metric': 'PCC'})
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='biologically distinct'):
        rank_benchmark(path, tmp_path / 'rank')


def test_rna_ranking_checks_profile_dataset_identity(tmp_path):
    path = specification(tmp_path, [('study', 0.8, 0.1)], task='rna_proxy_profile')
    report = json.loads((tmp_path / 'd0.json').read_text())
    report['profiles'] = {'A': {'dataset_id': 'd0'}, 'B': {'dataset_id': 'another-input'}}
    (tmp_path / 'd0.json').write_text(json.dumps(report))
    spec = json.loads(path.read_text())
    spec['groups'][0]['datasets'][0]['reports']['rna_proxy_profile']['sha256'] = file_hash(tmp_path / 'd0.json')
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='dataset identity'):
        rank_benchmark(path, tmp_path / 'rank')


def test_unequal_study_sizes_do_not_dominate_and_ties_use_average_rank(tmp_path):
    path = specification(tmp_path, [('large', 1, 0), ('large', 1, 0), ('large', 1, 0), ('small', 0, 1)])
    result = rank_benchmark(path, tmp_path / 'out')
    group = result['groups'][0]
    assert group['status'] == 'completed'
    assert group['metrics']['cna_profile/PCC']['study_balanced_mean_ranks'] == {'A': 1.5, 'B': 1.5}
    assert group['task_scores'] == {'A': .5, 'B': .5}
    assert result['overall_accuracy_score'] is None


def test_missing_output_excludes_same_dataset_for_all_methods_and_marks_partial(tmp_path):
    path = specification(tmp_path, [('s', 1, None), ('s', 0, 1)])
    result = rank_benchmark(path, tmp_path / 'out')
    group = result['groups'][0]
    assert group['status'] == 'partial'
    assert group['n_expected_datasets'] == 2 and group['n_retained_datasets'] == 1
    assert group['task_scores'] == {'A': 0, 'B': 1}
    assert group['excluded_datasets'][0]['dataset_id'] == 'd0'


def test_entire_missing_study_cannot_silently_disappear(tmp_path):
    path = specification(tmp_path, [('s1', 1, 0), ('s2', None, 1)])
    result = rank_benchmark(path, tmp_path / 'out')
    assert result['status'] == 'blocked'
    assert result['groups'][0]['task_scores'] is None
    assert result['groups'][0]['studies_without_comparable_data'] == ['s2']


def test_single_method_has_no_artificial_perfect_rank(tmp_path):
    path = specification(tmp_path, [('s', 1, 0)], methods=['A'])
    result = rank_benchmark(path, tmp_path / 'out')
    assert result['groups'][0]['task_scores'] is None
    assert 'N=1' in result['groups'][0]['reason']


def test_lower_runtime_is_better(tmp_path):
    path = specification(tmp_path, [('s', 5, 20)], task='computational_efficiency', metric='runtime_sec')
    result = rank_benchmark(path, tmp_path / 'out')
    assert result['groups'][0]['task_scores'] == {'A': 1, 'B': 0}


def test_corrupted_report_is_rejected(tmp_path):
    path = specification(tmp_path, [('s', 1, 0)])
    (tmp_path / 'd0.json').write_text('{}')
    with pytest.raises(ValueError, match='hash mismatch'):
        rank_benchmark(path, tmp_path / 'out')


def test_wrong_dataset_cannot_be_relabelled(tmp_path):
    path = specification(tmp_path, [('s', 1, 0)])
    spec = json.loads(path.read_text())
    spec['groups'][0]['datasets'][0]['dataset_id'] = 'other'
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='dataset identity'):
        rank_benchmark(path, tmp_path / 'out')


def test_descriptive_event_length_not_ranked_as_accuracy(tmp_path):
    path = specification(tmp_path, [('s', 1, 0)])
    spec = json.loads(path.read_text())
    spec['groups'][0]['metrics'] = [{'task': 'cna_resolution', 'metric': 'median_event_length_bp'}]
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='descriptive resolution'):
        rank_benchmark(path, tmp_path / 'out')


def test_cli_incomplete_ranking_returns_nonzero(tmp_path, capsys):
    from bioalgo.cli import main
    root = Path(__file__).resolve().parents[1]
    path = specification(tmp_path, [('s', 1, 0)], methods=['A'])
    assert main(['--project', str(root), 'benchmark', 'rank', '--spec', str(path), '--output', str(tmp_path / 'out')]) == 2
    assert json.loads(capsys.readouterr().out)['status'] == 'blocked'


def test_multiple_metrics_average_rank_scores_not_raw_values(tmp_path):
    path = specification(tmp_path, [('s', .1, 0)])
    report_path = tmp_path / 'd0.json'
    report = json.loads(report_path.read_text())
    report['metrics'] += [{'Method': 'A', 'Metric': 'Max_Macro_F1', 'Value': 0},
                          {'Method': 'B', 'Metric': 'Max_Macro_F1', 'Value': 1}]
    report_path.write_text(json.dumps(report))
    spec = json.loads(path.read_text())
    spec['groups'][0]['metrics'].append({'task': 'cna_profile', 'metric': 'Max_Macro_F1'})
    spec['groups'][0]['datasets'][0]['reports']['cna_profile']['sha256'] = file_hash(report_path)
    path.write_text(json.dumps(spec))
    result = rank_benchmark(path, tmp_path / 'out')
    assert result['groups'][0]['task_scores'] == {'A': .5, 'B': .5}
