import json

import pytest

from bioalgo.benchmark_ranking import rank_benchmark
from bioalgo.datasets import BENCH_COMMIT
from bioalgo.util import sha256, stable_hash


def fixture(tmp_path):
    methods = ['A', 'B']
    protocol = {'method_versions': {'A': 'a' * 64, 'B': 'b' * 64},
                'description': 'Engineering fixture; identical environments; rubric predeclared'}
    evidence = tmp_path / 'review.md'
    evidence.write_text('Fixture evidence only, not an actual usability assessment.')
    assessments = {}
    for m in methods:
        assessments[m] = {'score': 1 if m == 'A' else 4,
                          'candidate_identity': {'candidate_sha256': m.lower() * 64,
                              'candidate_arguments': [], 'execution_environment': 'sha256:' + 'c' * 64},
                          'evidence': [{'path': evidence.name, 'sha256': sha256(evidence)}]}
    review = {'schema_version': '1.0', 'origin': 'local_review',
              'comparison_protocol_sha256': stable_hash(protocol),
              'reviewer': 'fixture', 'reviewed_at': '2026-09-24',
              'rubric': 'Fixture ordinal ease of installation, 0 to 5, higher is easier.',
              'score_range': [0, 5], 'higher_is_better': True, 'assessments': assessments}
    (tmp_path / 'usability.json').write_text(json.dumps(review))
    datasets = []
    for i, study in enumerate(['large', 'large', 'large', 'small']):
        ds = f'd{i}'
        report = {'status': 'completed', 'task': 'computational_efficiency', 'upstream_commit': BENCH_COMMIT,
                  'provenance': {m: {'metadata': {'dataset_id': ds, **assessments[m]['candidate_identity']}} for m in methods},
                  'measurements': [{'model': m, 'runtime_sec': 1 if m == 'A' else 2,
                                    'peak_rss_kib': 100 if m == 'A' else 200,
                                    'eligible_for_comparison': True} for m in methods]}
        p = tmp_path / (ds + '.json')
        p.write_text(json.dumps(report))
        datasets.append({'dataset_id': ds, 'study_id': study,
                         'reports': {'computational_efficiency': {'path': p.name, 'sha256': sha256(p)}}})
    spec = {'schema_version': '1.0', 'methods': methods, 'comparison_protocol': protocol,
            'groups': [{'id': 'practical', 'metrics': [
                {'task': 'computational_efficiency', 'metric': 'runtime_sec'},
                {'task': 'computational_efficiency', 'metric': 'peak_rss_kib'}],
                'datasets': datasets, 'usability': {'path': 'usability.json', 'sha256': sha256(tmp_path / 'usability.json')}}]}
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    return path


def edit_review(path, change):
    review_path = path.parent / 'usability.json'
    review = json.loads(review_path.read_text())
    change(review)
    review_path.write_text(json.dumps(review))
    spec = json.loads(path.read_text())
    spec['groups'][0]['usability']['sha256'] = sha256(review_path)
    path.write_text(json.dumps(spec))


def test_global_review_is_one_equal_weight_metric_not_repeated_by_dataset(tmp_path):
    path = fixture(tmp_path)
    result = rank_benchmark(path, tmp_path / 'out')
    group = result['groups'][0]
    assert result['status'] == 'completed'
    assert group['task_scores'] == {'A': 2 / 3, 'B': 1 / 3}
    assert len(group['metrics']) == 3
    assert group['usability']['raw_scores'] == {'A': 1, 'B': 4}
    assert result['overall_accuracy_score'] is None


def test_missing_review_keeps_resource_results_but_blocks_composite(tmp_path):
    path = fixture(tmp_path)
    def missing(review):
        review['assessments']['B'] = {'score': None, 'unavailable_reason': 'Not reviewed'}
    edit_review(path, missing)
    group = rank_benchmark(path, tmp_path / 'out')['groups'][0]
    assert group['status'] == 'blocked' and group['task_scores'] is None
    assert len(group['metrics']) == 2 and group['usability']['missing'] == {'B': 'Not reviewed'}


@pytest.mark.parametrize('change,message', [
    (lambda r: r.update(origin='published_reference'), 'published scores'),
    (lambda r: r.update(comparison_protocol_sha256='0' * 64), 'protocol mismatch'),
    (lambda r: r['assessments']['A']['candidate_identity'].update(candidate_arguments=['different']), 'candidate identity'),
    (lambda r: r['assessments']['A'].update(score=6), 'outside'),
    (lambda r: r['assessments']['A'].update(score=float('nan')), 'outside'),
])
def test_reject_transferred_or_invalid_reviews(tmp_path, change, message):
    path = fixture(tmp_path)
    edit_review(path, change)
    with pytest.raises(ValueError, match=message):
        rank_benchmark(path, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_tampered_evidence_is_rejected(tmp_path):
    path = fixture(tmp_path)
    (tmp_path / 'review.md').write_text('Altered')
    with pytest.raises(ValueError, match='evidence hash'):
        rank_benchmark(path, tmp_path / 'out')


def test_tied_usability_is_not_perfect(tmp_path):
    path = fixture(tmp_path)
    edit_review(path, lambda r: r['assessments']['B'].update(score=1))
    group = rank_benchmark(path, tmp_path / 'out')['groups'][0]
    assert group['metrics']['usability/composite_score']['normalized_scores'] == {'A': .5, 'B': .5}


def test_explicit_unavailable_review_is_blocked_not_resource_only_success(tmp_path):
    path = fixture(tmp_path)
    spec = json.loads(path.read_text())
    spec['groups'][0]['usability'] = {'unavailable_reason': 'No independent review yet'}
    path.write_text(json.dumps(spec))
    assert rank_benchmark(path, tmp_path / 'out')['status'] == 'blocked'


def test_review_cannot_rescue_a_missing_resource_study(tmp_path):
    path = fixture(tmp_path)
    spec = json.loads(path.read_text())
    spec['groups'][0]['datasets'][-1]['reports']['computational_efficiency'] = {
        'status': 'blocked', 'unavailable_reason': 'Measurement absent'}
    path.write_text(json.dumps(spec))
    group = rank_benchmark(path, tmp_path / 'out')['groups'][0]
    assert group['status'] == 'blocked' and group['task_scores'] is None
    assert group['studies_without_comparable_data'] == ['small']
