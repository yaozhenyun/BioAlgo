import hashlib
import json

import pytest

from bioalgo.campaign_planning import (
    SOURCE_FILE_LIMIT, parent_source_files, proposal_review_prompt, proposal_revision_prompt,
)


def bound(tmp_path, candidate_id, source):
    path = tmp_path / f'{candidate_id}.py'
    raw = source.encode('utf-8')
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    return {'id': candidate_id, 'code': {'path': str(path), 'sha256': digest}}, {
        'id': candidate_id, 'code_sha256': digest}


def test_only_view_parents_are_exposed_in_view_order_without_execution(tmp_path):
    marker = tmp_path / 'must-not-exist'
    source = (f"raise RuntimeError({str(marker)!r})\n"
              "def first():\n    def nested():\n        pass\n    return nested\n"
              "class Estimator:\n    def fit(self):\n        pass\n"
              "async def later():\n    pass\n")
    seed, seed_view = bound(tmp_path, 'seed', 'def original():\n    pass\n')
    branch, branch_view = bound(tmp_path, 'round-003', source)
    hidden, _ = bound(tmp_path, 'round-002', '# not selected\n')
    # Even an unavailable unselected source is not opened.
    hidden['code']['path'] = str(tmp_path / 'absent.py')
    files = parent_source_files([seed, hidden, branch], [branch_view, seed_view])
    assert set(files) == {'parents/round-003.py', 'parents/seed.py', 'parent_sources.json'}
    assert files['parents/round-003.py'] == source
    index = json.loads(files['parent_sources.json'])
    assert [p['id'] for p in index['parents']] == ['round-003', 'seed']
    item = index['parents'][0]
    assert item['code_sha256'] == branch['code']['sha256']
    assert item['path'] == 'parents/round-003.py'
    assert item['syntax_status'] == 'valid'
    assert item['top_level_definitions'] == [
        {'kind': 'function', 'name': 'first', 'line_start': 2, 'line_end': 5},
        {'kind': 'class', 'name': 'Estimator', 'line_start': 6, 'line_end': 8},
        {'kind': 'async_function', 'name': 'later', 'line_start': 9, 'line_end': 10},
    ]
    assert not marker.exists()


def test_changed_source_or_mismatched_view_hash_is_rejected(tmp_path):
    record, view = bound(tmp_path, 'seed', 'pass\n')
    with pytest.raises(ValueError, match='view SHA256'):
        parent_source_files([record], [{**view, 'code_sha256': '0' * 64}])
    (tmp_path / 'seed.py').write_text('raise Exception\n')
    with pytest.raises(ValueError, match='source changed'):
        parent_source_files([record], [view])


@pytest.mark.parametrize('mode', ['unknown', 'duplicate_view', 'duplicate_record', 'unsafe'])
def test_ambiguous_or_unsafe_parent_identity_is_rejected(tmp_path, mode):
    record, view = bound(tmp_path, 'seed', 'pass\n')
    records, views = [record], [view]
    if mode == 'unknown':
        views = [{**view, 'id': 'unrecorded'}]
    elif mode == 'duplicate_view':
        views = [view, view]
    elif mode == 'duplicate_record':
        records = [record, record]
    else:
        records = [{**record, 'id': '../seed'}]
    with pytest.raises(ValueError):
        parent_source_files(records, views)


def test_invalid_archived_source_remains_visible_for_repair(tmp_path):
    record, view = bound(tmp_path, 'round-004', 'def broken(:\n    pass\n')
    files = parent_source_files([record], [view])
    item = json.loads(files['parent_sources.json'])['parents'][0]
    assert files['parents/round-004.py'] == 'def broken(:\n    pass\n'
    assert item['syntax_status'] == 'invalid'
    assert item['syntax_error']['line'] == 1
    assert item['top_level_definitions'] == []


def test_source_byte_limit_is_utf8_not_character_count_and_never_truncates(tmp_path):
    source = '#' + '中' * ((SOURCE_FILE_LIMIT - 1) // 3)
    record, view = bound(tmp_path, 'seed', source)
    assert parent_source_files([record], [view])['parents/seed.py'] == source
    record, view = bound(tmp_path, 'seed', source + '中')
    with pytest.raises(ValueError, match='256000-byte'):
        parent_source_files([record], [view])


def test_symbol_index_has_its_own_byte_limit(tmp_path):
    # Compact source can produce an index larger than a worker can receive.
    source = ''.join(f'def f{i}(): pass\n' for i in range(5000))
    assert len(source.encode()) < SOURCE_FILE_LIMIT
    record, view = bound(tmp_path, 'seed', source)
    with pytest.raises(ValueError, match='index exceeds'):
        parent_source_files([record], [view])


def test_empty_view_exposes_no_source(tmp_path):
    record, _ = bound(tmp_path, 'seed', 'pass\n')
    files = parent_source_files([record], [])
    assert list(files) == ['parent_sources.json']
    assert json.loads(files['parent_sources.json'])['parents'] == []


def test_review_prompt_preserves_contract_and_distinguishes_plan_from_performance():
    contract = 'Frozen contract: retain evaluator policy v7.'
    prompt = proposal_review_prompt(contract)
    assert contract in prompt
    for required in ('parent.py', 'parent_identity.json', 'feedback_summary.json', 'experiment.json',
                     'aggregation axes', 'quantiles',
                     'shared upstream/downstream', 'new mechanism is allowed', 'blockers and recommendations',
                     'not grounds to predict performance or impose new scientific gates', 'submit_review'):
        assert required in prompt
    assert 'CopyKAT' not in prompt and 'sqrt' not in prompt
    assert 'parent_sources.json' not in prompt and 'archive.json' not in prompt


def test_revision_references_full_blockers_and_allows_recorded_parent_reselection():
    review = {'blockers': ['Boundary B contradicts the stated branch units.'],
              'recommendations': ['Measure intervention coverage.']}
    prompt = proposal_revision_prompt('Original manager task.', review)
    assert prompt.startswith('Original manager task.')
    assert review['blockers'][0] not in prompt
    assert '1 blocker(s) and 1 recommendation(s)' in prompt
    assert 'proposal_review.json and previous_experiment.json' in prompt
    assert 'different recorded parent' in prompt
    assert 'Preserve the frozen scientific acceptance gates' in prompt
    assert 'explicitly revise the proposal' in prompt
    assert 'aggregation axes and estimator semantics' in prompt
    assert 'submit_experiment' in prompt
    assert 'sqrt' not in prompt


def test_large_legal_review_does_not_overflow_revision_prompt():
    review = {'blockers': ['Large concrete blocker: ' + 'x' * 60000], 'recommendations': []}
    assert len(json.dumps(review).encode()) < 64000
    base = 'Base manager prompt. ' + 'y' * 18000
    prompt = proposal_revision_prompt(base, review)
    assert len(prompt) < 40000
    assert prompt.startswith(base)
    assert 'x' * 100 not in prompt
    assert 'follow pagination and incomplete-value pointers until complete' in prompt


@pytest.mark.parametrize('review', [None, {}, {'blockers': [], 'recommendations': 'text'}])
def test_revision_rejects_missing_review_contract(review):
    with pytest.raises(ValueError, match='blockers and recommendations'):
        proposal_revision_prompt('task', review)
