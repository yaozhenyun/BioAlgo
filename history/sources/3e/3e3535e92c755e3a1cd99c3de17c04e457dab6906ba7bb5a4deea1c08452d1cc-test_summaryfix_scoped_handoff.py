"""Offline integration of scoped comparison pages with actual reader workers.

The real worker initialization, immutable file backend and read_json tool run.
The graph constructor is an explicit stop point: no model or graph executes.
"""
import json
from types import SimpleNamespace

import pytest

from bioalgo import workers
from bioalgo.campaign_decision_facts import decision_facts
from bioalgo.campaign_evidence import comparison_initial_files, sanitize_mechanism_diagnostics
from bioalgo.campaign_feedback import decision_summary
from bioalgo.feedback_paging import feedback_initial_files, restore_feedback
from bioalgo.planning_evidence import planning_evidence_files
from bioalgo.worker_documents import MAX_RESULT_BYTES
from test_reference_free_scoped_comparison import world, feedback, compare


class OfflineGraphReached(RuntimeError):
    pass


def controlled_pair(count):
    previous = feedback(*(world(case=f'world-{i:03d}') for i in range(count)))
    current = feedback(*(world('b', .3, case=f'world-{i:03d}') for i in range(count)),
                       code='b', current='child', parent='parent')
    return previous, current, compare(previous, current)


def initial_for(role, previous, current, comparison):
    files = {**feedback_initial_files(current),
             **comparison_initial_files(comparison),
             'decision_facts.json': json.dumps(decision_facts(current, comparison))}
    if role == 'experiment_manager':
        records = [
            {'id': 'parent', 'parent_id': None, 'correctness': 'failed',
             'code': {'sha256': 'a' * 64}},
            {'id': 'child', 'parent_id': 'parent', 'correctness': 'failed',
             'code': {'sha256': 'b' * 64}},
        ]
        by_id = {'parent': previous, 'child': current}
        files.update(planning_evidence_files(records, lambda record: by_id[record['id']]))
        files['archive.json'] = json.dumps([
            {**{key: record[key] for key in ('id', 'parent_id', 'correctness')},
             'code_sha256': record['code']['sha256']} for record in records])
        required = ['experiment.json', 'experiment-evidence.json']
    else:
        files.update({'candidate.py': 'pass\n', 'parent.py': 'pass\n',
                      'design.md': 'Controlled offline fixture.', 'archive.json': '[]'})
        required = ['analysis.md']
    return files, required


def offline_worker(monkeypatch, role, files, required, workspace, backend='json_action'):
    import deepagents
    captured = {}

    def stop_graph(**kwargs):
        captured.update(kwargs)
        raise OfflineGraphReached('Worker initialization completed; graph/model not run')

    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    monkeypatch.setattr(workers, 'responses_chat_model', lambda *args, **kwargs: FakeListChatModel(responses=['offline unused']))
    monkeypatch.setattr(deepagents, 'create_deep_agent', stop_graph)
    worker = workers.DeepAgentsWorker(SimpleNamespace(configured=True), backend,
                                     explicit_submission=True)
    with pytest.raises(OfflineGraphReached):
        worker.run(role, 'Controlled offline handoff. Read exact evidence.',
                   workspace, required_artifacts=required, initial_files=files)
    assert list(workspace.iterdir())
    return captured


def read_complete(tool, path, pointer=''):
    """Reassemble the public read_json output, never inspect reader internals."""
    cursor = 0
    result = None
    while True:
        text = tool.invoke({'path': path, 'pointer': pointer, 'cursor': cursor, 'limit': 100})
        assert len(text.encode('utf-8')) <= MAX_RESULT_BYTES
        page = json.loads(text)
        assert page['ok'], page
        kind = page['type']
        if kind in {'object', 'array'}:
            if result is None:
                result = {} if kind == 'object' else []
            for item in page['items']:
                value = item['value'] if item['value_complete'] else read_complete(tool, path, item['pointer'])
                if kind == 'object':
                    assert item['key_complete']
                    result[item['key']] = value
                else:
                    result.append(value)
        elif kind == 'string':
            result = (result or '') + page['text']
        else:
            return page['value']
        if page['next_cursor'] is None:
            return result
        assert page['next_cursor'] > cursor
        cursor = page['next_cursor']


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role', ['performance_analyst', 'experiment_manager'])
@pytest.mark.parametrize('count', [60, 80])
def test_default_size_scoped_pages_reach_actual_reader_workers(tmp_path, monkeypatch, role, count, backend):
    previous, current, comparison = controlled_pair(count)
    files, required = initial_for(role, previous, current, comparison)
    scoped = sorted(name for name in files if name.startswith('comparison.reference-free.part-'))
    assert len(scoped) >= 2  # Real default 240000-byte page size, not an artificial threshold.
    assert max(len(text.encode('utf-8')) for text in files.values()) < 256000
    captured = offline_worker(monkeypatch, role, files, required, tmp_path / 'workers', backend)
    read_json = next(tool for tool in captured['tools'] if tool.name == 'read_json')
    manifest = read_complete(read_json, 'comparison.json')
    restored = []
    for entry in manifest['reference_free']['case_pages']:
        page = read_complete(read_json, entry['file'])
        assert page['scope'] == entry['scope'] == 'reference_free'
        assert page['identity'] == comparison['identity']
        assert [case['case_id'] for case in page['cases']] == entry['case_ids']
        restored.extend(page['cases'])
    assert restored == comparison['reference_free']['cases']
    assert read_complete(read_json, 'feedback.json') == json.loads(files['feedback.json'])
    assert not json.loads(read_json.invoke({'path': 'comparison.reference-free.part-999.json'}))['ok']


@pytest.mark.parametrize('role', ['performance_analyst', 'experiment_manager'])
@pytest.mark.parametrize('name', [
    'comparison.reference-free.part-001.py',
    'comparison.reference-free.part-01.json',
    'comparison.reference-free.part-0001.json',
    'comparison.reference-free.part-001.json.bak',
    'comparison.reference_free.part-001.json',
    'comparison.other-scope.part-001.json',
    'comparison.reference-free.part-001/extra.json',
    '../comparison.reference-free.part-001.json',
    'unapproved/comparison.reference-free.part-001.json',
    '/comparison.reference-free.part-001.json',
])
def test_scoped_page_support_does_not_widen_initial_file_authority(tmp_path, monkeypatch, role, name):
    import deepagents
    previous, current, comparison = controlled_pair(1)
    files, required = initial_for(role, previous, current, comparison)
    files[name] = '{}'
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    monkeypatch.setattr(workers, 'responses_chat_model', lambda *args, **kwargs: FakeListChatModel(responses=['offline unused']))
    def forbidden_graph(**kwargs):
        raise AssertionError('Invalid filename reached graph construction')
    monkeypatch.setattr(deepagents, 'create_deep_agent', forbidden_graph)
    worker = workers.DeepAgentsWorker(SimpleNamespace(configured=True), explicit_submission=True)
    with pytest.raises(ValueError):
        worker.run(role, 'Offline negative filename control.', tmp_path / 'workers',
                   required_artifacts=required, initial_files=files)


@pytest.mark.parametrize('role', ['performance_analyst', 'experiment_manager', 'code_reviewer'])
def test_development_plus_consumed_holdout_survives_feedback_pages_and_reader(tmp_path, monkeypatch, role):
    previous, current, comparison = controlled_pair(60)
    holdout = feedback(*(world('b', .3, case=f'holdout-{i:03d}') for i in range(20)),
                       code='b', current='child', parent='parent')
    current['consumed_validation'] = {
        'reference_capability': holdout['real_public_selection']['reference_capability'],
        'next_validation': 'Consumed; never label this batch fresh in future development.'}
    # Exercise recursive splitting at the established default with exact public
    # scalar diagnostics. This is fixture data, not a scientific measurement.
    for value in (previous, current):
        for case in value['real_public_selection']['reference_capability']['worlds']:
            case['mechanism_diagnostics'] = sanitize_mechanism_diagnostics({
                'stages': [{'stage': 'baseline', 'mechanism_id': i,
                            'reference_count': i + 1, 'genes': 200,
                            'median': i / 7, 'mad': .2, 'zero_genes': 0}
                           for i in range(16)]})
            assert len(case['mechanism_diagnostics']['stages']) == 16
    comparison = compare(previous, current)
    files, required = initial_for('performance_analyst' if role == 'code_reviewer' else role,
                                  previous, current, comparison)
    if role == 'code_reviewer':
        # The proposal-review call supplies full selected-parent feedback; no
        # assertion is made about implementation-review's compact-only inputs.
        required = ['review.json']
    feedback_pages = {name: text for name, text in files.items()
                      if name == 'feedback.json' or name.startswith('feedback.part-')}
    assert len(feedback_pages) > 1
    assert restore_feedback(feedback_pages) == current
    assert max(len(text.encode('utf-8')) for text in files.values()) < 256000
    assert len(decision_summary(current)) <= 12000
    facts = json.loads(files['decision_facts.json'])
    assert 'worlds' not in facts['real']['reference_capability']
    captured = offline_worker(monkeypatch, role, files, required, tmp_path / 'workers')
    read_json = next(tool for tool in captured['tools'] if tool.name == 'read_json')
    public_files = {name: json.dumps(read_complete(read_json, name), ensure_ascii=False, allow_nan=False,
                                    separators=(',', ':')) for name in feedback_pages}
    assert restore_feedback(public_files) == current
    restored = restore_feedback(public_files)
    assert len(restored['real_public_selection']['reference_capability']['worlds']) == 60
    assert len(restored['consumed_validation']['reference_capability']['worlds']) == 20
