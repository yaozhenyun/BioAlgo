"""A remaining submission request can save model-owned design without code edits."""
import json
from pathlib import Path

import pytest

from bioalgo.candidate_submission import make_candidate_submission
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, bound_tools


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_last_request_can_complete_missing_design_in_existing_workspace(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    source = 'value = 2\n'
    design = 'Model supplied design. Performance still requires independent evaluation.'

    def transport(payload):
        assert bound_tools(payload, backend) == {'submit_candidate'}
        return tool_response(backend, 'submit_candidate', {'design_content': design}, 'final-design')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('developer', max_requests=1, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'developer', 'Submit the edited code and its design.', tmp_path / 'workers',
            required_artifacts=['candidate.py', 'design.md'], initial_files={'candidate.py': source})
    assert provider.request_count == 1
    assert (Path(result.workspace) / 'candidate.py').read_text() == source
    assert (Path(result.workspace) / 'design.md').read_text() == design
    assert result.audit['completion_basis'] == 'validated_candidate_submission'


@pytest.mark.parametrize('old_design', [None, 'Earlier model-authored design'])
def test_invalid_code_does_not_save_prospective_design(tmp_path, old_design):
    (tmp_path / 'candidate.py').write_text('return 1\n')
    if old_design is not None:
        (tmp_path / 'design.md').write_text(old_design)
    submitted = []
    response = json.loads(make_candidate_submission(tmp_path, submitted).invoke({'design_content': 'New design'}))
    assert response['accepted'] is False
    assert not submitted
    assert (tmp_path / 'candidate.py').read_text() == 'return 1\n'
    assert ((tmp_path / 'design.md').read_text() if old_design is not None else
            (tmp_path / 'design.md').exists()) == (old_design if old_design is not None else False)
    assert not list(tmp_path.glob('.design-submit-*'))


@pytest.mark.parametrize('arguments', [
    {'design_content': ''}, {'design_content': '  \n'}, {'design_content': '中' * 90_000},
    {'design_content': 123}, {'design_content': 'Valid', 'candidate_code': 'value=999'},
])
def test_invalid_design_or_extra_code_arguments_never_finish(tmp_path, arguments):
    (tmp_path / 'candidate.py').write_text('value=1\n')
    submitted = []
    response = json.loads(make_candidate_submission(tmp_path, submitted).invoke(arguments))
    assert response['accepted'] is False
    assert not submitted and not (tmp_path / 'design.md').exists()
    assert (tmp_path / 'candidate.py').read_text() == 'value=1\n'


@pytest.mark.parametrize('linked', ['candidate.py', 'design.md'])
def test_submission_does_not_follow_symbolic_links(tmp_path, linked):
    outside = tmp_path.parent / (tmp_path.name + '-outside')
    outside.write_text('value=1\n')
    for name in ('candidate.py', 'design.md'):
        path = tmp_path / name
        if name == linked:
            path.symlink_to(outside)
        else:
            path.write_text('value=1\n')
    submitted = []
    response = json.loads(make_candidate_submission(tmp_path, submitted).invoke({'design_content': 'New design'}))
    assert response['accepted'] is False
    assert not submitted
    assert outside.read_text() == 'value=1\n'


def test_failed_design_commit_never_marks_submission_complete(tmp_path, monkeypatch):
    import bioalgo.candidate_submission as module
    (tmp_path / 'candidate.py').write_text('value=1\n')
    (tmp_path / 'design.md').write_text('Old design')
    submitted = []
    def fail_replace(*args):
        raise OSError('fixture failed write')
    monkeypatch.setattr(module.os, 'replace', fail_replace)
    with pytest.raises(OSError, match='fixture failed write'):
        make_candidate_submission(tmp_path, submitted).invoke({'design_content': 'New design'})
    assert not submitted
    assert (tmp_path / 'design.md').read_text() == 'Old design'
    assert not list(tmp_path.glob('.design-submit-*'))


@pytest.mark.parametrize('replacement', ['none', 'argument', 'workspace', 'invalid_argument'])
def test_retained_inline_design_is_uncommitted_and_superseded_by_model_changes(tmp_path, replacement):
    candidate = tmp_path / 'candidate.py'
    candidate.write_text('raise AssertionError("must not execute")\nvalue = )\n')
    submitted = []
    audit = [{}]
    tool = make_candidate_submission(tmp_path, submitted, audit)
    failed = json.loads(tool.invoke({'design_content': 'Original model draft'}))
    assert failed['accepted'] is False
    assert failed['design_draft']['status'] == 'retained_in_session'
    assert not submitted and not (tmp_path / 'design.md').exists()
    candidate.write_text('raise AssertionError("must not execute")\nvalue = 1\n')
    arguments = {}
    expected = 'Original model draft'
    if replacement == 'argument':
        arguments['design_content'] = expected = 'New model argument'
    elif replacement == 'workspace':
        expected = 'New workspace design'
        (tmp_path / 'design.md').write_text(expected)
    elif replacement == 'invalid_argument':
        rejected = json.loads(tool.invoke({'design_content': '  '}))
        assert rejected['accepted'] is False
        still_missing = json.loads(tool.invoke({}))
        assert still_missing['accepted'] is False
        assert {error['file'] for error in still_missing['errors']} == {'design.md'}
        assert not submitted and not (tmp_path / 'design.md').exists()
        return
    tool.invoke(arguments)
    assert len(submitted) == 1
    assert (tmp_path / 'design.md').read_text() == expected


def test_design_draft_does_not_leak_to_another_submission_session(tmp_path):
    candidate = tmp_path / 'candidate.py'
    candidate.write_text('value = )\n')
    first = make_candidate_submission(tmp_path, [])
    first.invoke({'design_content': 'First session draft'})
    candidate.write_text('value = 1\n')
    submitted = []
    second = make_candidate_submission(tmp_path, submitted)
    response = json.loads(second.invoke({}))
    assert response['accepted'] is False
    assert not submitted and not (tmp_path / 'design.md').exists()


def test_design_draft_cannot_override_new_symlink(tmp_path):
    candidate = tmp_path / 'candidate.py'
    candidate.write_text('value = )\n')
    submitted = []
    tool = make_candidate_submission(tmp_path, submitted)
    tool.invoke({'design_content': 'Pending design'})
    candidate.write_text('value = 1\n')
    outside = tmp_path.parent / (tmp_path.name + '-external-design')
    outside.write_text('Do not replace')
    (tmp_path / 'design.md').symlink_to(outside)
    response = json.loads(tool.invoke({}))
    assert response['accepted'] is False
    assert not submitted and outside.read_text() == 'Do not replace'
