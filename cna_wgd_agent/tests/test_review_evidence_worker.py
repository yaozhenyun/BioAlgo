"""A strict reviewer cannot pass unexecuted behavioral advice to implementation."""
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, bound_tools


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_reviewer_sees_all_independent_submission_errors_and_repairs_within_budget(tmp_path, monkeypatch, backend):
    """A malformed blocker must not hide a separate oversized opinion citation."""
    from copy import deepcopy
    source = '\n'.join(['# synthetic source'] * 130) + '\n'
    provider = provider_for(tmp_path, monkeypatch)
    row = {'id': 'B1', 'kind': 'source_violation', 'claim': 'Fixture claim.',
           'source': {'name': 'candidate.py', 'sha256': hashlib.sha256(source.encode()).hexdigest(),
                      'start': 1, 'end': 2},
           'reason': 'Fixture source observation.', 'limits': 'Static fixture only.'}
    bad = deepcopy(row)
    bad['id\\"'] = bad.pop('id')
    opinion = deepcopy(row)
    opinion.update(id='H1', kind='hypothesis')
    opinion['source']['end'] = 130
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            # Model sees the item shape, not an opaque arbitrary object.
            serialized = json.dumps(payload)
            assert 'additionalProperties' in serialized and 'maxItems' in serialized
            assert 'behavioral_counterexample' in serialized
            document = {'blockers': [bad], 'recommendations': [], 'unverified_opinions': [opinion]}
        else:
            history = json.dumps(payload['input'])
            assert '/blockers/0' in history and '/unverified_opinions/0' in history
            assert 'missing' in history and '1..120' in history
            instructions = payload.get('instructions', '')
            assert 'REVIEW CORRECTION REQUIRED' in instructions
            assert '/blockers/0' in instructions and '/unverified_opinions/0' in instructions
            assert 'including every blocker' in instructions
            assert not list((tmp_path / 'workers').glob('*/review.json'))
            fixed_opinion = deepcopy(opinion)
            fixed_opinion['source']['end'] = 2
            document = {'blockers': [row], 'recommendations': [], 'unverified_opinions': [fixed_opinion]}
        return tool_response(backend, 'submit_review', {'document': document}, str(len(calls)))

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=2, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'code_reviewer', 'Submit all findings.', tmp_path / 'workers', required_artifacts=['review.json'],
            initial_files={'candidate.py': source}, synthetic_probe_image='sha256:' + 'a' * 64)
    saved = json.loads((Path(result.workspace) / 'review.json').read_text())
    assert provider.request_count == 2
    assert saved['blockers'] == [row]
    assert saved['unverified_opinions'][0]['id'] == 'H1'
    assert (Path(result.workspace) / 'candidate.py').read_text() == source


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_reviewer_corrects_unexecuted_claim_to_nonblocking_opinion(tmp_path, monkeypatch, backend):
    source = 'def infer(x):\n    return x + 1\n'
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    claim = {
        'id': 'scale_claim', 'kind': 'behavioral_counterexample',
        'claim': 'An unexecuted scale claim',
        'source': {'name': 'parent.py', 'sha256': hashlib.sha256(source.encode()).hexdigest(), 'start': 1, 'end': 2},
        'reason': 'This is a fixture assertion, not a measured counterexample.',
        'limits': 'No source probe has been run.',
    }

    def transport(payload):
        calls.append(payload)
        assert bound_tools(payload, backend) == {'submit_review'}
        if len(calls) == 2:
            # Same graph must retain rejected claim and its controller correction.
            assert 'probe' in json.dumps(payload['input']).lower()
            claim['kind'] = 'hypothesis'
        return tool_response(backend, 'submit_review', {
            'content': json.dumps({'blockers': [dict(claim)], 'recommendations': []})},
            'review-' + str(len(calls)))

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=2, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'code_reviewer', 'Separate observations from hypotheses.', tmp_path / 'workers',
            required_artifacts=['review.json'], initial_files={'parent.py': source},
            synthetic_probe_image='sha256:' + 'a' * 64)
    assert provider.request_count == 2
    assert len(list((tmp_path / 'workers').glob('session_*'))) == 1
    document = json.loads((Path(result.workspace) / 'review.json').read_text())
    assert document['blockers'] == document['recommendations'] == []
    assert document['unverified_opinions'][0]['id'] == 'scale_claim'
    assert document['controller_evidence']['items']['scale_claim']['basis'] == 'unverified_opinion_not_required_correction'
    assert (Path(result.workspace) / 'parent.py').read_text() == source
    validations = [v for entry in result.audit['effective_model_bindings']
                   for v in entry.get('review_submission_validation', [])]
    assert [v['accepted'] for v in validations] == [False, True]
    assert 'probe' in validations[0]['reason']
    assert json.loads(validations[0]['submitted_content'])['blockers'][0]['kind'] == 'behavioral_counterexample'
    assert validations[0]['content_sha256'] == hashlib.sha256(validations[0]['submitted_content'].encode()).hexdigest()


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_strict_reviewer_reserves_three_requests_for_validation(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    source = 'def f():\n    return 1\n'

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            assert 'read_file' in bound_tools(payload, backend)
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, 'read-source')
        assert bound_tools(payload, backend) == {'submit_review'}
        assert hashlib.sha256(source.encode()).hexdigest() in json.dumps(payload)
        content = ({'blockers': [], 'recommendations': [], 'verdict': 'undeclared'}
                   if len(calls) < 4 else {'blockers': [], 'recommendations': []})
        return tool_response(backend, 'submit_review', {'content': json.dumps(content)}, str(len(calls)))

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=4, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'code_reviewer', 'Submit a review.', tmp_path / 'workers', required_artifacts=['review.json'],
            initial_files={'candidate.py': source}, synthetic_probe_image='sha256:' + 'a' * 64)
    assert provider.request_count == 4
    validations = [v for entry in result.audit['effective_model_bindings']
                   for v in entry.get('review_submission_validation', [])]
    assert [v['accepted'] for v in validations] == [False, False, True]


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_reviewer_direct_document_keeps_strict_evidence_validation(tmp_path, monkeypatch, backend):
    source = 'def infer(x):\n    return x + 1\n'
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    claim = {'id': 'C1', 'kind': 'source_violation', 'claim': 'A fixture source finding.',
             'source': {'name': 'parent.py', 'sha256': '0' * 64, 'start': 1, 'end': 2},
             'reason': 'A source-cited interpretation.', 'limits': 'No benchmark evidence.'}

    def transport(payload):
        calls.append(payload)
        if len(calls) == 2:
            assert 'SHA differs' in json.dumps(payload['input'])
            claim['source']['sha256'] = hashlib.sha256(source.encode()).hexdigest()
        return tool_response(backend, 'submit_review', {'document': {'blockers': [claim], 'recommendations': []}}, str(len(calls)))

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=2, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'code_reviewer', 'Submit all findings.', tmp_path / 'workers', required_artifacts=['review.json'],
            initial_files={'parent.py': source}, synthetic_probe_image='sha256:' + 'a' * 64)
    review = json.loads((Path(result.workspace) / 'review.json').read_text())
    assert review['blockers'][0]['id'] == 'C1'
    validations = [v for entry in result.audit['effective_model_bindings']
                   for v in entry.get('review_submission_validation', [])]
    assert [v['accepted'] for v in validations] == [False, True]


@pytest.mark.parametrize('arguments', [
    {}, {'document': {}, 'content': '{}'}, {'document': 'not-an-object'},
    {'document': {'blockers': [], 'recommendations': []}, 'ignore_validation': True},
])
def test_review_argument_errors_leave_no_accepted_artifact(tmp_path, arguments):
    from bioalgo.candidate_submission import make_review_submission
    audit, submitted = [{}], []
    tool = make_review_submission(tmp_path, submitted, audit=audit)
    response = json.loads(tool.invoke(arguments))
    assert response['accepted'] is False
    assert not submitted and not (tmp_path / 'review.json').exists()
    assert audit[0]['review_submission_validation'][0]['accepted'] is False
