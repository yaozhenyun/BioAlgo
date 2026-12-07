"""C17 source identity and span failures must be correctable together; offline only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo import review_evidence
from bioalgo.review_evidence import ReviewEvidenceError, validate_review_evidence
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, bound_tools

FIXTURES = Path(__file__).parent / 'fixtures' / 'c17_review_correction'
SOURCE = ''.join('# line %s\n' % index for index in range(150))


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def finding():
    return {'id': 'B1', 'kind': 'source_violation', 'claim': 'Fixture source finding.',
            'source': {'name': 'parent.py', 'sha256': 'f' * 60, 'start': 1, 'end': 125},
            'reason': 'Fixture claim requiring a source citation.', 'limits': 'No scientific inference.'}


def validate(document, tmp_path, source=SOURCE):
    return validate_review_evidence(document, source_files={'parent.py': source},
                                    audit=[], worker_directory=tmp_path)


@pytest.mark.parametrize('bad_sha', ['f' * 60, '0' * 64, None, True])
@pytest.mark.parametrize('start,end', [(1, 125), (0, 1), (True, 2), (1, 151), (2, 1), (1, '2')])
def test_same_finding_reports_identity_and_span_without_repair(tmp_path, monkeypatch, bad_sha, start, end):
    row = finding()
    row.update(kind='behavioral_counterexample', probe={'number': 1})
    row['source'].update(sha256=bad_sha, start=start, end=end)
    doc = {'blockers': [row], 'recommendations': []}
    before = deepcopy(doc)
    monkeypatch.setattr(review_evidence, '_probe', lambda *a, **k: pytest.fail('Unbound probe read'))
    with pytest.raises(ReviewEvidenceError) as caught:
        validate(doc, tmp_path)
    error = str(caught.value)
    assert 'SHA' in error and '1..120 existing lines' in error
    assert digest(SOURCE) in error and '/blockers/0' in error
    assert len(caught.value.errors) == 1  # one finding with both correction reasons
    assert doc == before


def test_unapproved_name_is_not_used_for_independent_span_or_identity_hints(tmp_path):
    row = finding()
    row['source']['name'] = 'secret.py'
    with pytest.raises(ReviewEvidenceError) as caught:
        validate({'blockers': [row], 'recommendations': []}, tmp_path)
    assert 'approved initial Python file' in str(caught.value)
    assert digest(SOURCE) not in str(caught.value)
    assert '150 lines' not in str(caught.value)


@pytest.mark.parametrize('span', [120, 121])
def test_original_inclusive_span_limit_stays_exact(tmp_path, span):
    row = finding()
    row['source'].update(sha256=digest(SOURCE), start=1, end=span)
    doc = {'blockers': [row], 'recommendations': []}
    if span == 121:
        with pytest.raises(ReviewEvidenceError, match='1..120'):
            validate(doc, tmp_path)
    else:
        rendered = validate(doc, tmp_path)
        assert rendered['blockers'] == [row]
        assert validate(rendered, tmp_path) == rendered


@pytest.mark.parametrize('ordinal', [1, 2])
def test_retained_c17_draft_reports_its_original_span_on_first_validation(tmp_path, ordinal):
    source = (Path(__file__).parent / 'fixtures/c5_review_identity/parent-source.txt').read_text()
    assert digest(source) == '41a764cfef97ed82451908a536716fb846d874b7b7b1cb6442ef79be0f6132ba'
    raw = (FIXTURES / f'submission-{ordinal}.json').read_text()
    provenance = json.loads((FIXTURES / 'provenance.json').read_text())
    assert digest(raw) == provenance['drafts'][ordinal - 1]['content_sha256']
    doc = json.loads(raw)
    original = deepcopy(doc)
    with pytest.raises(ReviewEvidenceError) as caught:
        validate(doc, tmp_path, source)
    reason = next(e['reason'] for e in caught.value.errors if e['path'] == '/recommendations/2')
    assert '1..120 existing lines' in reason
    if ordinal == 1:
        assert 'source.sha256 must be a SHA256' in reason
        assert sum('source.sha256' in e['reason'] for e in caught.value.errors) == 7
    else:
        assert len(caught.value.errors) == 1
    assert doc == original


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_worker_delivers_both_errors_for_a_single_final_correction(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    bad = {'blockers': [finding()], 'recommendations': []}
    good = deepcopy(bad)
    good['blockers'][0]['source'].update(sha256=digest(SOURCE), end=5)
    calls = []

    def transport(payload):
        calls.append(payload)
        assert bound_tools(payload, backend) == {'submit_review'}
        if len(calls) == 2:
            instructions = payload.get('instructions', '')
            assert 'REVIEW CORRECTION REQUIRED' in instructions
            assert 'source.sha256' in instructions and '1..120 existing lines' in instructions
            assert digest(SOURCE) in instructions
            assert not list((tmp_path / 'workers').glob('*/review.json'))
        return tool_response(backend, 'submit_review',
                             {'document': bad if len(calls) == 1 else good}, str(len(calls)))

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=2, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'code_reviewer', 'Review the fixture.', tmp_path / 'workers',
            required_artifacts=['review.json'], initial_files={'parent.py': SOURCE},
            synthetic_probe_image='sha256:' + 'a' * 64)
    assert provider.request_count == len(calls) == 2
    saved = json.loads((Path(result.workspace) / 'review.json').read_text())
    assert saved['blockers'] == good['blockers']
    assert bad['blockers'][0]['source']['sha256'] == 'f' * 60
    assert bad['blockers'][0]['source']['end'] == 125
    records = [v for entry in result.audit['effective_model_bindings']
               for v in entry.get('review_submission_validation', [])]
    assert [r['accepted'] for r in records] == [False, True]
    assert json.loads(records[0]['submitted_content']) == bad
