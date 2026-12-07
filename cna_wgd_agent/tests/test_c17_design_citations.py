"""Design source locations and citation-content delivery; fake responses only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bioalgo.design_review import (DesignReviewContext, design_review_packet,
    resolve_design_review_citations, validate_design_review)
from bioalgo.design_revision_context import (revision_input_packet, revision_task, IdeaRevisionContext,
    DIRECT_MARKER, FALLBACK_MARKER)
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response
from test_design_review_scope import FILES, review
from test_idea_revision_submission import design

FIXTURE = Path(__file__).parent / 'fixtures/design_review_c17'


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def decode_packet(text, marker='<controller_fresh_design_inputs>'):
    return json.loads(text.split(marker + '\n', 1)[1].split('\n' + marker.replace('<', '</', 1), 1)[0])


@pytest.mark.parametrize('text', ['中文\r\n\r\nlong policy ' + 'x' * 3000 + '\r\nlast',
                                 'first\n\nlast\n', 'single', 'a\u2028b\n'])
def test_source_line_view_preserves_all_characters_and_original_hash(text):
    files = dict(FILES, **{'task_contract.md': text})
    packet, contract = design_review_packet(files)
    body = decode_packet(packet)
    assert contract['version'] == 2
    source = next(f for f in body['files'] if f['path'] == 'task_contract.md')
    numbered = source['line_numbered_content']
    assert source['sha256'] == sha(text) and 'content' not in source
    assert numbered == ''.join(str(n) + '\t' + line for n, line in enumerate(text.splitlines(keepends=True), 1))
    assert ''.join(line.split('\t', 1)[1] for line in numbered.splitlines(keepends=True)) == text
    assert contract['source_line_views'] == [
        {'path': 'task_contract.md', 'source_sha256': sha(text), 'view_sha256': sha(numbered)}]
    assert DesignReviewContext(files, contract, packet).packet == packet


def test_old_packet_version_retains_exact_original_encoding_and_receipt_semantics():
    packet, contract = design_review_packet(FILES, version=1)
    manifest = [{'path': path, 'sha256': sha(FILES[path]), 'characters': len(FILES[path]),
                 'line_count': len(FILES[path].splitlines())}
                for path in ('experiment.json', 'task_contract.md')]
    body = {'scope': 'fresh_design', 'files': [{**entry, 'content': FILES[entry['path']]} for entry in manifest]}
    exact = '\n<controller_fresh_design_inputs>\n' + json.dumps(body, ensure_ascii=False, separators=(',', ':')) + '\n</controller_fresh_design_inputs>'
    assert packet == exact
    assert contract == {'scope': 'fresh_design', 'version': 1, 'files': manifest, 'packet_sha256': sha(packet)}
    assert DesignReviewContext(FILES, contract, packet).contract == contract


def test_forged_numbered_view_is_rejected_before_model_delivery():
    packet, contract = design_review_packet(FILES)
    body = decode_packet(packet)
    source = next(f for f in body['files'] if f['path'] == 'task_contract.md')
    source['line_numbered_content'] = '9' + source['line_numbered_content'][1:]
    forged = '\n<controller_fresh_design_inputs>\n' + json.dumps(body, ensure_ascii=False, separators=(',', ':')) + '\n</controller_fresh_design_inputs>'
    with pytest.raises(ProviderError, match='incomplete'):
        DesignReviewContext(FILES, contract, forged)


def recorded():
    return {name: (FIXTURE / name).read_bytes().decode('utf-8')
            for name in ('experiment.json', 'task_contract.md', 'review.json')}


def test_recorded_wrong_line_resolves_to_actual_text_without_certifying_or_rewriting_claim():
    files = recorded()
    doc = json.loads(files['review.json'])
    before = deepcopy(doc)
    resolved = resolve_design_review_citations(doc, files)
    assert resolved['semantic_support_verified'] is False
    line16 = [r for r in resolved['citations'] if r['citation'].get('line_start') == 16]
    assert line16
    assert any('Absent image: image_available=False' in r['resolved_content'] for r in line16)
    assert 'probabilities' in files['task_contract.md'].splitlines()[20]
    assert doc == before and validate_design_review(doc, files) == before


def test_large_citation_has_complete_identity_and_explicit_source_read_requirement():
    files = dict(FILES)
    files['experiment.json'] = json.dumps({'padding': 'x' * 9000})
    doc = review()
    citation = doc['blockers'][0]['citations'][0]
    citation.update(sha256=sha(files['experiment.json']), json_pointer='/padding')
    doc['blockers'][0]['citations'].append(deepcopy(citation))
    resolved = resolve_design_review_citations(doc, files)
    assert len(resolved['citations']) == 1
    row = resolved['citations'][0]
    assert row['inline_complete'] is False and row['source_read_required'] is True
    assert 'resolved_content' not in row
    assert row['resolved_sha256'] == sha(json.dumps('x' * 9000))
    assert resolved['findings'][0]['citation_indices'] == [0, 0]


def revision_files():
    files = recorded()
    doc = json.loads(files['review.json'])
    return {'previous_design.json': files['experiment.json'],
            'design_review.json': files['review.json'], 'task_contract.md': files['task_contract.md'],
            'design_review_citations.json': json.dumps(resolve_design_review_citations(doc, files), ensure_ascii=False)}


def test_revision_packet_binds_source_text_and_derived_citations_without_hiding_original_findings():
    files = revision_files()
    packet, contract = revision_input_packet(files)
    assert contract['version'] == 2
    supplied = {row['path']: row['content'] for row in decode_packet(packet, DIRECT_MARKER)['files']}
    assert supplied == files
    for row in contract['files']:
        assert row['sha256'] == sha(files[row['path']])
    task = revision_task('Repair only supported findings.', files)
    assert len(task) <= 40000
    ctx = IdeaRevisionContext(files, task)
    ctx.before_request([{'role': 'user', 'content': task}])
    assert ctx.sources == files


@pytest.mark.parametrize('change', ['excerpt', 'review', 'source', 'missing_contract', 'boolean_as_integer', 'integer_as_float'])
def test_stale_or_forged_resolved_citation_context_is_rejected(change):
    files = revision_files()
    if change == 'excerpt':
        value = json.loads(files['design_review_citations.json'])
        value['citations'][0]['resolved_content'] = 'Forged text'
        files['design_review_citations.json'] = json.dumps(value)
    elif change in {'boolean_as_integer', 'integer_as_float'}:
        value = json.loads(files['design_review_citations.json'])
        if change == 'boolean_as_integer':
            value['semantic_support_verified'] = 0
        else:
            value['inline_character_limit'] = 8192.0
        files['design_review_citations.json'] = json.dumps(value)
    elif change == 'review':
        doc = json.loads(files['design_review.json'])
        doc['blockers'][0]['citations'][0]['sha256'] = '0' * 64
        files['design_review.json'] = json.dumps(doc)
    elif change == 'source':
        files['task_contract.md'] += '\nChanged source.'
    else:
        files.pop('task_contract.md')
    with pytest.raises(ProviderError, match='citations'):
        revision_input_packet(files)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_numbered_contract_reaches_actual_reviewer_request(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    packet, contract = design_review_packet(FILES)
    calls = []

    def transport(payload):
        calls.append(payload)
        received = next(m['content'] for m in payload['input'] if m.get('role') == 'user' and packet in m.get('content', ''))
        source = next(f for f in decode_packet(received)['files'] if f['path'] == 'task_contract.md')
        assert source['line_numbered_content'].splitlines(keepends=True)[1] == '2\t' + FILES['task_contract.md'].splitlines(keepends=True)[1]
        assert 'valid input contract' in payload['instructions']
        return tool_response(backend, 'submit_review', {'document': review()}, 'review')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=24, timeout_seconds=600):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'code_reviewer', 'Review the current design.' + packet, tmp_path / 'workers',
            required_artifacts=['review.json'], initial_files=FILES,
            review_scope='fresh_design', review_input_contract=contract)
    assert provider.request_count == len(calls) == 1
    assert result.audit['design_review']['input_contract'] == contract
    assert result.audit['design_review']['deliveries'][0]['understanding_verified'] is False
