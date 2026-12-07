"""Actual worker-graph transport for immutable-base idea revisions; fake model only."""
import copy
import hashlib
import json
from pathlib import Path

import pytest
from bioalgo.denovo_campaign import validate_design
from bioalgo.provider import Provider, ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import tool_response, text_response
from test_idea_revision_submission import design, SOURCES
from test_research_edit_submission import texts


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def base_and_inputs():
    base = json.dumps(design(), ensure_ascii=False, indent=2) + '\n'
    return base, {'previous_design.json': base, 'contract.md': 'Frozen complete contract S1 and S2 limits.',
                  'sources/index.json': json.dumps(sorted(SOURCES))}


def provider(tmp_path, monkeypatch, transport):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    result = Provider(tmp_path / 'requests.jsonl', request_limit=None, max_retries=0)
    monkeypatch.setattr(result, '_transport', transport)
    return result


def run_model(model, tmp_path, inputs, backend='json_action'):
    return DeepAgentsWorker(model, backend, explicit_submission=True).run(
        'idea_generator', 'Revise the model-owned previous design while preserving all frozen criteria.',
        tmp_path / 'workers', required_artifacts=['design-proposal.json'], initial_files=inputs)


def tool_schema(payload, backend):
    items = payload['tools'] if backend == 'native' else json.JSONDecoder().raw_decode(
        payload['instructions'].split('Available tools:\n', 1)[1])[0]
    functions = [item.get('function', item) for item in items]
    return next(item['parameters'] for item in functions if item['name'] == 'submit_ideas')


def test_malformed_full_response_then_model_revision_on_last_request(tmp_path, monkeypatch):
    base, inputs = base_and_inputs()
    digest = hashlib.sha256(base.encode()).hexdigest()
    replacement = 'Model revision α: preserve bins, source assumptions, uncertainty and falsifiable controls.'
    malformed = encoded({'tool': 'submit_ideas', 'arguments': {'document': design()}})[:-1]
    calls = []
    def transport(payload):
        calls.append(copy.deepcopy(payload))
        assert digest in payload['instructions']
        schema = tool_schema(payload, 'json_action')
        assert {'base_sha256', 'edits'} <= set(schema['properties'])
        if len(calls) == 1:
            return text_response(malformed)
        assert len(calls) == 2 and malformed in texts(payload['input'])
        assert 'base_sha256' in payload['instructions'] and 'SUBMISSION RESERVE: 1' in payload['instructions']
        return tool_response('json_action', 'submit_ideas', {'base_sha256': digest,
            'edits': [{'path': '/specification/objective', 'value': replacement}]}, 'repair')
    model = provider(tmp_path, monkeypatch, transport)
    with model.role_budget('idea_generator', max_requests=2, timeout_seconds=600):
        result = run_model(model, tmp_path, inputs)
    assert model.request_count == len(calls) == 2
    folder = Path(result.workspace)
    expected = design()
    expected['specification']['objective'] = replacement
    saved = json.loads((folder / 'design-proposal.json').read_text())
    assert saved == expected and validate_design(saved, SOURCES) == expected
    for name, content in inputs.items():
        assert (folder / name).read_bytes() == content.encode('utf-8')
    rejected = list((folder / 'diagnostics/rejected-reader').glob('*.txt'))
    assert len(rejected) == 1 and rejected[0].read_bytes() == malformed.encode('utf-8')
    records = json.loads((folder / 'tool_audit.json').read_text())
    revisions = [item for row in records for item in row.get('design_revision', [])]
    assert len(revisions) == 1 and revisions[0]['base_sha256'] == digest
    assert any(item.get('remaining_requests') == 1 for row in records for item in row.get('submission_reserve', []))


@pytest.mark.parametrize('backend,with_previous', [('native', True), ('json_action', False)])
def test_native_or_fresh_design_has_no_revision_mode(tmp_path, monkeypatch, backend, with_previous):
    base, inputs = base_and_inputs()
    if not with_previous:
        inputs.pop('previous_design.json')
    calls = []
    def transport(payload):
        calls.append(payload)
        assert 'base_sha256' not in tool_schema(payload, backend)['properties']
        arguments = {'content': encoded(design())} if backend == 'native' else {'document': design()}
        return tool_response(backend, 'submit_ideas', arguments, 'ordinary')
    model = provider(tmp_path, monkeypatch, transport)
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=600):
        result = run_model(model, tmp_path, inputs, backend)
    assert model.request_count == len(calls) == 1
    assert json.loads(Path(result.workspace, 'design-proposal.json').read_text()) == design()


def test_revision_keeps_same_256000_byte_transport_guard(tmp_path, monkeypatch):
    base, inputs = base_and_inputs()
    def transport(payload):
        return tool_response('json_action', 'submit_ideas', {'base_sha256': hashlib.sha256(base.encode()).hexdigest(),
            'edits': [{'path': '/specification/objective', 'value': 'x' * 256001}]}, 'oversize')
    model = provider(tmp_path, monkeypatch, transport)
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=600):
        with pytest.raises(ProviderError) as caught:
            run_model(model, tmp_path, inputs)
    assert caught.value.category == 'model_output' and '256000' in str(caught.value)
    assert model.request_count == 1 and not list(tmp_path.rglob('design-proposal.json'))


def test_revision_transport_does_not_bypass_controller_source_membership(tmp_path, monkeypatch):
    base, inputs = base_and_inputs()
    def transport(payload):
        return tool_response('json_action', 'submit_ideas', {'base_sha256': hashlib.sha256(base.encode()).hexdigest(),
            'edits': [{'path': '/alternatives/0/source_ids/0', 'value': 'UNFROZEN_SOURCE'}]}, 'unbound')
    model = provider(tmp_path, monkeypatch, transport)
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=600):
        result = run_model(model, tmp_path, inputs)
    saved = json.loads(Path(result.workspace, 'design-proposal.json').read_text())
    with pytest.raises(ValueError):
        validate_design(saved, SOURCES)
    assert Path(result.workspace, 'sources/index.json').read_text() == inputs['sources/index.json']


def test_revision_base_is_controller_snapshot_despite_workspace_mutation(tmp_path, monkeypatch):
    base, inputs = base_and_inputs()
    digest = hashlib.sha256(base.encode()).hexdigest()
    frozen_source_text = inputs['sources/index.json']
    mutated = encoded({'workspace': 'not the registered design'})
    def transport(payload):
        previous_path, = (tmp_path / 'workers').rglob('previous_design.json')
        assert previous_path.read_bytes() == base.encode('utf-8')
        previous_path.write_bytes(mutated.encode('utf-8'))
        inputs['previous_design.json'] = mutated
        return tool_response('json_action', 'submit_ideas', {'base_sha256': digest,
            'edits': [{'path': '/specification/objective', 'value': 'Model-authored revised objective'}]}, 'revision')
    model = provider(tmp_path, monkeypatch, transport)
    with model.role_budget('idea_generator', max_requests=1, timeout_seconds=600):
        result = run_model(model, tmp_path, inputs)
    expected = design()
    expected['specification']['objective'] = 'Model-authored revised objective'
    assert json.loads(Path(result.workspace, 'design-proposal.json').read_text()) == expected
    assert Path(result.workspace, 'previous_design.json').read_text() == mutated
    assert Path(result.workspace, 'sources/index.json').read_text() == frozen_source_text
    records = json.loads(Path(result.workspace, 'tool_audit.json').read_text())
    revision, = [item for row in records for item in row.get('design_revision', [])]
    assert revision['base_sha256'] == digest
    assert model.request_count == 1
