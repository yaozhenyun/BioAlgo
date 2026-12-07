"""C17 visualization corrections and exact brief-to-source mapping, no live models."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo.provider import ProviderError, parse_json_action
from bioalgo.visualization_contract import CONTRACT_VERSION, NARRATIVE_SECTIONS, interpretation_prompt
from bioalgo.visualization_submission import (
    VisualizationSubmissionError, bind_visualization_references, prepare_visualization_submission)
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, bound_tools

FIXTURE = Path(__file__).parent / 'fixtures/visualization_c17'


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def narrative(first):
    return '\n\n'.join('## ' + heading + '\n' + (first if i == 0 else 'No additional evidence claim.')
                       for i, heading in enumerate(NARRATIVE_SECTIONS))


def packet():
    return json.dumps({'figure_contract_version': CONTRACT_VERSION, 'candidate_id': 'fixture',
        'coverage_summary': {'real_cases': 2},
        'measured_summary': {'real': [{'id': 'case-7', 'metrics': {'candidate': {'PCC': 0.0}}}]},
        'figure_inventory': [{'id': 'figure-3', 'type': 'accuracy'}]})


def test_numeric_reference_and_identity_errors_are_located_together():
    body = '中文 P5\r\n' + '{{evidence:/measured_summary/real/99/metrics/candidate/PCC}}\r\n[[case:missing]]'
    with pytest.raises(VisualizationSubmissionError) as caught:
        bind_visualization_references(body, packet())
    errors = caught.value.errors
    assert [(e['line'], e['column']) for e in errors] == [(1, 5), (2, 1), (3, 1)]
    assert 'Unbound numeric' in errors[0]['reason']
    assert 'does not exist' in errors[1]['reason']
    assert 'Unknown case' in errors[2]['reason']
    assert caught.value.error_count == 3 and caught.value.omitted_count == 0


def test_diagnostic_is_bounded_but_never_partially_accepts():
    with pytest.raises(VisualizationSubmissionError) as caught:
        bind_visualization_references('数字 2\n' * 80, packet())
    assert len(caught.value.errors) == 32
    assert caught.value.error_count == 80 and caught.value.omitted_count == 48
    assert 'additional errors omitted' in str(caught.value)
    with pytest.raises(VisualizationSubmissionError, match='At most 512'):
        bind_visualization_references('[[case:case-7]]' * 513, packet())


def test_valid_references_keep_original_values_and_no_diagnostics():
    text = narrative('[[case:case-7]] in [[figure:figure-3]] has {{evidence:/measured_summary/real/0/metrics/candidate/PCC}} in log2 units.')
    rendered, receipt = prepare_visualization_submission(text, packet())
    assert receipt['references'][-1]['value'] == 0.0
    assert 'Case case-7' in rendered and 'Figure figure-3' in rendered


def test_recorded_c17_rejected_json_is_never_salvaged_but_all_template_errors_are_visible():
    raw = (FIXTURE / 'rejected-response.txt').read_text()
    proof = json.loads((FIXTURE / 'provenance.json').read_text())
    assert digest(raw) == proof['rejected_response_sha256']
    with pytest.raises(ProviderError):
        parse_json_action(raw)
    # Read-only diagnosis of an extracted prefix is not runtime acceptance.
    prefix, end = json.JSONDecoder().raw_decode(raw)
    assert raw[end:] == '"}'
    content = prefix['arguments']['content']
    with pytest.raises(VisualizationSubmissionError) as caught:
        prepare_visualization_submission(content, (FIXTURE / 'report-context.json').read_text())
    assert sum('Unbound numeric' in e['reason'] for e in caught.value.errors) == 4
    assert sum(e['reason'].startswith('Evidence') for e in caught.value.errors) == 4
    assert caught.value.error_count == 8


def test_every_brief_row_and_vector_maps_to_exact_original_scalar():
    raw = (FIXTURE / 'report-context.json').read_text()
    data = json.loads(raw)
    before = deepcopy(data)
    text = interpretation_prompt(raw)
    assert len(text) < 16000
    serialized = text.split('Direct bounded evidence summary: ', 1)[1]
    assert len(serialized) <= 14500
    brief = json.loads(serialized)
    assert (brief['real_measured']['included'], brief['paired_he']['included'],
            brief['simulation_measured']['included']) == (42, 14, 6)
    assert [r[-1] for r in brief['simulation_measured']['rows']] == [68, 37, 101, 14, 82, 50]
    rules = brief['source_pointer_rules']
    for table, group in [('real_measured', 'real'), ('paired_he', 'paired_he'), ('simulation_measured', 'simulation')]:
        for values in brief[table]['rows']:
            row = dict(zip(brief[table]['columns'], values))
            root = rules[table].format(source_index=row['source_index'])
            original = data['measured_summary'][group][row['source_index']]
            assert row['id'] == original['id']
            for field in ('candidate_metrics', 'CopyKAT_metrics', 'delta_metrics_with_minus_without', 'coverage_negative'):
                if field not in row:
                    continue
                columns = (brief[table]['coverage_negative_columns'] if field == 'coverage_negative' else brief['metric_columns'])
                for name, value in zip(columns, row[field]):
                    pointer = root + rules[field].format(metric=name, field=name)
                    _, refs = bind_visualization_references('{{evidence:' + pointer + '}}', raw)
                    assert refs[0]['value'] == value
                    assert refs[0]['context']['id'] == row['id']
    assert data == before


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_normal_eight_request_budget_keeps_three_submission_attempts_in_same_session(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    raw = packet()
    bad = narrative('Case P7 {{evidence:/coverage_summary/missing}}')
    good = narrative('[[case:case-7]]: {{evidence:/coverage_summary/real_cases}}')
    calls = []

    def transport(payload):
        calls.append(payload)
        n = len(calls)
        tools = bound_tools(payload, backend)
        if n <= 5:
            assert 'read_json' in tools
            return tool_response(backend, 'read_json',
                {'file_path': '/report_context.json', 'pointers': ['/coverage_summary']}, str(n))
        assert tools == {'submit_visualization'}
        assert 'SUBMISSION RESERVE:' in payload['instructions']
        if n > 6:
            instructions = payload['instructions']
            assert 'VISUALIZATION CORRECTION REQUIRED' in instructions
            assert 'Unbound numeric' in instructions and 'does not exist' in instructions
            previous_templates = []
            for message in payload['input']:
                if backend == 'native' and message.get('type') == 'function_call' and message.get('name') == 'submit_visualization':
                    previous_templates.append(json.loads(message['arguments'])['content'])
                elif backend == 'json_action' and message.get('role') == 'assistant':
                    action = json.loads(message['content'])
                    if action.get('tool') == 'submit_visualization':
                        previous_templates.append(action['arguments']['content'])
            assert previous_templates and previous_templates[-1] == bad
            assert not list((tmp_path / 'workers').rglob('visualization.md'))
            retained = list((tmp_path / 'workers').glob('*/diagnostics/rejected-reader/*.txt'))
            assert len(retained) == 1 and retained[0].read_text() == bad
        return tool_response(backend, 'submit_visualization', {'content': bad if n < 8 else good}, str(n))

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('visualization_agent', max_requests=8, timeout_seconds=180):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'visualization_agent', 'Interpret.', tmp_path / 'workers',
            required_artifacts=['visualization.md'], initial_files={'report_context.json': raw})
    assert provider.request_count == len(calls) == 8
    directory = Path(result.workspace)
    assert len(list((tmp_path / 'workers').glob('session_*'))) == 1
    assert (directory / 'visualization-template.md').read_text() == good
    assert (directory / 'report_context.json').read_text() == raw
    checks = [v for entry in result.audit['effective_model_bindings']
              for v in entry.get('visualization_submission_validation', [])]
    assert [v['accepted'] for v in checks] == [False, False, True]
    for record in checks[:2]:
        assert record['rejected_template']['accepted_artifact'] is False
        assert record['rejected_template']['sha256'] == digest(bad)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_repeated_invalid_templates_keep_budget_and_all_unaccepted_state(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    raw = packet()
    text = narrative('Raw 9')
    monkeypatch.setattr(provider, '_transport', lambda payload:
        tool_response(backend, 'submit_visualization', {'content': text}, 'invalid'))
    with pytest.raises(ProviderError) as caught:
        with provider.role_budget('visualization_agent', max_requests=8, timeout_seconds=180):
            DeepAgentsWorker(provider, backend, explicit_submission=True).run(
                'visualization_agent', 'Interpret.', tmp_path / 'workers',
                required_artifacts=['visualization.md'], initial_files={'report_context.json': raw})
    assert caught.value.category == 'role_request_limit'
    assert provider.request_count == 8
    assert not list((tmp_path / 'workers').rglob('visualization.md'))
    assert not list((tmp_path / 'workers').rglob('visualization-template.md'))
    audit = json.loads(next((tmp_path / 'workers').rglob('tool_audit.json')).read_text())
    assert sum(len(e.get('visualization_submission_validation', [])) for e in audit) == 8
    assert next((tmp_path / 'workers').glob('*/diagnostics/rejected-reader/*.txt')).read_text() == text
