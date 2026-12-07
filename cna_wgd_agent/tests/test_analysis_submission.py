"""Installed Deep Agents graph with fake transport; no model or candidate jobs."""
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo.provider import Provider, ProviderError
from bioalgo.workers import DeepAgentsWorker


ALLOWED_TOOLS = {'ls', 'read_file', 'glob', 'grep', 'submit_analysis'}
REFERENCES = {
    'candidate.py': '# CANDIDATE_FIXTURE_MARKER\n',
    'design.md': 'Frozen design fixture; no scientific result.\n',
    'baseline.py': '# Frozen baseline fixture\n',
}
REPORT = 'Fixture analysis: 2 of 3 planned observations defined; cause remains unverified.\n'


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_campaign_analyst_reads_history_and_feedback_without_write_tools(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch, request_limit=3)
    initial = dict(REFERENCES, **{
        'archive.json': json.dumps([{'id': 'prior', 'consumed_validation': {'qualified': False}}]),
        'feedback.json': json.dumps({'per_seed': {'306007': {'qualified': False}}}),
    })
    reads = ['archive.json', 'feedback.json']
    calls = []

    def transport(payload):
        calls.append(payload)
        assert bound_tools(payload, backend) == ALLOWED_TOOLS
        for name in reads[:len(calls) - 1]:
            assert initial[name] in json.dumps(payload['input']).replace('\\"', '"')
        if len(calls) <= len(reads):
            return tool_response(backend, 'read_file', {'file_path': '/' + reads[len(calls) - 1]}, f'read{len(calls)}')
        return tool_response(backend, 'submit_analysis', {'content': REPORT}, 'submit')

    monkeypatch.setattr(provider, '_transport', transport)
    result = DeepAgentsWorker(provider, backend).run(
        'performance_analyst', 'Read history and feedback, then submit analysis.',
        tmp_path / 'workers', required_artifacts=['analysis.md'], initial_files=initial)
    workspace = Path(result.workspace)
    assert (workspace / 'analysis.md').read_text() == REPORT
    assert result.audit['requests_used'] == 3
    for name, content in initial.items():
        assert (workspace / name).read_text() == content


def test_analyst_still_rejects_unapproved_initial_files(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='read-only'):
        DeepAgentsWorker(provider, 'native').run(
            'performance_analyst', 'Analyze.', tmp_path / 'workers',
            required_artifacts=['analysis.md'], initial_files={'unapproved.json': '{}'})
    assert provider.request_count == 0


def text_response(text):
    return {'status': 'completed', 'model': 'fixture', 'output': [
        {'type': 'message', 'role': 'assistant', 'content': [
            {'type': 'output_text', 'text': text}]}], 'usage': {'total_tokens': 5}}


def tool_response(backend, name, arguments, call_id='call1'):
    if backend == 'json_action':
        return text_response(json.dumps({'tool': name, 'arguments': arguments}))
    return {'status': 'completed', 'model': 'fixture', 'output': [
        {'type': 'function_call', 'name': name, 'call_id': call_id,
         'arguments': json.dumps(arguments)}], 'usage': {'total_tokens': 5}}


def prose_response(mode):
    prose = 'UNSUBMITTED_PROSE_MUST_NOT_BECOME_ANALYSIS'
    return text_response(json.dumps({'final': prose}) if mode == 'json_final' else prose)


def bound_tools(payload, backend):
    if backend == 'native':
        return {tool['name'] for tool in payload['tools']}
    tools = json.loads(payload['instructions'].split('Available tools:\n', 1)[1])
    return {tool.get('function', tool)['name'] for tool in tools}


def provider_for(tmp_path, monkeypatch, request_limit=None):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    return Provider(tmp_path / 'requests.jsonl', request_limit=request_limit, max_retries=0)


def run_analyst(provider, backend, tmp_path, **kwargs):
    return DeepAgentsWorker(provider, backend).run(
        'performance_analyst', 'Inspect supplied references and submit analysis.md.',
        tmp_path / 'workers', required_artifacts=['analysis.md'],
        initial_files=REFERENCES, **kwargs)


def assert_report(result, content=REPORT):
    workspace = Path(result.workspace)
    assert (workspace / 'analysis.md').read_text(encoding='utf-8') == content
    assert result.audit['completion_basis'] == 'analysis_artifact_submission'
    assert len(result.artifacts) == 1
    assert result.artifacts[0]['path'] == str(workspace / 'analysis.md')
    assert result.artifacts[0]['sha256'] == hashlib.sha256(content.encode('utf-8')).hexdigest()
    for name, reference in REFERENCES.items():
        assert (workspace / name).read_text(encoding='utf-8') == reference
    assert {path.name for path in workspace.iterdir()} == {
        *REFERENCES, 'analysis.md', 'worker_result.json', 'tool_audit.json'}


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_analyst_direct_submission_ends_real_graph_without_extra_request(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch, request_limit=1)
    calls = []

    def transport(payload):
        calls.append(payload)
        assert bound_tools(payload, backend) == ALLOWED_TOOLS
        assert 'read-only references' in payload['instructions']
        if backend == 'native':
            assert payload.get('tool_choice') is None
        return tool_response(backend, 'submit_analysis', {'content': REPORT})

    monkeypatch.setattr(provider, '_transport', transport)
    result = run_analyst(provider, backend, tmp_path)
    assert_report(result)
    assert provider.request_count == len(calls) == result.audit['requests_used'] == 1


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('read_count', [1, 3], ids=['one_read', 'three_reads'])
def test_analyst_can_read_reference_then_submit(tmp_path, monkeypatch, backend, read_count):
    provider = provider_for(tmp_path, monkeypatch, request_limit=read_count + 1)
    reference_names = ['candidate.py', 'design.md', 'baseline.py'][:read_count]
    calls = []

    def transport(payload):
        calls.append(payload)
        assert bound_tools(payload, backend) == ALLOWED_TOOLS
        assert not list((tmp_path / 'workers').rglob('analysis.md'))
        if backend == 'native':
            assert payload.get('tool_choice') is None
        for index, name in enumerate(reference_names[:len(calls) - 1], start=1):
            assert REFERENCES[name].strip() in json.dumps(payload['input'])
            if backend == 'native':
                assert any(item.get('type') == 'function_call_output' and item.get('call_id') == f'read{index}'
                           for item in payload['input'])
        if len(calls) <= read_count:
            return tool_response(backend, 'read_file',
                {'file_path': '/' + reference_names[len(calls) - 1]}, f'read{len(calls)}')
        return tool_response(backend, 'submit_analysis', {'content': REPORT}, 'submit1')

    monkeypatch.setattr(provider, '_transport', transport)
    result = run_analyst(provider, backend, tmp_path)
    assert_report(result)
    assert provider.request_count == len(calls) == read_count + 1


@pytest.mark.parametrize('mode', ['native', 'json_final', 'json_raw'])
def test_prose_after_read_gets_explicit_submission_correction(tmp_path, monkeypatch, mode):
    backend = 'native' if mode == 'native' else 'json_action'
    provider = provider_for(tmp_path, monkeypatch, request_limit=3)
    calls = []

    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path / 'workers').rglob('analysis.md'))
        if len(calls) == 1:
            return tool_response(backend, 'read_file', {'file_path': '/candidate.py'}, 'read1')
        if len(calls) == 2:
            assert 'CANDIDATE_FIXTURE_MARKER' in json.dumps(payload['input'])
            return prose_response(mode)
        assert 'submit_analysis' in payload['input'][-1]['content']
        assert 'UNSUBMITTED_PROSE_MUST_NOT_BECOME_ANALYSIS' in json.dumps(payload['input'])
        if backend == 'native':
            assert payload['tool_choice'] == {'type': 'function', 'name': 'submit_analysis'}
        else:
            assert '{"tool":"submit_analysis"' in payload['input'][-1]['content']
        return tool_response(backend, 'submit_analysis', {'content': REPORT}, 'submit1')

    monkeypatch.setattr(provider, '_transport', transport)
    result = run_analyst(provider, backend, tmp_path)
    assert_report(result)
    assert provider.request_count == len(calls) == 3
    assert provider.summary()['reported_token_usage']['total_tokens'] == 15


@pytest.mark.parametrize('mode', ['native', 'json_final', 'json_raw'])
def test_continuous_prose_fails_after_two_corrections_without_creating_report(tmp_path, monkeypatch, mode):
    backend = 'native' if mode == 'native' else 'json_action'
    provider = provider_for(tmp_path, monkeypatch, request_limit=None)
    calls = []

    def transport(payload):
        calls.append(payload)
        assert len(calls) <= 3
        assert not list((tmp_path / 'workers').rglob('analysis.md'))
        if len(calls) > 1 and backend == 'native':
            assert payload['tool_choice'] == {'type': 'function', 'name': 'submit_analysis'}
        return prose_response(mode)

    monkeypatch.setattr(provider, '_transport', transport)
    with pytest.raises(ProviderError, match='after two corrections') as caught:
        run_analyst(provider, backend, tmp_path)
    assert caught.value.category == 'model_output'
    assert provider.request_count == len(calls) == 3
    assert provider.summary()['reported_token_usage']['total_tokens'] == 15
    assert not list((tmp_path / 'workers').rglob('analysis.md'))
    assert not list((tmp_path / 'workers').rglob('worker_result.json'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('content', ['', ' \n\t', '\U0001f9ec' * 64001, None, 42],
                         ids=['empty', 'whitespace', 'utf8_oversize', 'null', 'integer'])
def test_invalid_analysis_content_cannot_register_an_artifact(tmp_path, monkeypatch, backend, content):
    provider = provider_for(tmp_path, monkeypatch, request_limit=3)
    monkeypatch.setattr(provider, '_transport', lambda payload: tool_response(
        backend, 'submit_analysis', {'content': content}))
    with pytest.raises(ProviderError) as caught:
        run_analyst(provider, backend, tmp_path)
    assert caught.value.category == 'model_output'
    assert not list((tmp_path / 'workers').rglob('analysis.md'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_analysis_limit_counts_utf8_bytes_and_accepts_exact_boundary(tmp_path, monkeypatch, backend):
    content = '\U0001f9ec' * 64000
    assert len(content.encode('utf-8')) == 256000
    provider = provider_for(tmp_path, monkeypatch, request_limit=1)
    monkeypatch.setattr(provider, '_transport', lambda payload: tool_response(
        backend, 'submit_analysis', {'content': content}))
    result = run_analyst(provider, backend, tmp_path)
    assert_report(result, content)
    assert result.artifacts[0]['bytes'] == 256000


@pytest.mark.parametrize('required', [[], ['review.json'], ['analysis.md', 'extra.md'],
                                   ['analysis.md', 'analysis.md'], ['../analysis.md']])
def test_analyst_requires_exact_analysis_artifact_before_any_request(tmp_path, monkeypatch, required):
    provider = provider_for(tmp_path, monkeypatch)
    monkeypatch.setattr(provider, '_transport', lambda _: pytest.fail('Invalid contract reached provider'))
    with pytest.raises(ValueError):
        DeepAgentsWorker(provider).run('performance_analyst', 'Fixture', tmp_path / 'workers',
            required_artifacts=required, initial_files=REFERENCES)
    assert provider.request_count == 0
    assert not list((tmp_path / 'workers').rglob('analysis.md'))


@pytest.mark.parametrize('name', ['analysis.md', 'extra.py', '../candidate.py', '/candidate.py'])
def test_initial_files_cannot_prefill_analysis_or_add_inputs(tmp_path, monkeypatch, name):
    provider = provider_for(tmp_path, monkeypatch)
    monkeypatch.setattr(provider, '_transport', lambda _: pytest.fail('Invalid input reached provider'))
    with pytest.raises(ValueError):
        DeepAgentsWorker(provider).run('performance_analyst', 'Fixture', tmp_path / 'workers',
            required_artifacts=['analysis.md'], initial_files={**REFERENCES, name: 'Unapproved input'})
    assert provider.request_count == 0
    assert not list((tmp_path / 'workers').rglob('analysis.md'))


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_unavailable_write_action_cannot_mutate_reference(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch, request_limit=1)
    monkeypatch.setattr(provider, '_transport', lambda payload: tool_response(
        backend, 'write_file', {'file_path': '/candidate.py', 'content': 'REPLACED'}))
    with pytest.raises(ProviderError) as caught:
        run_analyst(provider, backend, tmp_path)
    assert caught.value.category == 'model_output'
    copies = list((tmp_path / 'workers').rglob('candidate.py'))
    assert len(copies) == 1
    assert copies[0].read_text(encoding='utf-8') == REFERENCES['candidate.py']
    assert not list((tmp_path / 'workers').rglob('analysis.md'))


@pytest.mark.parametrize('extra_tool', ['read_file', 'submit_analysis'])
def test_mixed_or_duplicate_submission_is_corrected_before_any_write(tmp_path, monkeypatch, extra_tool):
    provider = provider_for(tmp_path, monkeypatch, request_limit=2)
    calls = []

    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path / 'workers').rglob('analysis.md'))
        if len(calls) == 1:
            response = tool_response('native', 'submit_analysis', {'content': 'DO_NOT_SAVE'}, 'submit1')
            args = {'file_path': '/candidate.py'} if extra_tool == 'read_file' else {'content': 'ALSO_DO_NOT_SAVE'}
            response['output'] += tool_response('native', extra_tool, args, 'extra1')['output']
            return response
        assert payload['tool_choice'] == {'type': 'function', 'name': 'submit_analysis'}
        return tool_response('native', 'submit_analysis', {'content': REPORT}, 'submit2')

    monkeypatch.setattr(provider, '_transport', transport)
    result = run_analyst(provider, 'native', tmp_path)
    assert_report(result)
    assert provider.request_count == len(calls) == 2


@pytest.mark.parametrize("backend", ["native", "json_action"])
def test_strict_analyst_can_read_bound_evaluator_sources_without_mutation(tmp_path, monkeypatch, backend):
    from bioalgo.copykat_campaign import analysis_metric_sources
    provider=provider_for(tmp_path,monkeypatch,request_limit=8)
    packet=analysis_metric_sources()
    calls=[]
    def transport(payload):
        calls.append(payload)
        assert not ({"write_file", "edit_file", "execute"} & bound_tools(payload,backend))
        if len(calls)==1:
            return tool_response(backend,"read_file",{"file_path":"/evaluation_metric_sources.json"},"read")
        assert "negative_altered_fraction" in json.dumps(payload["input"])
        return tool_response(backend,"submit_analysis",{"content":REPORT},"submit")
    monkeypatch.setattr(provider,"_transport",transport)
    result=DeepAgentsWorker(provider,backend,explicit_submission=True).run(
        "performance_analyst","Read evaluator definitions before diagnosing metrics.",tmp_path/"workers",
        required_artifacts=["analysis.md"],initial_files={**REFERENCES,"evaluation_metric_sources.json":packet})
    assert Path(result.workspace,"evaluation_metric_sources.json").read_text()==packet
    assert result.audit["requests_used"]==2
