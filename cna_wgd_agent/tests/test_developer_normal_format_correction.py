"""Completed developer JSON errors are model-corrected in the same bounded graph."""
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo.provider import ProviderError
from test_analysis_submission import provider_for, text_response, tool_response, bound_tools
from test_developer_submission_budget import run_developer, GOOD_SOURCE, BAD_SOURCE, DESIGN

B2_REJECTIONS = [
    ('{"tool":"ls","arguments":{"path":"/"}}}', '32b715a1d5237abdd9bff4feeb543a9f36fe335b0c791bed71cb83ea9ca0b727'),
    ("I'll start by reading the task files.", '119c674b8d28599676730a0cf753941babba7b69a8136b72f8953fb456300e98'),
    ('{"tool":"grep","pattern":"baseline","path":"candidate.py","output_mode":"content"}',
     'c220f6d1cef6053adf0304da531e3bf4717dda15896a832de9cc1139e44a7e84'),
    ('{"tool":"ls","arguments":{"path":"/"}}}\n', 'f355f6e779be8ea1d7484055a79a07523946106200b65f149480d89fecb0d6f4'),
]


@pytest.mark.parametrize('raw,expected_sha', B2_REJECTIONS, ids=['extra-brace','prose','root-arguments','extra-brace-newline'])
def test_b2_raw_is_not_executed_and_model_repair_keeps_history_without_tool_replay(
        tmp_path, monkeypatch, raw, expected_sha):
    assert hashlib.sha256(raw.encode()).hexdigest() == expected_sha
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        assert not bound_tools(payload, 'json_action') & {'execute', 'task'}
        if len(calls) == 1:
            return tool_response('json_action', 'read_file', {'file_path':'/candidate.py'}, 'read-first')
        if len(calls) == 2:
            return tool_response('json_action', 'edit_file', {'file_path':'/candidate.py',
                'old_string':'value = 1', 'new_string':'value = 2'}, 'edit-once')
        if len(calls) == 3:
            return text_response(raw)
        assert sum(item.get('role') == 'assistant' and item.get('content') == raw
                   for item in payload['input']) == 1
        if len(calls) == 4:
            assert 'previous response was not executed' in payload['input'][-1]['content']
            assert {'read_file','edit_file','submit_candidate'} <= bound_tools(payload, 'json_action')
            return tool_response('json_action', 'read_file', {'file_path':'/candidate.py'}, 'read-corrected')
        assert len(calls) == 5
        assert 'value = 2' in json.dumps(payload['input'])
        return tool_response('json_action', 'submit_candidate', {}, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('developer', max_requests=48, timeout_seconds=1800):
        result = run_developer(provider, 'json_action', tmp_path,
                              {'candidate.py':GOOD_SOURCE, 'design.md':DESIGN})
    assert provider.request_count == 5 and len(list((tmp_path/'workers').glob('session_*'))) == 1
    assert Path(result.workspace,'candidate.py').read_text() == GOOD_SOURCE.replace('value = 1','value = 2')
    entries = result.audit['effective_model_bindings']
    returned = [name for entry in entries for name in entry['returned_tools']]
    assert returned == ['read_file','edit_file','read_file','submit_candidate']
    corrections = [v for e in entries for v in e.get('developer_format_corrections',[])]
    assert len(corrections) == 1 and corrections[0]['remaining_requests'] == 45
    assert corrections[0]['rejected_response_sha256'] == expected_sha
    assert corrections[0]['rejected_action_executed'] is False
    diagnostic, = [v for e in entries for v in e.get('developer_json_response_diagnostics',[])]
    assert Path(result.workspace,diagnostic['rejected_response']['path']).read_text() == raw
    assert diagnostic['model_completion'] == 'completed' and diagnostic['developer_phase'] is None
    assert len({row['role_budget']['id'] for row in provider.records if row['event']=='request_start'}) == 1


def test_45_normal_format_corrections_preserve_final_precheck_repair_and_submit(tmp_path, monkeypatch):
    provider = provider_for(tmp_path, monkeypatch)
    calls = []
    raw = '{"tool":"ls","arguments":{"path":"/"}}}'
    def transport(payload):
        calls.append(payload)
        index = len(calls)
        assert index <= 48
        if index <= 45:
            assert {'read_file','edit_file','submit_candidate'} <= bound_tools(payload,'json_action')
            return text_response(raw)
        assert sum(item.get('role') == 'assistant' and item.get('content') == raw
                   for item in payload['input']) == 45
        if index == 46:
            assert bound_tools(payload,'json_action') == {'submit_candidate'}
            return tool_response('json_action','submit_candidate',{'design_content':DESIGN},'precheck')
        if index == 47:
            assert bound_tools(payload,'json_action') == {'repair_candidate_files','submit_candidate'}
            assert 'SyntaxError' in json.dumps(payload['input'])
            return tool_response('json_action','repair_candidate_files',
                {'candidate_edits':[{'old_string':'value = )','new_string':'value = 1'}]},'repair')
        assert bound_tools(payload,'json_action') == {'submit_candidate'}
        return tool_response('json_action','submit_candidate',{},'submit')
    monkeypatch.setattr(provider,'_transport',transport)
    with provider.role_budget('developer',max_requests=48,timeout_seconds=1800):
        result = run_developer(provider,'json_action',tmp_path,{'candidate.py':BAD_SOURCE})
    assert provider.request_count == 48
    assert Path(result.workspace,'candidate.py').read_text() == GOOD_SOURCE
    assert Path(result.workspace,'design.md').read_text() == DESIGN
    entries = result.audit['effective_model_bindings']
    corrections = [v for e in entries for v in e.get('developer_format_corrections',[])]
    assert [v['number'] for v in corrections] == list(range(1,46))
    reserves = [v for e in entries for v in e['submission_reserve']]
    assert [v['remaining_requests'] for v in reserves] == list(range(48,0,-1))
    assert [v['developer_phase'] for v in reserves[-6:]] == ['close']*3+['submit','repair','submit']
    assert [v['attempt'] for v in reserves] == [0]*48
    assert len(list((tmp_path/'workers').glob('session_*'))) == 1


def test_format_corrections_cannot_make_a_49th_request_or_submit_draft_files(tmp_path, monkeypatch):
    provider = provider_for(tmp_path,monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        assert len(calls) <= 48
        return text_response('Unsubmitted developer draft.')
    monkeypatch.setattr(provider,'_transport',transport)
    with provider.role_budget('developer',max_requests=48,timeout_seconds=1800):
        with pytest.raises(ProviderError) as caught:
            run_developer(provider,'json_action',tmp_path,{'candidate.py':GOOD_SOURCE,'design.md':DESIGN})
    # The existing final three-request correction guard can stop on the final
    # completed failure; it must never be weakened into an extra physical call.
    assert caught.value.category in {'model_output','role_request_limit'}
    assert provider.request_count == len(calls) == 48
    assert not list(tmp_path.rglob('worker_result.json'))
    assert next(tmp_path.rglob('candidate.py')).read_text() == GOOD_SOURCE
    assert len(list((tmp_path/'workers').glob('session_*'))) == 1


def test_normal_format_correction_shares_original_developer_deadline(tmp_path,monkeypatch):
    provider = provider_for(tmp_path,monkeypatch)
    calls = []
    def transport(payload):
        calls.append(payload)
        provider._role_budget.started -= 1801
        return text_response('Completed draft with no action.')
    monkeypatch.setattr(provider,'_transport',transport)
    with pytest.raises(ProviderError) as caught:
        with provider.role_budget('developer',max_requests=48,timeout_seconds=1800):
            run_developer(provider,'json_action',tmp_path,{'candidate.py':GOOD_SOURCE,'design.md':DESIGN})
    assert caught.value.category == 'role_deadline'
    assert provider.request_count == len(calls) == 1
    assert not list(tmp_path.rglob('worker_result.json'))


def test_rejected_developer_history_survives_graph_reentry_and_is_readable_under_cap(tmp_path, monkeypatch):
    from bioalgo.worker_context import request_characters
    provider = provider_for(tmp_path, monkeypatch)
    old = 'OLD_REJECTED_DEVELOPER_MARKER ' + ('x' * 999 + chr(10)) * 100
    latest = 'LATEST_REJECTION_MUST_REMAIN_DIRECT ' + 'y' * 40000
    source = GOOD_SOURCE + '\n# ' + 'z' * 40000 + '\n'
    # Source uses actual newlines, not backslash escapes.
    source = source.replace('\\n', '\n')
    calls = []
    archived = []

    def transport(payload):
        calls.append(payload)
        index = len(calls)
        assert request_characters(payload['input'], payload['instructions'], payload.get('tools')) <= 180000
        if index == 1:
            return text_response(old)
        if index == 2:
            assert any(item.get('content') == old for item in payload['input'])
            return tool_response('json_action', 'write_file',
                                 {'file_path': '/candidate.py', 'content': source}, 'write-once')
        if index == 3:
            return text_response(latest)
        refs = [json.loads(item['content'])['_bioalgo_rejected_developer_reference']
                for item in payload['input'] if item.get('role') == 'assistant'
                and item.get('content', '').startswith('{"_bioalgo_rejected_developer_reference":')]
        assert len(refs) == 1
        ref = refs[0]
        assert ref['sha256'] == hashlib.sha256(old.encode()).hexdigest()
        assert ref['provider_request_count'] == 1
        assert ref['read_tool_available'] is True
        assert ref['rejected_action_executed'] is False
        assert any(item.get('content') == latest for item in payload['input'])
        assert not any(item.get('content') == old for item in payload['input'])
        assert source in '\n'.join(item.get('content', '') for item in payload['input']).replace('\\n', '\n')
        archived.append(ref)
        if index == 4:
            return tool_response('json_action', 'read_file',
                {'file_path': '/' + ref['path'], 'offset': 0, 'limit': 1}, 'read-archive')
        assert index == 5
        return tool_response('json_action', 'submit_candidate', {}, 'submit')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('developer', max_requests=48, timeout_seconds=1800):
        result = run_developer(provider, 'json_action', tmp_path, {'design.md': DESIGN})
    assert provider.request_count == len(calls) == 5
    assert Path(result.workspace, 'candidate.py').read_text() == source
    assert Path(result.workspace, archived[0]['path']).read_text() == old
    entries = result.audit['effective_model_bindings']
    assert [name for e in entries for name in e['returned_tools']] == [
        'write_file', 'read_file', 'submit_candidate']
    assert any(v.get('routed_rejected_developer') == 1
               for e in entries for v in e.get('context_transport', []))
