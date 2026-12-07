"""Structured reference reads, including the installed Deep Agents tool loop."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from bioalgo.worker_documents import (
    DocumentReadError, JsonReferenceReader, MAX_DOCUMENT_BYTES, MAX_RESULT_BYTES,
    IDENTITY_FIELDS, MAX_IDENTITY_VALUE_BYTES,
    make_json_read_tool,
)


def save_json(tmp_path, value, name='feedback.json'):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    return path


def read(reader, *args, **kwargs):
    raw = reader.read(*args, **kwargs)
    assert len(raw.encode('utf-8')) <= MAX_RESULT_BYTES
    return json.loads(raw)


def test_array_pages_preserve_every_numeric_value_and_continuation(tmp_path):
    values = [index / 7919 for index in range(2_000)]
    path = save_json(tmp_path, {'values': values, 'parent_id': 'candidate-017'})
    reader = JsonReferenceReader(tmp_path, ['feedback.json'])
    page = read(reader, '/feedback.json')
    assert page['type'] == 'object'
    assert page['total'] == 2 and page['next_cursor'] is None
    assert page['complete'] is False and page['page_complete'] is True
    assert page['items'][0]['value_complete'] is False
    assert page['items'][1]['value'] == 'candidate-017'
    assert page['document_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    result, cursor = [], 0
    while cursor is not None:
        page = read(reader, 'feedback.json', '/values', cursor, 1_000_000)
        assert 0 < page['returned'] <= 100
        assert page['returned'] == len(page['items'])
        assert [item['index'] for item in page['items']] == list(range(cursor, cursor + page['returned']))
        result.extend(item['value'] for item in page['items'])
        cursor = page['next_cursor']
    assert result == values


def test_sixty_large_comparison_cases_located_in_two_index_pages_then_one_metric_read(tmp_path):
    scenarios = ['no_cna', 'cna', 'mixed', 'wgd', 'reference_contamination',
                 'transcriptional', 'batch', 'ambient', 'nonidentifiable', 'low_depth']
    cases = []
    for seed in [206003, 306007, 306108]:
        for family in ['empirical_nb', 'empirical_resample']:
            for scenario in scenarios:
                cases.append({'case_id': f'{seed}-{family}-{scenario}', 'seed': seed,
                              'family': family, 'scenario': scenario,
                              'metrics': {'pcc_delta': -0.15394152722980126,
                                          'macro_auc_delta': -0.025909967017764903},
                              'diagnostics': 'Measured detail; not an identity field. ' * 75})
    assert len(cases) == 60
    assert all(2_800 < len(json.dumps(case)) < 3_500 for case in cases)
    save_json(tmp_path, {'cases': cases}, 'comparison.json')
    reader_tool = make_json_read_tool(tmp_path, ['comparison.json'])

    def invoke(**kwargs):
        serialized = reader_tool.invoke({'path': '/comparison.json', **kwargs})
        assert len(serialized.encode('utf-8')) <= MAX_RESULT_BYTES
        return json.loads(serialized)

    first = invoke(pointer='/cases')
    second = invoke(pointer='/cases', cursor=first['next_cursor'])
    assert first['returned'] == 32 and second['returned'] == 28
    assert second['next_cursor'] is None and second['page_complete'] is True
    assert first['complete'] is False and second['complete'] is False
    indexed = first['items'] + second['items']
    for case, item in zip(cases, indexed):
        assert item['value_complete'] is False and 'value' not in item
        assert item['identity'] == {key: case[key] for key in ['case_id', 'seed', 'family', 'scenario']}
        assert 'diagnostics' not in item and 'metrics' not in item
    last = next(item for item in indexed if item['identity']['case_id'] == cases[-1]['case_id'])
    assert last['identity']['scenario'] == 'low_depth'
    measured = invoke(pointer=last['pointer'] + '/metrics')
    assert measured['complete'] is True
    assert {item['key']: item['value'] for item in measured['items']} == cases[-1]['metrics']


def test_identity_descriptors_bound_long_values_and_keep_original_values_addressable(tmp_path):
    values = {key: ('\U0001f9ec"\\' * 120 + 'EXACT_IDENTITY_END') for key in IDENTITY_FIELDS}
    values['details'] = 'NOT_A_WHITELISTED_IDENTITY_VALUE' * 70
    values['metrics'] = {'hidden_from_index': 0.731123456789}
    cases = [dict(values) for _ in range(20)]
    save_json(tmp_path, {'cases': cases})
    reader = JsonReferenceReader(tmp_path, ['feedback.json'])
    cursor, entries, page_count = 0, [], 0
    while cursor is not None:
        page = read(reader, 'feedback.json', '/cases', cursor, 1_000)
        page_count += 1
        assert page['returned'] > 0
        entries.extend(page['items'])
        cursor = page['next_cursor']
    assert len(entries) == len(cases)
    assert page_count >= 2  # The byte cap, rather than limit, forces a continuation.
    for entry in entries:
        assert entry['value_complete'] is False
        assert set(entry['identity']) == set(IDENTITY_FIELDS)
        assert set(entry['identity_truncated_fields']) == set(IDENTITY_FIELDS)
        assert 'NOT_A_WHITELISTED_IDENTITY_VALUE' not in json.dumps(entry)
        assert 'hidden_from_index' not in json.dumps(entry)
        for key, prefix in entry['identity'].items():
            assert values[key].startswith(prefix)
            assert len(json.dumps(prefix, ensure_ascii=True)) <= MAX_IDENTITY_VALUE_BYTES
    case_id = values['case_id']
    tail = read(reader, 'feedback.json', '/cases/19/case_id', len(case_id) - len('EXACT_IDENTITY_END'), 100)
    assert tail['text'] == 'EXACT_IDENTITY_END' and tail['next_cursor'] is None


def test_identity_summary_never_coerces_large_numbers_or_non_scalar_fields(tmp_path):
    case = {'id': {'nested': 'not a scalar'}, 'seed': int('9' * 200), 'family': ['array'],
            'parent_id': None, 'scenario': 'low_depth', 'details': 'x' * 2_000}
    save_json(tmp_path, {'cases': [case]})
    reader = JsonReferenceReader(tmp_path, ['feedback.json'])
    descriptor = read(reader, 'feedback.json', '/cases')['items'][0]
    assert descriptor['identity'] == {'parent_id': None, 'scenario': 'low_depth'}
    assert set(descriptor['identity_omitted_fields']) == {'id', 'seed', 'family'}
    assert read(reader, 'feedback.json', '/cases/0/seed')['value'] == case['seed']


def test_string_pages_have_exact_offsets_despite_unicode_and_escaping(tmp_path):
    text = ('\U0001f9ec"\\\n\t' * 9_000) + 'TAIL_MARKER'
    save_json(tmp_path, {'analysis': text})
    reader = JsonReferenceReader(tmp_path, ['feedback.json'])
    pages, cursor = [], 0
    while cursor is not None:
        page = read(reader, 'feedback.json', '/analysis', cursor, 50_000)
        assert page['type'] == 'string'
        assert page['returned'] == len(page['text'])
        assert page['total'] == len(text)
        pages.append(page['text'])
        cursor = page['next_cursor']
    assert ''.join(pages) == text
    assert page['page_complete'] is True
    assert page['complete'] is False  # The final page alone is not the whole value.


def test_large_nested_values_and_huge_keys_remain_addressable(tmp_path):
    key = 'escaped/~' * 7_000
    value = {'payload': [{'leaf': 'x' * 35_000 + 'EXACT_TAIL', 'metric': 0.12345678912345678}]}
    save_json(tmp_path, {key: value})
    reader = JsonReferenceReader(tmp_path, ['feedback.json'])
    root = read(reader, 'feedback.json')
    entry = root['items'][0]
    assert entry['key_complete'] is False and entry['pointer'] is None
    assert entry['value_complete'] is False
    result = read(reader, 'feedback.json', index_path=[0, 0, 0, 1])
    assert result['value'] == value['payload'][0]['metric']
    assert result['complete'] is True
    assert result['index_path'] == [0, 0, 0, 1] and result['pointer'] is None
    tail = read(reader, 'feedback.json', index_path=[0, 0, 0, 0], cursor=35_000, limit=100)
    assert tail['text'] == 'EXACT_TAIL' and tail['next_cursor'] is None
    chunks, cursor = [], 0
    while cursor is not None:
        key_page = read(reader, 'feedback.json', index_path=[0], key_only=True, cursor=cursor, limit=8_192)
        chunks.append(key_page['text'])
        cursor = key_page['next_cursor']
    assert ''.join(chunks) == key


def test_rfc6901_escaping_and_empty_key_are_exact(tmp_path):
    document = {'a/b~c': {'': [17, {'~1': 19}]}, '': 31}
    save_json(tmp_path, document)
    reader = JsonReferenceReader(tmp_path, ['feedback.json'])
    assert read(reader, 'feedback.json', '/a~1b~0c//0')['value'] == 17
    leaf = read(reader, 'feedback.json', '/a~1b~0c//1/~01')
    assert leaf['value'] == 19 and leaf['pointer'] == '/a~1b~0c//1/~01'
    assert read(reader, 'feedback.json', '/')['value'] == 31


@pytest.mark.parametrize('kwargs', [
    {'pointer': 'not/a/pointer'}, {'pointer': '/rows/~2'}, {'pointer': '/rows/~'},
    {'pointer': '/missing'}, {'pointer': '/rows/-1'}, {'pointer': '/rows/01'},
    {'pointer': '/rows/-'}, {'pointer': '/rows/2'}, {'pointer': '/rows/0/nochild'},
    {'pointer': '/rows/0', 'index_path': [0]}, {'pointer': '/rows', 'cursor': 3},
    {'cursor': -1}, {'cursor': True}, {'limit': 0}, {'limit': False},
    {'index_path': [-1]}, {'index_path': [True]}, {'index_path': [0, 2]},
    {'key_only': True}, {'pointer': '/rows/0', 'key_only': True},
])
def test_invalid_selectors_return_bounded_explicit_errors(tmp_path, kwargs):
    save_json(tmp_path, {'rows': [123, 456]})
    reader = JsonReferenceReader(tmp_path, ['feedback.json'])
    result = read(reader, 'feedback.json', **kwargs)
    assert result['ok'] is False and result['error']
    assert 'value' not in result and 'text' not in result


@pytest.mark.parametrize('path', [
    '../private.json', '/../../private.json', '//etc/private.json', '/etc/passwd',
    'C:/private.json', 'C:\\private.json', 'file:///private.json', 'nested/../feedback.json',
    './feedback.json', 'nested//feedback.json', 'feedback.json\x00', 'candidate.py',
])
def test_malicious_paths_never_read_external_content(tmp_path, path):
    save_json(tmp_path, {'visible': 5})
    reader = JsonReferenceReader(tmp_path, ['feedback.json'])
    result = read(reader, path)
    assert result['ok'] is False
    assert '5' not in json.dumps(result)


def test_allowlist_is_not_extended_by_candidate_files_or_mutation(tmp_path):
    path = save_json(tmp_path, {'metric': 0.375})
    original = path.read_bytes()
    reader = JsonReferenceReader(tmp_path, ['feedback.json'])
    save_json(tmp_path, {'patient_array': ['PRIVATE_PATIENT_DATA']}, 'patient.json')
    save_json(tmp_path, {'metric': 999})
    assert read(reader, 'feedback.json', '/metric')['value'] == 0.375
    assert read(reader, 'patient.json')['ok'] is False
    path.unlink()
    path.symlink_to(tmp_path / 'patient.json')
    selected = read(reader, 'feedback.json', '/metric')
    assert selected['value'] == 0.375
    assert selected['document_sha256'] == hashlib.sha256(original).hexdigest()


@pytest.mark.parametrize('outside', [False, True])
@pytest.mark.parametrize('directory_link', [False, True])
def test_initial_symlinks_rejected_even_if_the_target_stays_inside(tmp_path, outside, directory_link):
    root = tmp_path / 'workspace'
    root.mkdir()
    target_root = tmp_path / 'elsewhere' if outside else root / 'actual'
    target_root.mkdir()
    target = save_json(target_root, {'do_not_read': 'PRIVATE'})
    if directory_link:
        (root / 'linked').symlink_to(target_root, target_is_directory=True)
        relative = 'linked/feedback.json'
    else:
        (root / 'feedback.json').symlink_to(target)
        relative = 'feedback.json'
    with pytest.raises(DocumentReadError):
        JsonReferenceReader(root, [relative])


def test_nonregular_files_cannot_block_the_reader(tmp_path):
    os.mkfifo(tmp_path / 'feedback.json')
    with pytest.raises(DocumentReadError, match='regular file'):
        JsonReferenceReader(tmp_path, ['feedback.json'])


@pytest.mark.parametrize('content', [
    '{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":1e9999}', 'not json',
    '"' + 'x' * MAX_DOCUMENT_BYTES + '"',
])
def test_invalid_or_oversized_initial_files_rejected_without_content_leak(tmp_path, content):
    (tmp_path / 'feedback.json').write_text(content, encoding='utf-8')
    with pytest.raises(DocumentReadError) as error:
        JsonReferenceReader(tmp_path, ['feedback.json'])
    assert len(str(error.value)) < 150
    assert content not in str(error.value)


@pytest.mark.parametrize('value', [{}, [], '', None, 0, False])
def test_empty_and_scalar_values_have_truthful_completeness(tmp_path, value):
    save_json(tmp_path, value)
    reader = JsonReferenceReader(tmp_path, ['feedback.json'])
    page = read(reader, 'feedback.json')
    assert page['complete'] is True and page['page_complete'] is True
    assert page['next_cursor'] is None
    if value is None or type(value) in {bool, int}:
        assert page['value'] == value and page['total'] == 1 and page['returned'] == 1
    else:
        assert page['total'] == 0 and page['returned'] == 0


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_installed_deepagents_reads_long_single_line_json_at_first_middle_and_end(tmp_path, monkeypatch, backend):
    """Exercise the real installed graph and Responses adapter, not a tool mock."""
    from deepagents import create_deep_agent, register_harness_profile, HarnessProfile, GeneralPurposeSubagentProfile
    from deepagents.profiles.harness import harness_profiles
    # Registration unions excluded tools. Keep this fixture's all-read-tools-off
    # profile local so later legacy reader tests retain their normal permissions.
    harness_profiles._ensure_harness_profiles_loaded()
    monkeypatch.setattr(harness_profiles, '_HARNESS_PROFILES', dict(harness_profiles._HARNESS_PROFILES))
    from deepagents.backends import FilesystemBackend
    from langchain_core.tools import tool
    from bioalgo.provider import Provider
    from bioalgo.workers import responses_chat_model

    rows = [{'metric': index / 1_237, 'description': 'bounded measured evidence ' * 3} for index in range(1_000)]
    analysis = 'BEGIN_ANALYSIS ' + 'x' * 85_000 + ' EXACT_ANALYSIS_END'
    path = save_json(tmp_path, {'rows': rows, 'analysis': analysis, 'a/b~c': {'score': 0.123456789}})
    before = path.read_bytes()
    assert 80_000 < len(before) <= MAX_DOCUMENT_BYTES
    assert b'\n' not in before
    queries = [
        {'path': '/feedback.json'},
        {'path': 'feedback.json', 'pointer': '/rows', 'cursor': 0, 'limit': 1},
        {'path': 'feedback.json', 'pointer': '/rows', 'cursor': 500, 'limit': 1},
        {'path': 'feedback.json', 'pointer': '/rows', 'cursor': 999, 'limit': 1},
        {'path': 'feedback.json', 'pointer': '/analysis', 'cursor': 0, 'limit': 15},
        {'path': 'feedback.json', 'pointer': '/analysis', 'cursor': 40_000, 'limit': 17},
        {'path': 'feedback.json', 'pointer': '/analysis', 'cursor': len(analysis) - 18, 'limit': 100},
        {'path': 'feedback.json', 'pointer': '/a~1b~0c/score'},
        {'path': '../private.json'},
        {'path': 'feedback.json', 'pointer': '/rows', 'cursor': 1_001},
    ]
    pages, calls = [], []
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    provider = Provider(tmp_path / 'requests.jsonl', request_limit=len(queries) + 1, max_retries=0)

    def transport(payload):
        calls.append(payload)
        if backend == 'native':
            names = {item['name'] for item in payload['tools']}
            outputs = [item['output'] for item in payload['input'] if item.get('type') == 'function_call_output']
        else:
            tools = json.loads(payload['instructions'].split('Available tools:\n', 1)[1])
            names = {item.get('function', item)['name'] for item in tools}
            outputs = [item['content'].split(':\n', 1)[1] for item in payload['input']
                       if item.get('role') == 'user' and item['content'].startswith('Tool result for read_json:')]
        assert names == {'read_json', 'finish_reference_test'}
        assert len(outputs) == len(calls) - 1
        if outputs:
            assert len(outputs[-1].encode('utf-8')) <= MAX_RESULT_BYTES
            pages.append(json.loads(outputs[-1]))
        if len(calls) <= len(queries):
            name, arguments = 'read_json', queries[len(calls) - 1]
        else:
            assert pages[1]['items'][0]['value']['metric'] == rows[0]['metric']
            assert pages[2]['items'][0]['value']['metric'] == rows[500]['metric']
            assert pages[3]['items'][0]['value']['metric'] == rows[999]['metric']
            assert pages[4]['text'] == analysis[:15]
            assert pages[5]['text'] == analysis[40_000:40_017]
            assert pages[6]['text'] == analysis[-18:]
            assert pages[6]['next_cursor'] is None
            assert pages[7]['value'] == 0.123456789
            assert pages[8]['ok'] is False and pages[9]['ok'] is False
            name, arguments = 'finish_reference_test', {'content': 'Reference reader validated.'}
        output = ([{'type': 'function_call', 'name': name, 'call_id': f'call{len(calls)}',
                    'arguments': json.dumps(arguments)}] if backend == 'native' else
                  [{'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text',
                    'text': json.dumps({'tool': name, 'arguments': arguments})}]}])
        return {'status': 'completed', 'model': 'fixture', 'output': output, 'usage': {'total_tokens': 1}}

    monkeypatch.setattr(provider, '_transport', transport)

    @tool(return_direct=True)
    def finish_reference_test(content: str) -> str:
        """Finish this reference-reader fixture without writing files."""
        return content

    register_harness_profile('bioalgo', HarnessProfile(
        excluded_tools=frozenset({'execute', 'task', 'ls', 'glob', 'grep', 'read_file',
                                  'write_file', 'edit_file', 'delete'}),
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)))
    audit = []
    graph = create_deep_agent(
        model=responses_chat_model(provider, backend, 'code_reviewer', audit),
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        tools=[make_json_read_tool(tmp_path, ['feedback.json']), finish_reference_test],
        subagents=[], system_prompt='Read approved structured references and finish the fixture.',
        name='reference_fixture')
    graph.invoke({'messages': [{'role': 'user', 'content': 'Inspect the first, middle, and final data values.'}]},
                 config={'recursion_limit': 64})
    assert provider.request_count == len(calls) == len(queries) + 1
    assert len(pages) == len(queries)
    assert path.read_bytes() == before
    assert {file.name for file in tmp_path.iterdir()} == {'feedback.json', 'requests.jsonl'}


@pytest.mark.parametrize('selector', [{'pointer': '/change'}, {'index_path': [0]}])
def test_default_string_read_delivers_a_complete_proposal_field(tmp_path, selector):
    proposal = 'EXACT_PROPOSAL_START ' + 'x' * 2647 + ' EXACT_PROPOSAL_END'
    assert 2600 < len(proposal) < 4096
    path = save_json(tmp_path, {'change': proposal}, 'experiment.json')
    reader = make_json_read_tool(tmp_path, ['experiment.json'])
    page = json.loads(reader.invoke({'path': '/experiment.json', **selector}))
    assert page['complete'] is True and page['next_cursor'] is None
    assert page['text'] == proposal and page['returned'] == len(proposal)
    assert page['document_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    explicit = json.loads(reader.invoke({'path': '/experiment.json', **selector, 'limit': 32}))
    assert explicit['text'] == proposal[:32] and explicit['next_cursor'] == 32
    assert explicit['complete'] is False


@pytest.mark.parametrize('key_only', [False, True])
def test_default_string_pages_keep_byte_cap_and_reconstruct_escaped_unicode(tmp_path, key_only):
    value = ('\U0001f9ec' + chr(34) + chr(92) + chr(10)) * 3000 + 'EXACT_END'
    document = {value: 7} if key_only else {'payload': value}
    save_json(tmp_path, document)
    reader = JsonReferenceReader(tmp_path, ['feedback.json'])
    cursor, chunks = 0, []
    while cursor is not None:
        page = read(reader, 'feedback.json', index_path=[0],
                    cursor=cursor, key_only=key_only)
        assert 0 < page['returned'] <= 4096
        assert page['returned'] == len(page['text'])
        chunks.append(page['text'])
        cursor = page['next_cursor']
    assert ''.join(chunks) == value
    assert page['page_complete'] is True


def test_null_limit_uses_type_default_and_object_array_defaults_stay_32(tmp_path):
    save_json(tmp_path, {'text': 'x' * 5000, 'rows': list(range(60)),
                        'object': {str(i): i for i in range(60)}})
    reader = JsonReferenceReader(tmp_path, ['feedback.json'])
    for pointer in ['/rows', '/object']:
        page = read(reader, 'feedback.json', pointer, limit=None)
        assert page['returned'] == 32 and page['next_cursor'] == 32
    text = read(reader, 'feedback.json', '/text', limit=None)
    assert text['returned'] == 4096 and text['next_cursor'] == 4096
    assert text['text'] == 'x' * 4096
