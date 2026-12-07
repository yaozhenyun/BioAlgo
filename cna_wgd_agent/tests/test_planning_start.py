"""Planning navigation and submission recovery through the installed graph."""
import copy
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from bioalgo.planning_start import planning_start_packet
from bioalgo.workers import DeepAgentsWorker
from test_planning_evidence import evidence, arguments
from test_analysis_submission import provider_for, tool_response, bound_tools


def test_navigation_keeps_all_parent_identities_and_exact_refs_without_mutation(evidence):
    _, archive, registry = evidence
    before = copy.deepcopy((registry, archive))
    packet = json.loads(planning_start_packet(registry, archive))
    assert {c['candidate_id'] for c in packet['candidates']} == set(registry)
    for candidate in packet['candidates']:
        entry = registry[candidate['candidate_id']]
        assert candidate['reference_examples'] == entry['reference_examples']
        assert candidate['failed_or_unknown_targets'] == entry['acceptance']['failed_or_unknown_targets']
    assert (registry, archive) == before


def test_source_binding_is_checked_and_large_index_is_explicitly_omitted(evidence):
    _, archive, registry = evidence
    identifier = archive[0]['id']
    source = {'id': identifier, 'code_sha256': registry[identifier]['code_sha256'],
              'path': 'parents/' + identifier + '.py', 'top_level_definitions': [{'name': '中' * 20000}]}
    text = planning_start_packet(registry, archive, {'parents': [source]})
    assert len(text.encode()) <= 16000
    packet = json.loads(text)
    assert 'source_definitions_location' in packet
    assert all('source_definitions' not in c for c in packet['candidates'])
    source['code_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='identity mismatch'):
        planning_start_packet(registry, archive, {'parents': [source]})


def test_oversized_navigation_preserves_full_file_access(evidence):
    _, archive, registry = evidence
    text = planning_start_packet(registry, archive, max_bytes=2000)
    assert len(text.encode()) <= 2000
    assert json.loads(text)['read'] == ['archive.json', 'evidence_catalog.json', 'parent_sources.json']


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_manager_reserve_survives_transport_retry_and_bad_pointer_in_same_eight_requests(
        tmp_path, monkeypatch, evidence, backend):
    files, archive, registry = evidence
    initial = {**files, 'archive.json': json.dumps(archive)}
    provider = provider_for(tmp_path, monkeypatch, request_limit=8)
    provider.max_retries = 1
    provider.retry_http_statuses = (503,)
    monkeypatch.setattr('bioalgo.provider.time.sleep', lambda seconds: None)
    calls = []

    def transport(payload):
        calls.append(payload)
        index = len(calls)
        inputs = json.dumps(payload['input'])
        assert 'controller_planning_navigation' in inputs
        assert '/checks/real_Macro_AUC' in inputs
        if index <= 5:
            assert 'read_file' in bound_tools(payload, backend)
            return tool_response(backend, 'read_file', {'file_path': '/archive.json'}, f'read-{index}')
        assert bound_tools(payload, backend) == {'submit_experiment'}
        if index == 6:
            raise HTTPError('https://fixture.invalid/responses', 503, 'fixture unavailable', {}, None)
        args = arguments(registry)
        if index == 7:
            args['evidence_refs'][0]['pointer'] = '/gates/checks/real_Macro_AUC'
        else:
            assert index == 8
            assert 'controller_correction' in inputs
        return tool_response(backend, 'submit_experiment', args, f'submit-{index}')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=8, timeout_seconds=120):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'experiment_manager', 'Choose a measured parent and submit a sourced experiment.',
            tmp_path / 'workers', required_artifacts=['experiment.json', 'experiment-evidence.json'],
            initial_files=initial)
    assert len(calls) == result.audit['requests_used'] == provider.request_count == 8
    assert len(list((tmp_path / 'workers').iterdir())) == 1
    workspace = Path(result.workspace)
    for name, original in initial.items():
        assert (workspace / name).read_text() == original
    sidecar = json.loads((workspace / 'experiment-evidence.json').read_text())
    assert sidecar['target_checks'][0]['value'] is False
    assert sidecar['parent_id'] == 'round-002'
