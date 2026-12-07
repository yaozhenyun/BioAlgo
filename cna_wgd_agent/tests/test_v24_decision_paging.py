"""Lossless large decision packets through real workers; model transport is scripted."""
import copy
import json
from pathlib import Path

import pytest

from bioalgo.campaign_decision_facts import decision_facts
from bioalgo.feedback_paging import MARKER, feedback_initial_files, restore_feedback
from bioalgo.planning_evidence import (acceptance_state, canonical_sha, decision_evidence_files,
    load_evidence_registry, planning_evidence_files, render_experiment_evidence,
    verify_experiment_evidence)
from bioalgo.worker_documents import make_json_read_tool
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response
from test_campaign_decision_facts import evidence, pair
from test_experiment_manager import proposal
from test_planning_catalog_size import large_archive
from test_v22_scoped_comparison_worker_handoff import offline_worker, read_complete


@pytest.fixture
def oversized(large_archive):
    records, documents, archive = large_archive
    document = documents['seed']
    reference = document['real_public_selection']['reference_capability']
    for container in [reference, *reference['by_seed'].values()]:
        for row in container['metrics']:
            row['execution_summaries'] = [
                {'status': 'completed', 'exit_code': 0, 'signal': None,
                 'elapsed_seconds': 7.641158990001713 + i, 'max_rss_kib': 674464,
                 'oom_confirmed': None, 'resource_provenance': 'controlled fixture ' + 'x' * 140}
                for i in range(8)]
            row['failures'] = [{'reason': 'controlled undefined metric', 'retryable': False}]
    record = records[0]
    record['correctness'] = 'unmeasured'
    archive[0]['correctness'] = 'unmeasured'
    facts = decision_facts(document)
    assert len(json.dumps(facts).encode()) > 240000
    return record, document, archive[0]


def bound_packet(oversized):
    record, document, archive = oversized
    files = planning_evidence_files([record], lambda _: document)
    registry = load_evidence_registry(files, [archive])
    return files, registry


def refs(registry):
    root = '/real/reference_capability/by_seed/306108/metrics/19'
    def ref(pointer, value):
        return {'scope': 'selected_parent', 'candidate_id': 'seed',
                'code_sha256': registry['seed']['code_sha256'],
                'pointer': pointer, 'claimed_value': value}
    return [ref(root + '/execution_summaries/0/oom_confirmed', None),
            ref(root + '/failures/0/retryable', False)], ref('/archive_correctness_passed', None)


def scalar_route(files, name, pointer):
    """Compute public read requests for one scalar through nested page wrappers."""
    tokens = pointer.strip('/').split('/')
    document = json.loads(files[name])
    local = []
    requests = []
    while True:
        if isinstance(document, dict) and MARKER in document:
            descriptor = document[MARKER]
            assert descriptor['kind'] == 'reference'
            requests.append((name, '/' + '/'.join(local) if local else ''))
            name, local = descriptor['file'], []
            document = json.loads(files[name])
            continue
        if not tokens:
            requests.append((name, '/' + '/'.join(local) if local else ''))
            return requests
        token = tokens.pop(0)
        local.append(token)
        key = token.replace('~1', '/').replace('~0', '~')
        document = document[int(key)] if isinstance(document, list) else document[key]


def test_default_decision_acceptance_pages_preserve_every_fact_and_root_gate(oversized):
    _, document, _ = oversized
    before = copy.deepcopy(document)
    facts = decision_facts(document)
    files = decision_evidence_files(document, include_acceptance=True)
    assert files == decision_evidence_files(document, include_acceptance=True)
    assert document == before
    assert any(name.startswith('decision_facts.part-') for name in files)
    assert all(len(text.encode()) <= 220000 for text in files.values())
    assert restore_feedback(files, 'decision_facts.json') == facts
    assert restore_feedback(files, 'acceptance_state.json') == acceptance_state(facts)
    root = json.loads(files['decision_facts.json'])
    for key in ['identity', 'qualified', 'checks', 'per_seed', 'scope']:
        assert root[key] == facts[key]
    for key in ['metrics', 'patients', 'cohort', 'image_ablation']:
        assert root['real'][key] == facts['real'][key]
    assert canonical_sha(restore_feedback(files, 'decision_facts.json')) == canonical_sha(facts)


def test_archived_typed_null_false_scalars_are_readable_and_citable(tmp_path, oversized):
    files, registry = bound_packet(oversized)
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    reader = make_json_read_tool(tmp_path, files)
    references, target = refs(registry)
    for ref in references:
        route = scalar_route(files, 'evidence/seed.json', ref['pointer'])
        assert len(route) > 1
        for name, pointer in route:
            observed = read_complete(reader, name, pointer)
        assert type(observed) is type(ref['claimed_value']) and observed == ref['claimed_value']
    sidecar = render_experiment_evidence(proposal('seed'), references, [target], registry)
    assert verify_experiment_evidence(proposal('seed'), sidecar, registry) == sidecar
    assert sidecar['evidence_refs'][0]['value'] is None
    assert sidecar['evidence_refs'][1]['value'] is False
    assert sidecar['target_checks'][0]['value'] is None
    assert all(ref['file'] == 'evidence/seed.json' for ref in sidecar['evidence_refs'])
    assert sidecar['evidence_refs'][0]['facts_sha256'] == canonical_sha(registry['seed']['facts'])


@pytest.mark.parametrize('mutation', ['null_as_false', 'false_as_zero', 'wrong_candidate', 'wrong_sha', 'page_as_pointer'])
def test_paged_claims_keep_strict_types_and_original_candidate_binding(oversized, mutation):
    _, registry = bound_packet(oversized)
    references, target = refs(registry)
    if mutation == 'null_as_false': references[0]['claimed_value'] = False
    elif mutation == 'false_as_zero': references[1]['claimed_value'] = 0
    elif mutation == 'wrong_candidate': references[0]['candidate_id'] = 'other'
    elif mutation == 'wrong_sha': references[0]['code_sha256'] = 'f' * 64
    else: references[0]['pointer'] = '/306108/metrics/19/execution_summaries/0/oom_confirmed'
    with pytest.raises(ValueError):
        render_experiment_evidence(proposal('seed'), references, [target], registry)


@pytest.mark.parametrize('mutation', ['missing', 'tampered', 'cross_candidate'])
def test_archive_pages_fail_closed(oversized, mutation):
    files, _ = bound_packet(oversized)
    name = next(name for name in files if name.startswith('evidence/seed.part-'))
    if mutation == 'missing': del files[name]
    elif mutation == 'tampered': files[name] += ' '
    else:
        root = json.loads(files['evidence/seed.json'])
        wrapper = root['real']['reference_capability']['by_seed'][MARKER]
        wrapper['file'] = 'evidence/other.part-00001.json'
        files[wrapper['file']] = files[name]
        files['evidence/seed.json'] = json.dumps(root)
    with pytest.raises((ValueError, KeyError)):
        load_evidence_registry(files, [oversized[2]])


def test_eleven_candidate_catalog_can_page_without_losing_targets(oversized):
    record, document, _ = oversized
    documents, records, archive = {}, [], []
    # Full supplemental region facts grow the catalog past one file as archives grow.
    document = copy.deepcopy(document)
    document['supplemental_real_development'] = {'status': 'completed', 'regions': [
        {'dataset_id': 'fixture', 'patient_id': f'patient-{i}', 'section_id': f'section-{i}',
         'status': 'completed', 'scoring_status': 'completed', 'metrics': [{'PCC': .2, 'Macro_AUC': None}]}
        for i in range(50)]}
    for i in range(11):
        identifier = f'candidate-{i}'
        item = copy.deepcopy(document)
        item['measurement_identity'].update(candidate_id=identifier, code_sha256=f'{i:064x}')
        documents[identifier] = item
        records.append({**record, 'id': identifier, 'code': {'sha256': f'{i:064x}'}})
        archive.append({'id': identifier, 'code_sha256': f'{i:064x}'})
    files = planning_evidence_files(records, lambda record: documents[record['id']])
    assert any(name.startswith('evidence_catalog.part-') for name in files)
    assert max(len(text.encode()) for text in files.values()) <= 220000
    registry = load_evidence_registry(files, archive)
    assert len(registry) == len(restore_feedback(files, 'evidence_catalog.json')['candidates']) == 11
    for identifier, row in registry.items():
        expected = decision_facts(documents[identifier])
        expected['archive_correctness_passed'] = None
        assert row['facts'] == expected
        assert row['acceptance'] == acceptance_state(expected)
        assert row['facts_sha256'] == canonical_sha(expected)


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role', ['experiment_manager', 'performance_analyst', 'developer', 'code_reviewer'])
def test_paged_decisions_and_consumed_validation_reach_every_role(tmp_path, monkeypatch, oversized, backend, role):
    _, document, archive = oversized
    document = copy.deepcopy(document)
    document['consumed_validation'] = {'status': 'consumed',
        'reference_capability': copy.deepcopy(document['real_public_selection']['reference_capability'])}
    files = {**decision_evidence_files(document, include_acceptance=True), **feedback_initial_files(document)}
    if role == 'experiment_manager':
        bound, _ = bound_packet(oversized)
        files.update(bound)
        files['archive.json'] = json.dumps([archive])
        required = ['experiment.json', 'experiment-evidence.json']
    else:
        files.update({'candidate.py': 'pass\n', 'parent.py': 'pass\n', 'design.md': 'Offline fixture.', 'archive.json': '[]'})
        required = ['analysis.md'] if role == 'performance_analyst' else ['review.json'] if role == 'code_reviewer' else ['candidate.py', 'design.md']
    captured = offline_worker(monkeypatch, role, files, required, tmp_path/'workers', backend)
    reader = next(tool for tool in captured['tools'] if tool.name == 'read_json')
    exposed = {name: json.dumps(read_complete(reader, name), ensure_ascii=False, separators=(',', ':'))
               for name in files if name.endswith('.json')}
    assert restore_feedback(exposed, 'decision_facts.json') == decision_facts(document)
    assert restore_feedback(exposed, 'acceptance_state.json') == acceptance_state(decision_facts(document))
    assert restore_feedback(exposed)['consumed_validation'] == document['consumed_validation']


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('role', ['experiment_manager', 'performance_analyst'])
def test_actual_worker_reads_paged_facts_and_delivers_output(tmp_path, monkeypatch, oversized, backend, role):
    files, registry = bound_packet(oversized)
    references, target = refs(registry)
    if role == 'experiment_manager':
        files['archive.json'] = json.dumps([oversized[2]])
        name = 'evidence/seed.json'
        required = ['experiment.json', 'experiment-evidence.json']
    else:
        files = decision_evidence_files(oversized[1], include_acceptance=True)
        name = 'decision_facts.json'
        required = ['analysis.md']
    route = scalar_route(files, name, references[0]['pointer'])
    provider = provider_for(tmp_path, monkeypatch, request_limit=len(route) + 4)
    calls = []
    def transport(payload):
        calls.append(payload)
        index = len(calls) - 1
        if index < len(route):
            path, pointer = route[index]
            if index:
                assert path in json.dumps(payload['input'])
            return tool_response(backend, 'read_json', {'path': path, 'pointer': pointer}, f'read-{index}')
        assert 'null' in json.dumps(payload['input'])
        if role == 'experiment_manager':
            return tool_response(backend, 'submit_experiment',
                {**proposal('seed', action='explore'), 'evidence_refs': references, 'target_checks': [target]}, 'submit')
        return tool_response(backend, 'submit_analysis', {'content': 'Observed canonical null; no inferred pass.'}, 'submit')
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget(role, max_requests=len(route) + 4, timeout_seconds=120):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(role,
            'Read complete paged evidence and submit the required artifact.', tmp_path/'workers',
            required_artifacts=required, initial_files=files)
    assert len(calls) == len(route) + 1
    workspace = Path(result.workspace)
    if role == 'experiment_manager':
        sidecar = json.loads((workspace/'experiment-evidence.json').read_text())
        assert sidecar['target_checks'][0]['value'] is None
        assert sidecar['evidence_refs'][1]['value'] is False
        assert verify_experiment_evidence(json.loads((workspace/'experiment.json').read_text()), sidecar, registry) == sidecar
    else:
        assert (workspace/'analysis.md').read_text() == 'Observed canonical null; no inferred pass.'


def test_paired_comparison_and_undefined_values_survive_oversized_packet(oversized):
    previous, current = evidence('seed', .171), evidence('r1', .164, parent_id='seed')
    current['real_public_selection']['reference_capability'] = copy.deepcopy(oversized[1]['real_public_selection']['reference_capability'])
    comparison = pair(previous, current)
    facts = decision_facts(current, comparison)
    files = decision_evidence_files(current, comparison, include_acceptance=True)
    restored = restore_feedback(files, 'decision_facts.json')
    assert restored == facts
    assert restored['cases'][0]['metrics']['PCC']['delta_to_parent'] == .164 - .171
    assert restored['cases'][0]['metrics']['Gain_AUC']['candidate']['value'] is None
    assert restored['per_seed']['206003']['checks']['empirical_nb_Macro_AUC'] is False
