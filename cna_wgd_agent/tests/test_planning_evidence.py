"""Offline scalar provenance checks using representative terminal-a2 measurements."""
import copy
import json
from pathlib import Path

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.experiment_manager import make_experiment_submission, experiment_submission_schema
from bioalgo.planning_evidence import (planning_evidence_files, load_evidence_registry,
    render_experiment_evidence, verify_experiment_evidence, acceptance_state)
from bioalgo.util import read_json, sha256, write_json
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, bound_tools
from test_copykat_campaign_flow import framework
from test_experiment_manager import proposal


@pytest.fixture
def evidence():
    # Scalar extracts from a2 seed / round-002, not raw arrays or algorithm output execution.
    values = [('seed', '8f187e74132a6315fdb7c43801f08c74516ff8eebabadba7382f164a82158e55',
               0.0026685457342119517, 0.769849),
              ('round-002', '5783358adeb2375ed4ae5c82b16f52ce6597c6052afcb1f7addb1e0d22061aa9',
               0.014195955973298828, 0.6695596866321055)]
    records, feedback = [], {}
    for identifier, digest, delta, real_auc in values:
        records.append({'id': identifier, 'parent_id': None if identifier == 'seed' else 'round-001',
                        'code': {'sha256': digest}, 'correctness': 'passed'})
        feedback[identifier] = {'measurement_identity': {'candidate_id': identifier, 'code_sha256': digest,
            'parent_id': records[-1]['parent_id']}, 'gates': {'qualified': False,
            'checks': {'real_Macro_AUC': real_auc > .7077628722908039, 'semantics': True,
                       'all_development_seeds': False},
            'per_seed': {'206003': {'checks': {'empirical_nb_Macro_AUC': delta >= .005},
                'simulation_improvements': {'empirical_nb_Macro_AUC': delta},
                'policy': {'simulation_macro_auc_improvement': .005}}}},
            'development_by_seed': {}, 'real_public_selection': {'status': 'completed',
                'candidate': {'Macro_AUC': real_auc}, 'CopyKAT': {'Macro_AUC': .7027628722908039}}}
    files = planning_evidence_files(records, lambda row: feedback[row['id']])
    archive = [{**{k: r[k] for k in ('id', 'parent_id', 'correctness')}, 'code_sha256': r['code']['sha256']}
               for r in records]
    registry = load_evidence_registry(files, archive)
    return files, archive, registry


def reference(registry, identifier, pointer, value, *, parent='round-002'):
    return {'scope': 'selected_parent' if identifier == parent else 'historical', 'candidate_id': identifier,
            'code_sha256': registry[identifier]['code_sha256'], 'pointer': pointer, 'claimed_value': value}


def arguments(registry, parent='round-002'):
    pointer = '/checks/real_Macro_AUC' if parent == 'round-002' else '/per_seed/206003/checks/empirical_nb_Macro_AUC'
    ref = reference(registry, parent, pointer, False, parent=parent)
    return {**proposal(parent), 'evidence_refs': [ref], 'target_checks': [ref]}


def render(args, registry):
    return render_experiment_evidence({k: v for k, v in args.items() if k not in ('evidence_refs', 'target_checks')},
                                      args['evidence_refs'], args['target_checks'], registry)


def test_canonical_current_failed_real_target_and_explicit_historical_citation(evidence):
    _, _, registry = evidence
    args = arguments(registry)
    args['evidence_refs'].append(reference(registry, 'seed',
        '/per_seed/206003/simulation/empirical_nb_Macro_AUC/delta_to_CopyKAT', .0026685457342119517))
    sidecar = render(args, registry)
    assert sidecar['evidence_refs'][1]['scope'] == 'historical'
    assert sidecar['target_checks'][0]['value'] is False
    assert sidecar['target_checks'][0]['candidate_id'] == 'round-002'
    doc = {key: args[key] for key in proposal()}
    assert verify_experiment_evidence(doc, sidecar, registry) == sidecar
    assert 'claimed_value' not in sidecar['target_checks'][0]
    assert render(arguments(registry, 'seed'), registry)['parent_id'] == 'seed'


@pytest.mark.parametrize('mutation', ['wrong_sha', 'unknown_id', 'historical_as_parent', 'wrong_number',
                                     'wrong_type', 'passed_target', 'historical_target', 'no_target', 'metadata'])
def test_stale_identity_or_unverified_target_is_rejected(evidence, mutation):
    _, _, registry = evidence
    args = copy.deepcopy(arguments(registry))
    ref = args['evidence_refs'][0]
    if mutation == 'wrong_sha': ref['code_sha256'] = '0' * 64
    elif mutation == 'unknown_id': ref['candidate_id'] = 'round-999'
    elif mutation == 'historical_as_parent': ref.update(candidate_id='seed', code_sha256=registry['seed']['code_sha256'])
    elif mutation == 'wrong_number': ref.update(pointer='/per_seed/206003/simulation/empirical_nb_Macro_AUC/delta_to_CopyKAT', claimed_value=.0026685457342119517)
    elif mutation == 'wrong_type': ref['claimed_value'] = 0
    elif mutation == 'passed_target': args['target_checks'] = [reference(registry, 'round-002', '/per_seed/206003/checks/empirical_nb_Macro_AUC', True)]
    elif mutation == 'historical_target': args['target_checks'] = [reference(registry, 'seed', '/per_seed/206003/checks/empirical_nb_Macro_AUC', False)]
    elif mutation == 'no_target': args['target_checks'] = []
    elif mutation == 'metadata': ref.update(pointer='/identity/candidate_id', claimed_value='round-002')
    with pytest.raises(ValueError): render(args, registry)


def test_catalog_and_sidecar_binding_fail_closed(evidence):
    files, archive, registry = evidence
    bad = dict(files)
    facts = json.loads(bad['evidence/round-002.json']); facts['checks']['real_Macro_AUC'] = True
    bad['evidence/round-002.json'] = json.dumps(facts)
    with pytest.raises(ValueError, match='binding'): load_evidence_registry(bad, archive)
    args = arguments(registry); doc = {key: args[key] for key in proposal()}; sidecar = render(args, registry)
    doc['change'] += ' changed after submission'
    with pytest.raises(ValueError, match='sidecar'): verify_experiment_evidence(doc, sidecar, registry)
    sidecar['evidence_refs'][0]['facts_sha256'] = '0'*64
    with pytest.raises(ValueError): verify_experiment_evidence({key: args[key] for key in proposal()}, sidecar, registry)


def test_unknown_execution_parent_has_an_explicit_unknown_target():
    record = {'id': 'unmeasured', 'parent_id': None, 'code': {'sha256': 'a'*64}, 'correctness': 'unmeasured'}
    feedback = {'measurement_identity': {'candidate_id': 'unmeasured', 'parent_id': None, 'code_sha256': 'a'*64}}
    files = planning_evidence_files([record], lambda _: feedback)
    registry = load_evidence_registry(files, [{'id': 'unmeasured', 'code_sha256': 'a'*64}])
    ref = reference(registry, 'unmeasured', '/archive_correctness_passed', None, parent='unmeasured')
    result = render_experiment_evidence(proposal('unmeasured'), [ref], [ref], registry)
    assert result['target_checks'][0]['value'] is None


def test_wrong_numeric_rejection_returns_canonical_correction_without_rereading(tmp_path, evidence):
    _, archive, registry = evidence
    tool = make_experiment_submission(tmp_path, archive, [], [{}], evidence_registry=registry)
    args = arguments(registry)
    args['evidence_refs'] = [reference(registry, 'round-002',
        '/per_seed/206003/simulation/empirical_nb_Macro_AUC/delta_to_CopyKAT', .0026685457342119517)]
    rejected = json.loads(tool.invoke(args))
    correction = rejected['controller_correction']['canonical_reference']
    assert correction['claimed_value'] == .014195955973298828
    assert correction['candidate_id'] == 'round-002' and not list(tmp_path.iterdir())


def test_catalog_examples_are_full_canonical_refs_and_schema_names_pointer_base(evidence):
    files, _, registry = evidence
    for entry in json.loads(files['evidence_catalog.json'])['candidates']:
        examples = entry['reference_examples']
        assert examples['failed_check'] and examples['metric']
        for ref in examples.values():
            assert set(ref) == {'scope', 'candidate_id', 'code_sha256', 'pointer', 'claimed_value'}
            assert ref['candidate_id'] == entry['candidate_id'] and ref['code_sha256'] == entry['code_sha256']
        proposal_doc = proposal(entry['candidate_id'])
        sidecar = render_experiment_evidence(proposal_doc, [examples['metric']], [examples['failed_check']], registry)
        assert sidecar['target_checks'][0]['value'] is False
    props = experiment_submission_schema(with_evidence=True).model_json_schema()['$defs']['EvidenceReference']['properties']
    assert 'relative to evidence/<candidate_id>.json' in props['pointer']['description']
    assert 'NOT feedback.json or evidence_catalog.json' in props['pointer']['description']


@pytest.mark.parametrize('pointer', ['/gates/checks/real_Macro_AUC', '/candidates/0/acceptance/qualified',
                                    '/real/metrics/NOT_EXISTING/candidate', '/checks/PRIVATE_MODEL_CONTENT'])
def test_bad_pointer_returns_controller_examples_without_echo_or_artifact(tmp_path, evidence, pointer):
    _, archive, registry = evidence
    tool = make_experiment_submission(tmp_path, archive, [], [{}], evidence_registry=registry)
    args = arguments(registry); args['evidence_refs'][0]['pointer'] = pointer
    rejected = json.loads(tool.invoke(args))
    correction = rejected['controller_correction']
    assert correction['pointer_base'] == 'evidence/round-002.json'
    assert correction['reference_examples'] == registry['round-002']['reference_examples']
    assert pointer not in json.dumps(rejected) and not list(tmp_path.iterdir())


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_pointer_correction_is_copyable_in_final_two_requests_without_rereading(tmp_path, monkeypatch, evidence, backend):
    from test_experiment_submission import output_from
    files, archive, registry = evidence
    provider = provider_for(tmp_path, monkeypatch, request_limit=2)
    calls = []
    def transport(payload):
        calls.append(payload)
        assert bound_tools(payload, backend) == {'submit_experiment'}
        assert not list((tmp_path/'workers').rglob('experiment.json'))
        args = arguments(registry)
        if len(calls) == 1:
            args['evidence_refs'][0]['pointer'] = '/gates/checks/real_Macro_AUC'
        else:
            correction = json.loads(output_from(payload, backend)[-1])['controller_correction']
            args['evidence_refs'] = [correction['reference_examples']['metric']]
            args['target_checks'] = [correction['reference_examples']['failed_check']]
        return tool_response(backend, 'submit_experiment', args, str(len(calls)))
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=2, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run('experiment_manager',
            'Submit using canonical cited facts.', tmp_path/'workers',
            required_artifacts=['experiment.json', 'experiment-evidence.json'],
            initial_files={**files, 'archive.json': json.dumps(archive)})
    assert provider.request_count == result.audit['requests_used'] == 2
    assert len(list((tmp_path/'workers').glob('session_*'))) == 1
    assert read_json(Path(result.workspace)/'experiment-evidence.json')['target_checks'][0]['value'] is False


def test_tool_schema_rejects_in_session_without_partial_artifact_and_preserves_legacy(tmp_path, evidence):
    _, archive, registry = evidence
    audit, submitted = [{}], []
    tool = make_experiment_submission(tmp_path, archive, submitted, audit, evidence_registry=registry)
    rejected = json.loads(tool.invoke(proposal('round-002')))
    assert rejected['category'] == 'submission_schema' and not list(tmp_path.iterdir())
    args = arguments(registry)
    args['target_checks'][0] = reference(registry, 'round-002', '/checks/semantics', True)
    assert not json.loads(tool.invoke(args))['accepted'] and not list(tmp_path.iterdir())
    tool.invoke(arguments(registry))
    assert submitted and set(read_json(tmp_path/'experiment.json')) == set(proposal())
    assert read_json(tmp_path/'experiment-evidence.json')['target_checks'][0]['value'] is False
    assert set(experiment_submission_schema().model_fields) == set(proposal())
    legacy = tmp_path/'legacy'; legacy.mkdir()
    make_experiment_submission(legacy, archive, [], []).invoke(proposal('round-002'))
    assert (legacy/'experiment.json').exists() and not (legacy/'experiment-evidence.json').exists()


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_installed_graph_corrects_missing_refs_then_wrong_value_in_same_budget(tmp_path, monkeypatch, evidence, backend):
    files, archive, registry = evidence
    initial = {**files, 'archive.json': json.dumps(archive),
               'acceptance_state.json': json.dumps(acceptance_state(registry['round-002']['facts']))}
    provider = provider_for(tmp_path, monkeypatch, request_limit=3)
    calls = []
    def transport(payload):
        calls.append(payload)
        assert bound_tools(payload, backend) == ({'ls', 'glob', 'grep', 'read_file', 'read_json', 'submit_experiment'}
                                                if len(calls) == 1 else {'submit_experiment'})
        args = arguments(registry)
        if len(calls) == 1: args = proposal('round-002')
        elif len(calls) == 2:
            args['evidence_refs'][0] = reference(registry, 'round-002',
                '/per_seed/206003/simulation/empirical_nb_Macro_AUC/delta_to_CopyKAT', .0026685457342119517)
            assert 'submission_schema' in json.dumps(payload['input'])
        else:
            assert 'canonical controller facts' in json.dumps(payload['input'])
        return tool_response(backend, 'submit_experiment', args, str(len(calls)))
    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=3, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run('experiment_manager',
            'Choose a measured parent and submit a sourced target.', tmp_path/'workers',
            required_artifacts=['experiment.json', 'experiment-evidence.json'], initial_files=initial)
    assert result.audit['requests_used'] == 3 and len(list((tmp_path/'workers').glob('session_*'))) == 1
    assert read_json(Path(result.workspace)/'experiment-evidence.json')['target_checks'][0]['value'] is False
    for name, value in initial.items(): assert (Path(result.workspace)/name).read_text() == value


def test_campaign_handoff_binds_accepted_plan_notes_and_sidecar_without_warmstart_duplicate(framework, monkeypatch):
    root, config, _, _ = framework
    original = campaign.DeepAgentsWorker.run
    calls = []
    def run(self, role, prompt, output, *args, **kwargs):
        initial = kwargs.get('initial_files') or {}; calls.append((role, initial))
        if role in {'experiment_manager', 'code_reviewer', 'performance_analyst'}:
            assert kwargs['synthetic_probe_image'] == config['candidate_image']
        else:
            assert 'synthetic_probe_image' not in kwargs
        result = original(self, role, prompt, output, *args, **kwargs)
        if role == 'code_reviewer' and 'candidate.py' not in initial:
            path = write_json(Path(result.workspace)/'review.json', {'blockers': [], 'recommendations': ['TRACE_UNITS']})
            next(a for a in result.artifacts if Path(a['path']) == path)['sha256'] = sha256(path)
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    result = campaign.run_campaign(root, config, 'planning-handoff')
    assert result['status'] == 'qualified', result
    for role, initial in calls:
        if role == 'experiment_manager':
            assert all('proposal' not in row for row in json.loads(initial['archive.json']))
            assert 'acceptance_state.json' in initial and 'evidence_catalog.json' in initial
        if role == 'developer' or role == 'code_reviewer' and 'candidate.py' in initial:
            note = json.loads(initial['proposal_review_notes.json'])
            sidecar = json.loads(initial['experiment-evidence.json'])
            doc = json.loads(initial['experiment.json'])
            assert note['review']['recommendations'] == ['TRACE_UNITS']
            assert note['reviewed_identity']['candidate_id'] == doc['parent_id'] == sidecar['parent_id']
            assert note['reviewed_identity']['code_sha256'] == sidecar['parent_code_sha256']
            assert sha256(note['review_artifact']['path']) == note['review_artifact']['sha256']
            assert 'baseline.py' not in initial
        if role == 'performance_analyst': assert 'baseline.py' not in initial and 'experiment-evidence.json' in initial


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_manager_repairs_nested_hash_format_then_identity_without_budget_refill(
        tmp_path, monkeypatch, evidence, backend):
    from test_experiment_submission import output_from
    files, archive, registry = evidence
    initial = {**files, 'archive.json': json.dumps(archive)}
    provider = provider_for(tmp_path, monkeypatch, request_limit=3)
    calls = []
    private_value = 'INVALID_HASH_VALUE_MUST_NOT_BE_ECHOED'

    def transport(payload):
        calls.append(payload)
        assert not list((tmp_path / 'workers').rglob('experiment.json'))
        args = copy.deepcopy(arguments(registry))
        if len(calls) == 1:
            args['evidence_refs'][0]['code_sha256'] = private_value
            args['target_checks'][0]['code_sha256'] = private_value
        elif len(calls) == 2:
            feedback = json.loads(output_from(payload, backend)[-1])
            assert feedback['accepted'] is False
            assert feedback['errors'] == [
                {'loc': ['evidence_refs', 0, 'code_sha256'], 'type': 'string_pattern_mismatch'},
                {'loc': ['target_checks', 0, 'code_sha256'], 'type': 'string_pattern_mismatch'}]
            assert feedback['errors_truncated'] is False
            assert private_value not in json.dumps(feedback)
            assert '64 lowercase hexadecimal' in payload['instructions']
            args['evidence_refs'][0]['code_sha256'] = '0' * 64
        else:
            assert len(calls) == 3
            feedback = json.loads(output_from(payload, backend)[-1])
            assert feedback['accepted'] is False  # Valid hash syntax is insufficient.
            assert feedback['category'] != 'submission_schema'
        return tool_response(backend, 'submit_experiment', args, str(len(calls)))

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('experiment_manager', max_requests=3, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'experiment_manager', 'Submit a proposal using canonical evidence.',
            tmp_path / 'workers', required_artifacts=['experiment.json', 'experiment-evidence.json'],
            initial_files=initial)
        assert provider.role_budget_snapshot()['requests'] == 3
    assert result.audit['requests_used'] == provider.request_count == 3
    assert len(list((tmp_path / 'workers').glob('session_*'))) == 1
    sidecar = read_json(Path(result.workspace) / 'experiment-evidence.json')
    assert sidecar['parent_code_sha256'] == registry['round-002']['code_sha256']
    for name, value in initial.items():
        assert (Path(result.workspace) / name).read_text() == value


def test_manager_nested_schema_locations_do_not_echo_unknown_names_or_values(tmp_path, evidence):
    _, archive, registry = evidence
    audit, submitted = [{}], []
    tool = make_experiment_submission(tmp_path, archive, submitted, audit, evidence_registry=registry)
    args = copy.deepcopy(arguments(registry))
    args['evidence_refs'][0]['PRIVATE_UNKNOWN_NESTED_FIELD'] = 'PRIVATE_UNKNOWN_VALUE'
    args['target_checks'][0]['code_sha256'] = 'PRIVATE_BAD_HASH'
    feedback = json.loads(tool.invoke(args))
    assert feedback['accepted'] is False
    assert {'loc': ['evidence_refs', 0, '<other>'], 'type': 'extra_forbidden'} in feedback['errors']
    assert {'loc': ['target_checks', 0, 'code_sha256'], 'type': 'string_pattern_mismatch'} in feedback['errors']
    assert all(marker not in json.dumps(feedback) for marker in
               ['PRIVATE_UNKNOWN_NESTED_FIELD', 'PRIVATE_UNKNOWN_VALUE', 'PRIVATE_BAD_HASH'])
    assert not submitted and not list(tmp_path.iterdir())


@pytest.mark.parametrize('field', ['evidence_refs', 'target_checks'])
def test_semantic_reference_failure_locates_second_item_without_echo(evidence, field):
    from bioalgo.planning_evidence import PlanningEvidenceError
    _, _, registry = evidence
    args = copy.deepcopy(arguments(registry))
    bad = copy.deepcopy(args[field][0])
    bad['pointer'] = '/checks/untrusted_instruction_do_not_echo'
    args[field].append(bad)
    with pytest.raises(PlanningEvidenceError) as err:
        render(args, registry)
    correction = err.value.correction
    assert correction['reference_location'] == [field, 1]
    assert correction['pointer_base'] == 'evidence/round-002.json'
    assert 'untrusted_instruction' not in json.dumps(correction)
    args[field][1] = copy.deepcopy(args[field][0])
    assert render(args, registry)['parent_id'] == 'round-002'


def test_identity_error_location_keeps_wrong_identity_rejected(evidence):
    from bioalgo.planning_evidence import PlanningEvidenceError
    _, _, registry = evidence
    args = copy.deepcopy(arguments(registry))
    args['evidence_refs'][0]['code_sha256'] = '0' * 64
    with pytest.raises(PlanningEvidenceError) as err:
        render(args, registry)
    assert err.value.correction == {'reference_location': ['evidence_refs', 0]}
    assert 'does not match' in str(err.value)
