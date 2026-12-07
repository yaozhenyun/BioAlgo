"""Review evidence guards use saved synthetic fixtures, never run candidates."""
from copy import deepcopy
import hashlib
import json

import pytest

from bioalgo.review_evidence import (LIMITATIONS, REVIEW_EVIDENCE_INSTRUCTIONS,
                                     ReviewEvidenceError, validate_review_evidence)


SOURCE = 'def transform(value):\n    return value + 1\n'
PROBE = 'def probe(module):\n    return {"offset": module.transform(2) - 2, "same": False}\n'
IMAGE = 'sha256:' + 'a' * 64


def digest(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return digest(path.read_bytes())


@pytest.fixture
def state(tmp_path):
    directory = tmp_path / 'workers/session_test'
    directory.mkdir(parents=True)
    output = directory.parent / 'source-probe-evidence/session_test/probe-001'
    (output / 'input').mkdir(parents=True)
    (output / 'input/source.py').write_text(SOURCE)
    (output / 'input/model_probe.py').write_text(PROBE)
    result = {'offset': 1, 'same': False}
    result_sha = write_json(output / 'jobs/probe/output/probe_result.json', result)
    spec = {'environment': {'kind': 'docker', 'image': IMAGE},
            'source_files': {'source.py': digest(SOURCE), 'model_probe.py': digest(PROBE)}}
    fingerprint = digest(json.dumps(spec, sort_keys=True))
    write_json(output / 'jobs/probe/job.json', {
        'status': 'completed', 'exit_code': 0, 'fingerprint': fingerprint, 'spec': spec})
    evidence = {'status': 'completed', 'job_status': 'completed', 'exit_code': 0,
                'source_sha256': digest(SOURCE), 'probe_sha256': digest(PROBE),
                'image': IMAGE, 'job_fingerprint': fingerprint,
                'expected_fields': list(result), 'scalars': result,
                'result_sha256': result_sha, 'limitations': 'A finite fixture, not science.'}
    receipt_sha = write_json(output / 'evidence.json', evidence)
    record = dict(evidence, accepted=True, probe_number=1, remaining_probes=1,
                  source_name='parent.py', evidence_path=str(output / 'evidence.json'),
                  evidence_sha256=receipt_sha)
    return {'directory': directory, 'output': output, 'evidence': evidence, 'record': record,
            'audit': [{'source_probes': [record]}]}


def item(kind='source_violation', identifier='B1'):
    return {'id': identifier, 'kind': kind, 'claim': 'The proposed call has an unresolved argument.',
            'source': {'name': 'parent.py', 'sha256': digest(SOURCE), 'start': 1, 'end': 2},
            'reason': 'The source signature takes one argument; the proposal does not specify it.',
            'limits': 'Source-cited interpretation; this says nothing about numerical performance.'}


def behavioral(state):
    row = item('behavioral_counterexample')
    row['claim'] = 'For the specified finite input the bound helper does not return its input unchanged.'
    row['reason'] = 'The finite observation contradicts the stated identity example, not every possible input.'
    row['probe'] = {'number': 1, 'evidence_sha256': state['record']['evidence_sha256'],
                    'scalars': {'offset': 1, 'same': False}}
    return row


def validate(state, document):
    return validate_review_evidence(document, source_files={'parent.py': SOURCE},
                                    audit=state['audit'], worker_directory=state['directory'], image=IMAGE)


def document(row=None, section='blockers'):
    value = {'blockers': [], 'recommendations': []}
    if row is not None:
        value[section] = [row]
    return value


def rewrite_receipt(state, **changes):
    state['evidence'].update(changes)
    state['record'].update(changes)
    state['record']['evidence_sha256'] = write_json(state['output'] / 'evidence.json', state['evidence'])


def test_source_violation_does_not_require_execution(state):
    state['audit'] = []
    result = validate(state, document(item()))
    assert len(result['blockers']) == 1
    evidence = result['controller_evidence']['items']['B1']
    assert evidence['basis'] == 'source_cited_model_opinion_not_proof'
    assert evidence['source_span_sha256'] == digest(SOURCE)
    assert validate(state, result) == result


@pytest.mark.parametrize('kind', ['resource_risk', 'hypothesis'])
@pytest.mark.parametrize('section', ['blockers', 'recommendations', 'unverified_opinions'])
def test_unverified_estimates_cannot_become_vetoes_or_corrections(state, kind, section):
    row = item(kind)
    row['claim'] = 'Historical peak RSS plus this array necessarily exceeds the memory limit.'
    doc = document()
    doc[section] = [row]
    result = validate(state, doc)
    assert result['blockers'] == result['recommendations'] == []
    assert result['unverified_opinions'] == [row]
    assert validate(state, result) == result


def test_completed_current_session_probe_is_bound_without_claiming_causality(state):
    result = validate(state, document(behavioral(state), 'recommendations'))
    annotation = result['controller_evidence']['items']['B1']
    assert annotation['basis'] == 'executed_finite_probe_not_causal_proof'
    assert annotation['syntactic_module_calls'] == ['transform']
    assert annotation['observed_scalars'] == {'offset': 1, 'same': False}
    assert 'does not prove' in result['controller_evidence']['limitations']
    assert validate(state, result) == result


@pytest.mark.parametrize('mutation', [
    lambda row: row.pop('probe'),
    lambda row: row['probe'].update(number=2),
    lambda row: row['probe'].update(number=True),
    lambda row: row['probe'].update(evidence_sha256='0' * 64),
    lambda row: row['probe'].update(scalars={'offset': 2}),
    lambda row: row['probe'].update(scalars={'offset': 1.0}),
    lambda row: row['probe'].update(scalars={'same': 0}),
    lambda row: row['probe'].update(scalars={'missing': 1}),
    lambda row: row['probe'].update(scalars={}),
    lambda row: row['probe'].update(evidence_path='/arbitrary/path'),
])
def test_missing_fabricated_or_misstated_probe_cannot_elevate_advice(state, mutation):
    row = behavioral(state)
    mutation(row)
    with pytest.raises(ReviewEvidenceError):
        validate(state, document(row))


@pytest.mark.parametrize('mutation', [
    lambda state: state.update(audit=[]),
    lambda state: state['audit'].append({'source_probes': [state['record']]}),
    lambda state: state['record'].update(evidence_path=str(state['directory'] / 'foreign.json')),
    lambda state: state['record'].update(source_name='foreign.py'),
    lambda state: state['record'].update(accepted=False),
    lambda state: state['record'].update(scalars={'offset': 50}),
])
def test_registry_is_current_unique_and_authoritative(state, mutation):
    row = behavioral(state)
    mutation(state)
    with pytest.raises(ReviewEvidenceError):
        validate(state, document(row))


@pytest.mark.parametrize('changes', [
    {'status': 'failed'}, {'job_status': 'running'}, {'exit_code': 1}, {'exit_code': False},
    {'image': 'sha256:' + 'b' * 64}, {'source_sha256': '0' * 64},
    {'result_sha256': '0' * 64}, {'probe_sha256': '0' * 64},
    {'expected_fields': ['other']}, {'scalars': {'offset': 8}},
])
def test_failed_incomplete_or_wrong_identity_probe_is_rejected(state, changes):
    rewrite_receipt(state, **changes)
    with pytest.raises(ReviewEvidenceError):
        validate(state, document(behavioral(state)))


@pytest.mark.parametrize('relative', [
    'evidence.json', 'input/source.py', 'input/model_probe.py',
    'jobs/probe/output/probe_result.json', 'jobs/probe/job.json',
])
def test_saved_evidence_file_tampering_fails_closed(state, relative):
    path = state['output'] / relative
    path.write_text('{}')
    with pytest.raises(ReviewEvidenceError):
        validate(state, document(behavioral(state)))


@pytest.mark.parametrize('relative', ['input/source.py', 'jobs/probe/output/probe_result.json'])
def test_missing_and_linked_files_fail_closed(state, relative):
    path = state['output'] / relative
    original = path.read_bytes()
    path.unlink()
    with pytest.raises(ReviewEvidenceError):
        validate(state, document(behavioral(state)))
    target = state['directory'] / 'foreign'
    target.write_bytes(original)
    path.symlink_to(target)
    with pytest.raises(ReviewEvidenceError, match='symbolic'):
        validate(state, document(behavioral(state)))


@pytest.mark.parametrize('code', [
    'def probe(module):\n    return {"offset": 1, "same": False}\n',
    'def probe(module):\n    x = 2\n    return {"offset": (x + 1) - x, "same": False}\n',
])
def test_constant_or_retyped_formula_is_not_bound_function_behavior(state, code):
    (state['output'] / 'input/model_probe.py').write_text(code)
    rewrite_receipt(state, probe_sha256=digest(code))
    with pytest.raises(ReviewEvidenceError, match='direct bound module'):
        validate(state, document(behavioral(state)))


def test_saved_probe_style_function_alias_is_supported(state):
    code = ('def probe(module):\n    function = module.transform\n'
            '    return {"offset": function(2) - 2, "same": False}\n')
    (state['output'] / 'input/model_probe.py').write_text(code)
    job_path = state['output'] / 'jobs/probe/job.json'
    job = json.loads(job_path.read_text())
    job['spec']['source_files']['model_probe.py'] = digest(code)
    job['fingerprint'] = digest(json.dumps(job['spec'], sort_keys=True))
    write_json(job_path, job)
    rewrite_receipt(state, probe_sha256=digest(code), job_fingerprint=job['fingerprint'])
    result = validate(state, document(behavioral(state)))
    assert result['controller_evidence']['items']['B1']['syntactic_module_calls'] == ['transform']


def test_reassigned_function_alias_is_not_an_invocation_binding(state):
    code = ('def probe(module):\n    function = module.transform\n'
            '    function = lambda x: x + 1\n'
            '    return {"offset": function(2) - 2, "same": False}\n')
    (state['output'] / 'input/model_probe.py').write_text(code)
    rewrite_receipt(state, probe_sha256=digest(code))
    with pytest.raises(ReviewEvidenceError, match='single-assignment alias'):
        validate(state, document(behavioral(state)))


@pytest.mark.parametrize('mutate', [
    lambda row: row.update(kind='invented'),
    lambda row: row.update(reason=''),
    lambda row: row.update(limits=''),
    lambda row: row.update(action='Unverified alternative prescription'),
    lambda row: row['source'].update(name='../parent.py'),
    lambda row: row['source'].update(sha256='0' * 64),
    lambda row: row['source'].update(start=0),
    lambda row: row['source'].update(end=3),
    lambda row: row['source'].update(start=True),
    lambda row: row['source'].update(extra='ignored'),
])
def test_item_shape_and_exact_source_spans(state, mutate):
    row = item()
    mutate(row)
    with pytest.raises(ReviewEvidenceError):
        validate(state, document(row))


def test_free_form_recipe_outside_typed_items_is_rejected(state):
    with pytest.raises(ReviewEvidenceError):
        validate(state, dict(document(), verdict='Apply this unverified formula as a correction'))


def test_duplicate_ids_and_controller_annotation_forgery_are_rejected(state):
    with pytest.raises(ReviewEvidenceError, match='unique'):
        validate(state, {'blockers': [item()], 'recommendations': [item()]})
    result = validate(state, document(item()))
    result['controller_evidence']['items']['B1']['basis'] = 'proved_correct'
    with pytest.raises(ReviewEvidenceError, match='annotations'):
        validate(state, result)


def test_output_does_not_alias_mutable_model_draft(state):
    draft = document(item())
    expected = deepcopy(draft)
    result = validate(state, draft)
    result['blockers'][0]['claim'] = 'changed'
    assert draft == expected


def test_prompt_states_small_schema_and_inference_limits():
    assert len(REVIEW_EVIDENCE_INSTRUCTIONS) < 2800
    assert 'unverified_opinions' in REVIEW_EVIDENCE_INSTRUCTIONS
    assert 'not prove' in REVIEW_EVIDENCE_INSTRUCTIONS
    assert 'does not prove' in LIMITATIONS
