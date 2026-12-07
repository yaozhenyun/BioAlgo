"""Archive-wide navigation must not duplicate every candidate's case tables."""
import copy
import json
from pathlib import Path

import pytest

from bioalgo.campaign_decision_facts import decision_facts
from bioalgo.copykat_protocol import FAMILIES, SCENARIOS
from bioalgo.planning_evidence import (acceptance_state, canonical_sha, load_evidence_registry,
                                      planning_evidence_files, render_experiment_evidence)
from bioalgo.worker_documents import make_json_read_tool
from test_experiment_manager import proposal
from test_planning_evidence import evidence


@pytest.fixture
def large_archive():
    base = json.loads((Path(__file__).parent / 'fixtures/cohort_feedback_four_patient_failures.json').read_text())
    rows = [{'family': family, 'scenario': scenario,
             'metrics': {method: {metric: {'mean': .6123456789012345, 'defined': 1, 'planned': 1}
                                  for metric in ('PCC', 'Gain_AUC', 'Loss_AUC', 'Macro_AUC')}
                         for method in ('candidate', 'CopyKAT')},
             'failures': [], 'coverage': [1.0],
             'execution_summaries': [{'status': 'completed', 'exit_code': 0, 'signal': None,
                                      'elapsed_seconds': 7.641158990001713, 'max_rss_kib': 674464,
                                      'oom_confirmed': None, 'resource_provenance': 'GNU_time_candidate_writable_capture'}]}
            for family in FAMILIES for scenario in SCENARIOS]
    base['real_public_selection']['reference_capability'] = {
        'status': 'failed', 'checks': {'execution': True, 'positive_accuracy': False},
        'summary': {'planned': 60, 'measured': 60, 'reference_mode': 'inferred'},
        'metrics': rows, 'by_seed': {str(seed): {'metrics': rows} for seed in (206003, 306007, 306108)}}
    records, feedback = [], {}
    # archive_context can expose ten recent candidates plus an earlier incumbent.
    for i in range(11):
        identifier = 'seed' if i == 0 else f'round-{i:03d}'
        digest = f'{i:064x}'
        records.append({'id': identifier, 'code': {'sha256': digest}, 'correctness': 'passed'})
        document = copy.deepcopy(base)
        document['measurement_identity'].update(candidate_id=identifier, code_sha256=digest)
        feedback[identifier] = document
    archive = [{'id': row['id'], 'code_sha256': row['code']['sha256']} for row in records]
    return records, feedback, archive


def test_complete_large_archive_fits_and_all_case_facts_remain_readable_and_citable(tmp_path, large_archive):
    records, feedback, archive = large_archive
    files = planning_evidence_files(records, lambda row: feedback[row['id']])
    catalog = json.loads(files['evidence_catalog.json'])
    registry = load_evidence_registry(files, archive)
    old_catalog = copy.deepcopy(catalog)
    for entry in old_catalog['candidates']:
        entry['acceptance'] = acceptance_state(registry[entry['candidate_id']]['facts'])
    assert len(json.dumps(old_catalog, separators=(',', ':')).encode()) > 240000
    assert all(len(value.encode()) <= 240000 for value in files.values())
    assert len(catalog['candidates']) == len(registry) == 11
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    reader = make_json_read_tool(tmp_path, files)
    for entry in catalog['candidates']:
        identifier = entry['candidate_id']
        expected = decision_facts(feedback[identifier])
        expected['archive_correctness_passed'] = True
        assert registry[identifier]['facts'] == json.loads(files[entry['file']]) == expected
        assert entry['facts_sha256'] == canonical_sha(expected)
        assert registry[identifier]['acceptance'] == acceptance_state(expected)
        assert entry['acceptance']['failed_or_unknown_targets'] == acceptance_state(expected)['failed_or_unknown_targets']
        pointer = entry['detail_pointers']['reference_capability'] + '/by_seed/306108/metrics/19/metrics/candidate/PCC/mean'
        selected = json.loads(reader.invoke({'path': entry['file'], 'pointer': pointer}))
        assert selected['ok'] and selected['complete'] and selected['value'] == .6123456789012345
        ref = {'scope': 'selected_parent', 'candidate_id': identifier, 'code_sha256': entry['code_sha256'],
               'pointer': pointer, 'claimed_value': selected['value']}
        sidecar = render_experiment_evidence(proposal(identifier), [ref], [entry['reference_examples']['failed_check']], registry)
        assert sidecar['evidence_refs'][0]['value'] == selected['value']


@pytest.mark.parametrize('mutation', ['summary', 'pointer', 'details', 'missing_candidate', 'schema'])
def test_catalog_projection_and_full_details_still_fail_closed(evidence, mutation):
    files, archive, _ = evidence
    files = dict(files)
    catalog = json.loads(files['evidence_catalog.json'])
    entry = catalog['candidates'][0]
    if mutation == 'summary':
        entry['acceptance']['reference_capability']['status'] = 'passed'
    elif mutation == 'pointer':
        entry['detail_pointers']['reference_capability'] = '/real/metrics'
    elif mutation == 'details':
        facts = json.loads(files[entry['file']])
        facts['real']['reference_capability'] = {'by_seed': {'306108': {'PCC': .99}}}
        files[entry['file']] = json.dumps(facts)
    elif mutation == 'missing_candidate':
        catalog['candidates'].pop()
    else:
        catalog['schema_version'] = 3
    files['evidence_catalog.json'] = json.dumps(catalog)
    with pytest.raises(ValueError):
        load_evidence_registry(files, archive)


def test_legacy_full_catalog_remains_verifiable(evidence):
    files, archive, registry = evidence
    files = dict(files)
    catalog = json.loads(files['evidence_catalog.json'])
    catalog['schema_version'] = 1
    for entry in catalog['candidates']:
        entry['acceptance'] = acceptance_state(registry[entry['candidate_id']]['facts'])
        del entry['detail_pointers']
    files['evidence_catalog.json'] = json.dumps(catalog)
    legacy = load_evidence_registry(files, archive)
    assert {k: row['facts'] for k, row in legacy.items()} == {k: row['facts'] for k, row in registry.items()}


def test_unknown_reference_capability_remains_null(large_archive):
    records, feedback, archive = large_archive
    feedback['seed']['real_public_selection']['reference_capability'] = None
    files = planning_evidence_files(records[:1], lambda row: feedback[row['id']])
    registry = load_evidence_registry(files, archive[:1])
    assert registry['seed']['facts']['real']['reference_capability'] is None
    assert json.loads(files['evidence_catalog.json'])['candidates'][0]['acceptance']['reference_capability'] is None
