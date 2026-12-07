"""Reference-free evidence remains independent of unchanged supplied scores."""
from copy import deepcopy
import json
import pytest

from bioalgo.reference_free_evidence import (
    bind_reference_world, reference_world_feedback, scoring_rules_sha256)
from bioalgo.campaign_evidence import paired_comparison, comparison_initial_files
from bioalgo.campaign_decision_facts import decision_facts
from bioalgo.copykat_multimodal import real_feedback_view


def digest(char):
    return char * 64


def raw_world(candidate_sha='a', pcc=.2, case='206003-empirical_nb-ambient'):
    provenance = {'schema_version': 1, 'provenance': 'verified_panel_receipt',
        **{key: digest(str(index)) for index, key in enumerate((
            'source_manifest_sha256', 'source_arrays_sha256', 'truth_manifest_sha256',
            'truth_arrays_sha256', 'baseline_manifest_sha256', 'baseline_arrays_sha256'))}}
    app = {'status': 'completed', 'observation_manifest_sha256': digest('6'),
        'candidate_sha256': digest(candidate_sha), 'candidate_arguments': [],
        'image': 'container@sha256:' + digest('f'), 'input_sha256': digest('7'),
        'io_contract': 'npz_multimodal_v2', 'output_resolution': 'bin', 'genes_per_bin': 25,
        'job': {'log_path': '/SECRET/patient.log'}}
    view = {'manifest_sha256': digest('6'), 'source_observation_sha256': digest('0'),
        'source_arrays_sha256': digest('1'), 'reference_mode': 'inferred',
        'with_image': False, 'truth_used': False}
    row = {'id': case, 'family': 'empirical_nb', 'scenario': 'ambient', 'seed': 206003,
        'view_manifest_sha256': digest('6'), 'source_observation_sha256': digest('0'),
        'truth_manifest_sha256': digest('2'), 'baseline_manifest_sha256': digest('4'),
        'application': app, 'candidate': {'PCC': pcc, 'Gain_AUC': .7, 'Loss_AUC': .6, 'Macro_AUC': .65},
        'CopyKAT': {'PCC': .4, 'Gain_AUC': .8, 'Loss_AUC': .6, 'Macro_AUC': .7},
        'fixed_domain_entries': 123, 'eligible_entries': 180,
        'full_coverage': 1., 'domain_coverage': 1., 'negative_rmse': .2,
        'negative_altered_fraction': .1, 'failure': None,
        'mechanism_diagnostics': {'stages': [{'stage': 'baseline', 'reference_count': 25}],
                                 'SECRET': 'patient'}}
    return row, provenance, view


def world(candidate_sha='a', pcc=.2, case='206003-empirical_nb-ambient'):
    row, provenance, view = raw_world(candidate_sha, pcc, case)
    row['reference_free_binding'] = bind_reference_world(row, provenance, digest('8'),
                                                       {'code_sha256': digest(candidate_sha)}, view)
    assert row['reference_free_binding']['status'] == 'verified'
    return reference_world_feedback(row)


def feedback(*worlds, code='a', current='parent', parent=None):
    return {'measurement_identity': {'candidate_id': current, 'parent_id': parent, 'code_sha256': digest(code)},
        'real_public_selection': {'reference_capability': {
            'status': 'failed', 'checks': {'positive_accuracy': False}, 'worlds': list(worlds),
            'summary': {'planned': len(worlds), 'measured': len(worlds)}}}}


def compare(previous=None, current=None):
    previous = feedback(world()) if previous is None else previous
    current = feedback(world('b', .3), code='b', current='child', parent='parent') if current is None else current
    return paired_comparison({'id': 'parent', 'code': {'sha256': digest('a')}}, previous,
                             'child', current, current_code_sha256=digest('b'))


def test_same_content_pairs_different_candidates_and_keeps_scopes():
    doc = compare()
    assert doc['scope'] == doc['summary']['scope'] == 'supplied_reference'
    assert doc['summary']['paired_PCC_or_Macro_AUC_cells'] == 0
    ref = doc['reference_free']
    assert ref['summary']['strict_paired_worlds'] == 1
    assert ref['summary']['improved_cells'] == 1
    assert ref['cases'][0]['metrics']['PCC']['candidate']['delta'] == pytest.approx(.1)
    assert doc['summary']['reference_free'] == ref['summary']
    assert ref['cases'][0]['mechanism_diagnostics']['current']['stages'][0]['reference_count'] == 25
    assert 'SECRET' not in json.dumps(doc)


@pytest.mark.parametrize('field', ['source_manifest_sha256', 'source_arrays_sha256',
    'truth_manifest_sha256', 'truth_arrays_sha256', 'baseline_manifest_sha256',
    'baseline_arrays_sha256', 'scoring_rules_sha256', 'input_sha256',
    'candidate_arguments_sha256', 'execution_image_sha256', 'io_contract',
    'output_resolution', 'genes_per_bin'])
def test_same_counts_are_not_content_identity(field):
    c = world('b', .3)
    c['binding'][field] = {'io_contract': 'npz_v1', 'output_resolution': 'gene',
                          'genes_per_bin': 50}.get(field, digest('9'))
    doc = compare(current=feedback(c))
    case = doc['reference_free']['cases'][0]
    assert case['status'] in ('binding_unknown', 'content_or_protocol_mismatch')
    assert case['metrics']['PCC']['candidate']['delta'] is None
    assert doc['reference_free']['summary']['equal_cells'] == 0


@pytest.mark.parametrize('mutation', ['candidate', 'source', 'truth', 'baseline', 'input', 'view',
    'view_source', 'view_arrays', 'view_mode', 'view_image', 'view_truth', 'contract', 'resolution', 'failure'])
def test_fresh_binding_requires_verified_source_view_and_application(mutation):
    row, prov, view = raw_world()
    if mutation == 'candidate':
        row['application']['candidate_sha256'] = digest('b')
    elif mutation in ('source', 'truth', 'baseline'):
        key = {'source': 'source_observation_sha256', 'truth': 'truth_manifest_sha256',
               'baseline': 'baseline_manifest_sha256'}[mutation]
        row[key] = digest('9')
    elif mutation == 'input':
        row['application'].pop('input_sha256')
    elif mutation == 'view':
        row['application']['observation_manifest_sha256'] = digest('9')
    elif mutation == 'view_source':
        view['source_observation_sha256'] = digest('9')
    elif mutation == 'view_arrays':
        view['source_arrays_sha256'] = digest('9')
    elif mutation == 'view_mode':
        view['reference_mode'] = 'supplied'
    elif mutation == 'view_image':
        view['with_image'] = True
    elif mutation == 'view_truth':
        view['truth_used'] = True
    elif mutation == 'contract':
        row['application']['io_contract'] = 'SECRET'
    elif mutation == 'resolution':
        row['application']['genes_per_bin'] = None
    elif mutation == 'failure':
        row['failure'] = 'SECRET'
    result = bind_reference_world(row, prov, digest('8'), {'code_sha256': digest('a')}, view)
    assert result == {'status': 'unknown', 'reason': 'binding_missing_or_invalid'}


def test_relocated_view_manifest_does_not_break_same_input_pairing():
    r, prov, v = raw_world('b', .3)
    r['view_manifest_sha256'] = r['application']['observation_manifest_sha256'] = v['manifest_sha256'] = digest('9')
    r['reference_free_binding'] = bind_reference_world(r, prov, digest('8'), {'code_sha256': digest('b')}, v)
    assert compare(current=feedback(reference_world_feedback(r)))['reference_free']['cases'][0]['status'] == 'paired'


@pytest.mark.parametrize('candidate', ['a', 'c'])
def test_wrong_current_candidate_identity_is_not_paired(candidate):
    doc = compare(current=feedback(world(candidate, .3)))
    assert doc['reference_free']['cases'][0]['status'] == 'candidate_identity_mismatch'
    assert doc['reference_free']['summary']['paired_PCC_or_Macro_AUC_cells'] == 0


def test_legacy_missing_provenance_is_unknown_not_unchanged():
    c = world('b')
    c.pop('binding')
    doc = compare(current=feedback(c))
    assert doc['reference_free']['cases'][0]['status'] == 'binding_unknown'
    assert doc['reference_free']['summary']['equal_cells'] == 0
    aggregate_only = {'real_public_selection': {'reference_capability': {'by_seed': {'206003': []}}}}
    doc = compare(previous=aggregate_only)
    assert doc['reference_free']['cases'][0]['status'] == 'parent_not_measured'
    assert doc['reference_free']['summary']['parent_cases'] == 0


def test_missing_undefined_failed_measurements_never_become_zero():
    r, prov, view = raw_world('b')
    r['candidate']['PCC'] = None
    del r['candidate']['Gain_AUC']
    r['reference_free_binding'] = bind_reference_world(r, prov, digest('8'), {'code_sha256': digest('b')}, view)
    c = reference_world_feedback(r)
    doc = compare(current=feedback(c))
    case = doc['reference_free']['cases'][0]
    assert case['metrics']['PCC']['candidate']['current']['status'] == 'undefined'
    assert case['metrics']['Gain_AUC']['candidate']['current']['status'] == 'missing'
    assert case['metrics']['PCC']['candidate']['delta'] is None
    c['execution'] = 'execution_or_scoring_failed'
    case = compare(current=feedback(c))['reference_free']['cases'][0]
    assert case['status'] == 'execution_or_scoring_failed'
    assert case['metrics']['Macro_AUC']['candidate']['delta'] is None


@pytest.mark.parametrize('field', ['fixed_domain_entries', 'eligible_entries'])
def test_missing_or_different_counts_with_identical_content_are_unpaired(field):
    for value in (None, 999):
        c = world('b')
        c['domain_counts'][field] = value
        case = compare(current=feedback(c))['reference_free']['cases'][0]
        assert case['status'] == 'domain_count_unknown_or_mismatch'
        assert case['metrics']['PCC']['candidate']['delta'] is None


def test_duplicate_worlds_and_fixed_baseline_drift_are_explicit():
    with pytest.raises(ValueError, match='Duplicate reference-free world'):
        compare(current=feedback(world('b'), world('b')))
    c = world('b')
    c['metrics']['CopyKAT']['PCC']['value'] = .9
    case = compare(current=feedback(c))['reference_free']['cases'][0]
    assert case['status'] == 'baseline_measurement_mismatch'
    assert case['metrics']['PCC']['candidate']['delta'] is None


def test_real_feedback_handoff_includes_worlds_but_not_private_application():
    row, prov, view = raw_world()
    row['reference_free_binding'] = bind_reference_world(row, prov, digest('8'), {'code_sha256': digest('a')}, view)
    result = real_feedback_view({'reference_capability': {'status': 'failed', 'rows': [row]}})
    assert result['reference_capability']['worlds'][0]['binding']['status'] == 'verified'
    assert 'SECRET' not in json.dumps(result)


def test_independent_scope_paging_preserves_every_case_and_scalar():
    previous = feedback(*(world(case=f'world-{i:03d}') for i in range(60)))
    current = feedback(*(world('b', .3, case=f'world-{i:03d}') for i in range(60)), code='b', current='child', parent='parent')
    doc = compare(previous, current)
    # Mixed table, long enough to require independent pages even if one scope is tiny.
    doc['cases'] = [{'case_id': 'supplied/' + str(i), 'values': list(range(200))} for i in range(30)]
    files = comparison_initial_files(doc, max_bytes=20000)
    assert len(files) > 3
    assert all(len(text.encode('utf-8')) <= 20000 for text in files.values())
    manifest = json.loads(files['comparison.json'])
    rebuilt = {}
    for scope, block in [('supplied_reference', manifest), ('reference_free', manifest['reference_free'])]:
        rows = []
        for index in block['case_pages']:
            page = json.loads(files[index['file']])
            assert page['identity'] == doc['identity']
            assert page['scope'] == index['scope'] == scope
            assert [r['case_id'] for r in page['cases']] == index['case_ids']
            rows.extend(page['cases'])
        rebuilt[scope] = rows
    assert rebuilt['supplied_reference'] == doc['cases']
    assert rebuilt['reference_free'] == doc['reference_free']['cases']
    with pytest.raises(ValueError, match='complete comparison case'):
        comparison_initial_files(doc, max_bytes=1000)


def test_compact_decision_facts_check_reference_identity_without_supplied_cases():
    previous = feedback(*(world(case=f'w-{i}') for i in range(60)))
    current = feedback(*(world('b', .3, case=f'w-{i}') for i in range(60)), code='b', current='child', parent='parent')
    doc = compare(previous, current)
    facts = decision_facts(current, doc)
    ref = facts['real']['reference_capability']
    assert ref['checks'] == {'positive_accuracy': False}
    assert ref['paired_summary']['improved_cells'] == 60
    assert 'worlds' not in ref and 'cases' not in ref
    assert len(json.dumps(facts)) < 5000
    doc['identity']['current_code_sha256'] = digest('c')
    with pytest.raises(ValueError, match='identity'):
        decision_facts(current, doc)


@pytest.mark.parametrize('tamper', ['metric', 'delta', 'binding', 'domain', 'missing', 'duplicate'])
def test_compact_facts_refuse_tampered_scoped_comparison(tamper):
    current = feedback(world('b', .3), code='b', current='child', parent='parent')
    doc = compare(current=current)
    case = doc['reference_free']['cases'][0]
    if tamper == 'metric':
        case['metrics']['PCC']['candidate']['current']['value'] = .9
    elif tamper == 'delta':
        case['metrics']['PCC']['candidate']['delta'] = 0.
    elif tamper == 'binding':
        case['parent_binding']['input_sha256'] = digest('9')
    elif tamper == 'domain':
        case['parent_domain_counts']['eligible_entries'] = 1
    elif tamper == 'missing':
        current['real_public_selection']['reference_capability']['worlds'].append(world('b', case='missing-world'))
    else:
        doc['reference_free']['cases'].append(deepcopy(case))
    with pytest.raises(ValueError, match='reference-free|Reference-free|Unbound'):
        decision_facts(current, doc)


def test_rules_identity_hashes_code_only_and_is_stable():
    first = scoring_rules_sha256()
    assert len(first) == 64 and first == scoring_rules_sha256()


def test_unchanged_supplied_cells_do_not_hide_reference_free_improvement():
    def supplied():
        return {'family': 'empirical_nb', 'scenario': 'ambient',
                'metrics': {method: {metric: {'mean': .5, 'defined': 1, 'planned': 1}
                            for metric in ('PCC', 'Gain_AUC', 'Loss_AUC', 'Macro_AUC')}
                            for method in ('candidate', 'CopyKAT')}}
    old, new = feedback(world()), feedback(world('b', .3))
    old['development_by_seed'] = {'206003': [supplied()]}
    new['development_by_seed'] = {'206003': [supplied()]}
    doc = compare(old, new)
    assert doc['summary']['equal_cells'] == 2
    assert doc['summary']['reference_free']['improved_cells'] == 1
    assert doc['summary']['reference_free']['equal_cells'] == 1
    assert doc['cases'][0]['metrics']['PCC']['candidate']['delta'] == 0.
    assert doc['reference_free']['cases'][0]['metrics']['PCC']['candidate']['delta'] > 0.


@pytest.mark.parametrize('receipt_state', ['valid', 'missing', 'malformed'])
def test_full_evaluator_to_feedback_to_pairing_with_receipt_bound_inputs(tmp_path, monkeypatch, receipt_state):
    from bioalgo import copykat_capabilities, real_execution, copykat_native
    from bioalgo.util import sha256, write_json
    original = tmp_path / 'original.json'
    original.write_text('{}')
    calls = {'apply': 0, 'score': 0}
    template, provenance, receipt = raw_world()
    provenance['source_manifest_sha256'] = sha256(original)
    def view(source, output, **kwargs):
        assert kwargs == {'reference_mode': 'inferred'}
        output.mkdir(parents=True)
        target = write_json(output / 'manifest.json', {'modality': 'reference_free'})
        if receipt_state == 'valid':
            write_json(output / 'capability-view.json', {**receipt,
                'manifest_sha256': sha256(target), 'source_observation_sha256': sha256(original)})
        elif receipt_state == 'malformed':
            (output / 'capability-view.json').write_text('{broken')
        return str(target)
    def apply(view, candidate, output, **kwargs):
        calls['apply'] += 1
        assert kwargs['timeout'] == 7
        return {**template['application'], 'candidate_sha256': candidate['code_sha256'],
                'observation_manifest_sha256': sha256(view), 'prediction': 'not-opened'}
    def score(*args):
        calls['score'] += 1
        return {key: value for key, value in template.items() if key in
            ('candidate', 'CopyKAT', 'fixed_domain_entries', 'eligible_entries',
             'full_coverage', 'domain_coverage', 'negative_rmse',
             'negative_altered_fraction', 'truth_manifest_sha256', 'baseline_manifest_sha256')}
    monkeypatch.setattr(copykat_capabilities, 'prepare_capability_view', view)
    monkeypatch.setattr(real_execution, 'apply_candidate', apply)
    monkeypatch.setattr(copykat_native, 'score_simulation', score)
    case = {'id': template['id'], 'seed': template['seed'], 'family': template['family'],
        'scenario': template['scenario'], 'observation_manifest': str(original),
        'truth_manifest': 'not-opened', 'baseline': 'not-opened',
        'reference_free_provenance': provenance}
    results = []
    for letter in ('a', 'b'):
        result = copykat_capabilities.evaluate_reference_free(tmp_path, {'cases': [case]},
            {'code_sha256': digest(letter)}, tmp_path / letter, image='not-run', limits={}, timeout=7)
        assert result['rows'][0]['reference_free_binding']['status'] == ('verified' if receipt_state == 'valid' else 'unknown')
        assert result['checks']['execution'] is True
        assert set(result['checks']) == {'complete_cases', 'execution', 'coverage', 'positive_accuracy', 'negative_controls'}
        results.append({'real_public_selection': real_feedback_view({'reference_capability': result})})
    doc = compare(*results)
    assert doc['reference_free']['summary']['strict_paired_worlds'] == (1 if receipt_state == 'valid' else 0)
    assert calls == {'apply': 2, 'score': 2}


def test_unknown_rules_binding_does_not_fabricate_measurement_or_scientific_failure():
    row, prov, view = raw_world()
    row['reference_free_binding'] = bind_reference_world(row, prov, None, {'code_sha256': digest('a')}, view)
    result = reference_world_feedback(row)
    assert result['binding']['status'] == 'unknown'
    assert result['execution'] == 'completed'
    assert result['metrics']['candidate']['PCC']['value'] == .2


def test_explicit_unknown_capability_has_no_worlds_and_stays_null_in_facts():
    current = feedback(code='b', current='child', parent='parent')
    current['real_public_selection']['reference_capability'] = None
    doc = compare(current=current)
    assert doc['reference_free']['summary']['current_cases'] == 0
    assert doc['reference_free']['cases'][0]['status'] == 'current_not_measured'
    assert doc['reference_free']['summary']['equal_cells'] == 0
    facts = decision_facts(current, doc)
    assert facts['real']['reference_capability'] is None


def test_actual_export_input_hash_is_path_and_zip_time_independent(tmp_path):
    """Real adapters on 4x50 synthetic integers; no candidate or scorer execution."""
    import numpy as np
    import zipfile
    from bioalgo.copykat_capabilities import prepare_capability_view
    from bioalgo.live import export_candidate_inputs
    from bioalgo.util import sha256, write_json
    original = tmp_path / 'original'
    original.mkdir()
    counts = np.arange(1, 201, dtype=np.int64).reshape(4, 50)
    archive = original / 'observations.npz'
    np.savez_compressed(archive, counts=counts, count_mask=np.ones((4, 50), bool),
        reference_mask=np.array([True, False, False, False]),
        coordinates=np.arange(8, dtype=float).reshape(4, 2),
        spot_ids=np.array(['s0', 's1', 's2', 's3']), section_ids=np.array(['sec'] * 4),
        gene_ids=np.array([f'g{i}' for i in range(50)]),
        chromosomes=np.array(['1'] * 25 + ['2'] * 25), starts=np.arange(50) * 100,
        ends=np.arange(50) * 100 + 1)
    manifest = write_json(original / 'manifest.json', {'id': 'small-export-fixture',
        'storage_format': 'npz', 'origin': 'simulation', 'arrays_file': archive.name,
        'arrays_sha256': sha256(archive)})
    exported = []
    for name in ('candidate-alpha', 'other-candidate-beta'):
        view = prepare_capability_view(manifest, tmp_path / name / 'view', reference_mode='inferred')
        exported.append(export_candidate_inputs(view, tmp_path / name / 'workspace',
            io_contract='npz_multimodal_v2', output_resolution='bin', genes_per_bin=25))
    assert exported[0].parent != exported[1].parent
    assert sha256(exported[0]) == sha256(exported[1])
    for item in exported:
        with zipfile.ZipFile(item) as archive:
            assert {info.date_time for info in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}
            assert all('candidate' not in info.filename for info in archive.infolist())
        with np.load(item, allow_pickle=False) as arrays:
            assert np.array_equal(arrays['counts'], counts)
            assert not arrays['reference_mask'].any()
            assert arrays['gene_to_bin'].shape == (50,)


def test_scoring_identity_covers_loader_source_and_numeric_runtime(monkeypatch):
    from pathlib import Path
    import importlib.metadata
    baseline = scoring_rules_sha256()
    original_read = Path.read_bytes
    def read(path):
        content = original_read(path)
        return content + b'\n# changed loader semantics\n' if path.name == 'artifact_storage.py' else content
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'read_bytes', read)
        assert scoring_rules_sha256() != baseline
    original_version = importlib.metadata.version
    with monkeypatch.context() as patch:
        patch.setattr(importlib.metadata, 'version', lambda name: 'different-runtime' if name == 'numpy' else original_version(name))
        assert scoring_rules_sha256() != baseline


def test_migration_mismatch_explains_fields_without_allowing_deltas():
    c = world('b', .3)
    c['binding'].update(output_resolution='gene', genes_per_bin=None, input_sha256=digest('9'))
    doc = compare(current=feedback(c))['reference_free']
    expected = ['binding.genes_per_bin', 'binding.input_sha256', 'binding.output_resolution']
    assert doc['cases'][0]['content_or_protocol_mismatch_fields'] == expected
    assert doc['summary']['content_or_protocol_mismatch_field_counts'] == dict.fromkeys(expected, 1)
    assert doc['cases'][0]['status'] == 'content_or_protocol_mismatch'
    assert doc['cases'][0]['metrics']['PCC']['candidate']['delta'] is None
    assert doc['summary']['strict_paired_worlds'] == 0


def test_missing_binding_does_not_invent_protocol_difference():
    c = world('b', .3)
    c.pop('binding')
    doc = compare(current=feedback(c))['reference_free']
    assert doc['cases'][0]['status'] == 'binding_unknown'
    assert doc['cases'][0]['content_or_protocol_mismatch_fields'] == []
    assert doc['summary']['content_or_protocol_mismatch_field_counts'] == {}


def test_paired_candidate_change_is_not_an_input_protocol_difference():
    doc = compare()['reference_free']
    assert doc['cases'][0]['content_or_protocol_mismatch_fields'] == []
    assert doc['summary']['content_or_protocol_mismatch_field_counts'] == {}
    assert doc['summary']['strict_paired_worlds'] == 1
