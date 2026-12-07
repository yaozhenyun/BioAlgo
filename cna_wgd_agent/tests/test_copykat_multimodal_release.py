"""Offline release-scope tests; no candidate or CopyKAT execution."""
from copy import deepcopy
from pathlib import Path

import pytest

from bioalgo import copykat_multimodal_release as release
from bioalgo.util import sha256, write_json


def replay_fixture():
    validation = {'rows': [{'family': family, 'scenario': 'cna', 'observation_manifest': family + '-supplied',
        'prediction': family + '-prediction'} for family in ('empirical_nb', 'empirical_resample')]}
    reference = {'rows': [{**row, 'reference_free_observation': row['family'] + '-inferred'} for row in validation['rows']]}
    prepared = {'sections': {sid: {'with_he': sid + '-he', 'without_he': sid + '-rna'} for sid in
        ('P2_ST_rep1', 'P2_ST_rep2', 'P2_ST_rep3', 'P6_vis_rep1')}}
    real = {'applications': {sid: {mode: {'prediction': sid + '-' + mode + '-prediction'}
        for mode in ('with_he', 'without_he')} for sid in prepared['sections']}}
    return validation, real, prepared, reference


def test_delivery_replays_every_real_section_arm_and_both_reference_modes():
    validation, real, prepared, reference = replay_fixture()
    cases = release.delivery_cases(validation, real, prepared, reference)
    assert len(cases) == 12 and len({name for name, _ in cases}) == 12
    selected = dict(cases)
    for family in ('empirical_nb', 'empirical_resample'):
        assert selected[family]['observation_manifest'] == family + '-supplied'
        assert selected[family + '-inferred']['observation_manifest'] == family + '-inferred'
    for sid, section in prepared['sections'].items():
        for mode in ('with_he', 'without_he'):
            row = selected['real-' + sid + '-' + mode]
            assert row['observation_manifest'] == section[mode]
            assert row['prediction'] == real['applications'][sid][mode]['prediction']


@pytest.mark.parametrize('missing', ['section', 'arm'])
def test_delivery_replay_inventory_cannot_omit_p2_or_rna_arm(missing):
    validation, real, prepared, reference = replay_fixture()
    if missing == 'section':
        del real['applications']['P2_ST_rep2']
    else:
        del real['applications']['P6_vis_rep1']['without_he']
    with pytest.raises(ValueError, match='inventory differs|missing an image arm'):
        release.delivery_cases(validation, real, prepared, reference)


@pytest.mark.parametrize('defect', ['none', 'outside_stage', 'changed_bytes'])
def test_prepared_release_views_are_bound_to_sealed_real_input_stage(tmp_path, monkeypatch, defect):
    stage = tmp_path / 'stages/real-inputs'
    section = {}
    files = {}
    for key in ('dense_observation', 'with_he', 'without_he'):
        path = write_json(stage / 'attempt-000/prepared' / (key + '.json'), {'view': key})
        section[key] = str(path)
        files[str(path.relative_to(stage))] = sha256(path)
    prepared = {'kind': 'prepared_multimodal_real_suite_v2', 'sections': {'P2_ST_rep1': section}}
    receipt = {'result': prepared, 'files': files}
    monkeypatch.setattr(release, 'sealed_stage_receipt', lambda *args: receipt)
    if defect == 'outside_stage':
        section['with_he'] = str(write_json(tmp_path / 'external.json', {'view': 'with_he'}))
    elif defect == 'changed_bytes':
        write_json(section['without_he'], {'view': 'changed'})
    if defect == 'none':
        assert release.sealed_prepared_suite(tmp_path, []) == prepared
    else:
        with pytest.raises(ValueError, match='outside its sealed stage'):
            release.sealed_prepared_suite(tmp_path, [])


@pytest.fixture
def final_evidence_fixture(tmp_path, monkeypatch):
    from bioalgo import copykat_release, copykat_release_semantics
    suite = write_json(tmp_path / 'suite.json', {'fixture': 'frozen real patients'})
    folder = tmp_path / 'campaign'
    config = {'development_panel': 'dev.json', 'regression_panels': ['regression.json'], 'real_suite': 'suite.json'}
    seal = write_json(folder / 'campaign-seal.json', {'configuration': config, 'files': {str(suite): sha256(suite)}})
    prepared = {'kind': 'prepared_multimodal_real_suite_v2', 'sections': {'P2': {}, 'P6': {}}}
    stages = {
        'round-001-development': {'rows': [{'world': 'dev'}, {'world': 'regression'}], 'seeds': [1, 2]},
        'round-001-qualification': {'rows': [{'world': 'fresh'}], 'seeds': [3]},
        'round-001-qualification-panel': {'cases': [{'id': 'fresh'}], 'seeds': [3]},
        'round-001-reference-free': {'phase': 'development'},
        'round-001-qualification-reference-free': {'phase': 'qualification'},
        'round-001-real': {'saved_real': True},
    }
    calls = {'stages': [], 'references': [], 'assessors': [], 'real': [], 'scope': []}
    def saved(folder, name, events):
        calls['stages'].append(name)
        return {'result': deepcopy(stages[name])}
    monkeypatch.setattr(release, 'verify_events', lambda _: ['verified-event-fixture'])
    monkeypatch.setattr(release, 'sealed_stage_receipt', saved)
    monkeypatch.setattr(release, 'sealed_prepared_suite', lambda *args: deepcopy(prepared))
    def scope(*args):
        calls['scope'].append(args)
        return {'qualification_attempts': 1}
    monkeypatch.setattr(release, 'verify_panel_scope', scope)
    monkeypatch.setattr(release, 'checked_panel', lambda path: {'cases': [{'id': Path(path).stem}]})
    monkeypatch.setattr(copykat_release, 'recompute_panel', lambda batch, *args, **kwargs: batch['rows'])
    monkeypatch.setattr(copykat_release_semantics, 'verify_correctness_evidence', lambda *args, **kwargs: {'status': 'verified'})
    def real(root, suite_path, prepared_value, saved_value, candidate, output, **kwargs):
        calls['real'].append((suite_path, prepared_value, saved_value, candidate, kwargs))
        return {'status': 'completed', 'patients': {'P2': {}, 'P6': {}}}
    monkeypatch.setattr(release, 'recompute_multimodal_real', real)
    def reference(root, panel, saved_value, output, **kwargs):
        calls['references'].append({'ids': [case['id'] for case in panel['cases']], 'phase': saved_value['phase']})
        return {'phase': saved_value['phase'], 'verified': not saved_value.get('reject')}
    monkeypatch.setattr(release, 'recompute_reference_free', reference)
    def assessor(name):
        def assess(rows, real_value, *, seeds, semantics_passed):
            calls['assessors'].append((name, seeds, real_value['reference_capability']['phase'], semantics_passed))
            assert set(real_value['patients']) == {'P2', 'P6'}
            return {'qualified': semantics_passed and real_value['reference_capability']['verified']}
        return assess
    monkeypatch.setattr(release, 'assess_multimodal_development', assessor('development'))
    monkeypatch.setattr(release, 'assess_multimodal_campaign', assessor('qualification'))
    return folder, seal, stages, calls


@pytest.mark.parametrize('rejected_phase', [None, 'development', 'qualification'])
def test_final_verifier_recomputes_both_reference_scopes_and_keeps_separate_gates(tmp_path, final_evidence_fixture, rejected_phase):
    folder, _, stages, calls = final_evidence_fixture
    if rejected_phase:
        key = 'round-001-' + ('reference-free' if rejected_phase == 'development' else 'qualification-reference-free')
        stages[key]['reject'] = True
    result = release.verify_multimodal_final_evidence(tmp_path, folder, 'round-001', {'code_sha256': 'a' * 64},
        tmp_path / 'audit', image='fixture-image', limits={'cpu_limit': 1}, timeout=10)
    assert result['status'] == ('verified' if rejected_phase is None else 'rejected')
    assert calls['references'] == [{'ids': ['dev', 'regression'], 'phase': 'development'},
                                   {'ids': ['fresh'], 'phase': 'qualification'}]
    assert calls['assessors'] == [('development', [1, 2], 'development', True),
                                  ('qualification', [3], 'qualification', True)]
    assert len(calls['real']) == len(calls['scope']) == 1
    assert result['recomputed_worlds'] == 3
    if rejected_phase:
        assert not result['gates'][rejected_phase]['qualified']


def test_final_verifier_rejects_real_suite_changed_from_launch_seal(tmp_path, final_evidence_fixture):
    folder, _, _, calls = final_evidence_fixture
    write_json(tmp_path / 'suite.json', {'fixture': 'substituted real patients'})
    with pytest.raises(ValueError, match='Real suite differs from launch seal'):
        release.verify_multimodal_final_evidence(tmp_path, folder, 'round-001', {'code_sha256': 'a' * 64},
            tmp_path / 'audit', image='fixture-image', limits={}, timeout=10)
    assert not calls['real'] and not calls['references']


@pytest.mark.parametrize('defect',[None,'omitted_delivery_evidence','changed_score','incomplete'])
def test_standalone_delivery_audit_requires_sealed_supplemental_recomputation(tmp_path,monkeypatch,defect):
    from bioalgo import copykat_campaign
    folder=tmp_path/'campaign'
    source=tmp_path/'original.py'; source.write_text('# Exact synthetic fixture\n')
    delivered=folder/'delivery/candidate.py'; delivered.parent.mkdir(parents=True)
    delivered.write_bytes(source.read_bytes())
    candidate={'id':'round-001','code_artifact':str(delivered),'code_sha256':sha256(delivered)}
    document={'candidate':candidate,'generated_artifact':str(source)}
    path=write_json(delivered.parent/'release.json',document)
    summary={'status':'completed','candidate_sha256':candidate['code_sha256'],'regions':[{'PCC':-.25}]}
    verified={'status':'verified','summary':deepcopy(summary)}
    qualification={} if defect=='omitted_delivery_evidence' else {'supplemental_recomputed_evidence':deepcopy(verified)}
    write_json(delivered.parent/'qualification.json',qualification)
    config={'supplemental_real':{'protocol':'additional.json'},'candidate_image':'fixture','candidate_timeout_seconds':600}
    monkeypatch.setattr(release,'verify_multimodal_final_evidence',lambda *a,**k:{'status':'verified'})
    monkeypatch.setattr(release,'verify_events',lambda *a:[])
    monkeypatch.setattr(release,'sealed_stage_receipt',lambda folder,name,events:{'result':verified if name.endswith('supplemental-final-evidence') else {}})
    monkeypatch.setattr(release,'sealed_prepared_suite',lambda *a:{})
    monkeypatch.setattr(release,'delivery_cases',lambda *a:[])
    calls=[]
    def recompute(root,campaign_folder,tag,original,output):
        calls.append(original)
        result=deepcopy(verified)
        if defect=='changed_score': result['summary']['regions'][0]['PCC']=.9
        if defect=='incomplete': result['status']='partial'
        return result
    monkeypatch.setattr(copykat_campaign,'verify_supplemental_campaign_evidence',recompute)
    if defect is not None:
        with pytest.raises(ValueError,match='supplemental evidence'):
            release.verify_multimodal_delivery(tmp_path,folder,document,config,path,tmp_path/'audit')
    else:
        result=release.verify_multimodal_delivery(tmp_path,folder,document,config,path,tmp_path/'audit')
        assert result['status']=='verified' and result['supplemental_recomputed']==verified
        assert calls==[dict(candidate,code_artifact=str(source))]
    if defect=='omitted_delivery_evidence': assert calls==[]
