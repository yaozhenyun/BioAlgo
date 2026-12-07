from copy import deepcopy
import json
import math

import pytest

from bioalgo.copykat_cohort import (PATIENTS, VERSION, cohort_policy, assess_cohort_campaign,
                                    assess_cohort_development)
from test_copykat_protocol import passing_evidence


def cohort_evidence():
    rows, patient = passing_evidence()
    real = {'status': 'completed', 'patients': {},
        'paired_scores': {mode: {'status': 'completed', 'patients': {}} for mode in ('with_he', 'without_he')},
        'image_ablation': {'status': 'completed', 'patients': {}},
        'reference_capability': {'checks': dict.fromkeys(
            ('complete_cases', 'execution', 'coverage', 'positive_accuracy', 'negative_controls'), True)}}
    for pid, count in cohort_policy()['real_section_counts'].items():
        real['patients'][pid] = {**deepcopy(patient), 'sections': [f'{pid}-{i}' for i in range(count)]}
    synchronize_arms(real)
    return rows, real


def synchronize_arms(real, delta=.02):
    for pid, patient in real['patients'].items():
        with_he = deepcopy(patient)
        without_he = deepcopy(patient)
        without_he['candidate'] = {key: value - delta for key, value in patient['candidate'].items()}
        real['paired_scores']['with_he']['patients'][pid] = with_he
        real['paired_scores']['without_he']['patients'][pid] = without_he
        real['image_ablation']['patients'][pid] = dict(status='completed', paired_inputs_verified=True,
            morphology_kind='actual_he', with_he=with_he['candidate'], without_he=without_he['candidate'])


def gate(rows, real):
    return assess_cohort_campaign(rows, real, seeds=[123], semantics_passed=True)


@pytest.mark.parametrize('defect', ['none', 'missing_patient', 'missing_rna_arm', 'missing_section',
    'patient_regression', 'undefined', 'bool_metric', 'low_coverage', 'reference_abstention',
    'fake_image', 'no_he_gain', 'mismatched_ablation', 'mismatched_primary', 'inconsistent_auc'])
def test_four_patient_evidence_fails_closed(defect):
    rows, real = cohort_evidence()
    if defect == 'missing_patient': del real['patients']['P9']
    elif defect == 'missing_rna_arm': del real['paired_scores']['without_he']['patients']['P5']
    elif defect == 'missing_section': real['paired_scores']['without_he']['patients']['P5']['sections'].pop()
    elif defect == 'patient_regression':
        real['patients']['P9']['candidate']['PCC'] = .48
        synchronize_arms(real)
    elif defect == 'undefined': real['patients']['P5']['candidate']['PCC'] = float('nan')
    elif defect == 'bool_metric': real['patients']['P5']['candidate']['PCC'] = True
    elif defect == 'low_coverage': real['paired_scores']['without_he']['patients']['P5']['full_coverage'] = .949
    elif defect == 'reference_abstention': real['reference_capability']['checks']['coverage'] = False
    elif defect == 'fake_image': real['image_ablation']['patients']['P9']['morphology_kind'] = 'synthetic_features'
    elif defect == 'no_he_gain': synchronize_arms(real, delta=0.)
    elif defect == 'mismatched_ablation': real['image_ablation']['patients']['P5']['with_he'] = {'PCC': 1., 'Macro_AUC': 1.}
    elif defect == 'mismatched_primary': real['patients']['P5']['candidate']['PCC'] = .9
    elif defect == 'inconsistent_auc': real['patients']['P5']['candidate']['Macro_AUC'] = .95
    assert gate(rows, real)['qualified'] is (defect == 'none')


def test_equal_patient_means_do_not_weight_by_section_count():
    rows, real = cohort_evidence()
    for pid, pcc in zip(PATIENTS, (.6, .7, .8, .9)):
        real['patients'][pid]['candidate']['PCC'] = pcc
    synchronize_arms(real)
    result = gate(rows, real)
    assert result['qualified']
    assert result['real_equal_patient_metrics']['PCC'] == pytest.approx(.75)
    assert result['real_equal_patient_improvements']['PCC'] == pytest.approx(.25)


@pytest.mark.parametrize('improved,expected', [(2, False), (3, True)])
def test_one_or_two_patients_cannot_carry_all_the_gain(improved, expected):
    rows, real = cohort_evidence()
    for pid in PATIENTS[improved:]:
        real['patients'][pid]['candidate'] = deepcopy(real['patients'][pid]['CopyKAT'])
    synchronize_arms(real)
    result = gate(rows, real)
    assert result['checks']['real_equal_patient_PCC_gain']
    assert result['checks']['real_equal_patient_Macro_AUC_gain']
    assert result['real_joint_improved_patient_count'] == improved
    assert result['qualified'] is expected


def test_large_relative_gain_over_a_poor_baseline_is_not_absolute_usability():
    rows, real = cohort_evidence()
    for item in real['patients'].values():
        item['CopyKAT'].update(PCC=-.4, Gain_AUC=.2, Loss_AUC=.2, Macro_AUC=.2)
        item['candidate'].update(PCC=-.1, Gain_AUC=.4, Loss_AUC=.4, Macro_AUC=.4)
    synchronize_arms(real)
    result = gate(rows, real)
    assert result['checks']['real_equal_patient_PCC_gain']
    assert result['checks']['real_equal_patient_Macro_AUC_gain']
    assert not result['qualified']
    assert not result['checks']['real_equal_patient_PCC_floor']
    assert not result['checks']['real_P2_PCC_floor']


def test_he_gain_must_recur_in_two_patients_and_not_hide_harm():
    rows, real = cohort_evidence()
    synchronize_arms(real, delta=0.)
    real['paired_scores']['without_he']['patients']['P2']['candidate']['PCC'] -= .1
    result = gate(rows, real)
    assert result['checks']['real_he_measured_gain']
    assert not result['checks']['real_he_repeated_patient_gain']
    assert not result['qualified']
    real['paired_scores']['without_he']['patients']['P9']['candidate']['PCC'] -= .01
    assert gate(rows, real)['qualified']
    real['paired_scores']['without_he']['patients']['P5']['candidate']['PCC'] += .02
    result = gate(rows, real)
    assert not result['checks']['real_he_P5_PCC_noninferior']
    assert not result['qualified']


def test_policy_cannot_be_weakened_and_longer_runtime_stays_bounded():
    from bioalgo.campaign_limits import campaign_limits
    rows, real = cohort_evidence()
    policy = cohort_policy()
    policy['real_joint_improved_patients_min'] = 1
    with pytest.raises(ValueError, match='policy changed'):
        assess_cohort_campaign(rows, real, seeds=[123], semantics_passed=True, policy=policy)
    limits = campaign_limits(dict(campaign_version=VERSION, round_timeout_seconds=21600,
                                  seed_timeout_seconds=21600, qualification_timeout_seconds=43200))
    assert limits['round_timeout_seconds'] == 21600
    for config in (dict(round_timeout_seconds=21600),
                   dict(campaign_version=VERSION, round_timeout_seconds=21601)):
        with pytest.raises(ValueError, match='campaign limit'):
            campaign_limits(config)


def test_three_seed_full_cohort_previews_preserve_checks_and_full_evidence():
    from bioalgo.campaign_feedback import decision_summary, parent_decision_summary
    from bioalgo.copykat_capabilities import summarize_reference_rows
    from bioalgo.copykat_multimodal import real_feedback_view
    from bioalgo.copykat_campaign_runtime import aggregate_feedback, search_merit
    base, real = cohort_evidence()
    seeds = [206003, 306007, 306108]
    rows = [dict(deepcopy(row), seed=seed, id=f'{seed}-{row["family"]}-{row["scenario"]}', application={'status': 'completed'})
            for seed in seeds for row in base]
    real['reference_capability'] = summarize_reference_rows(rows, [r['id'] for r in rows])
    result = assess_cohort_development(rows, real, seeds=seeds, semantics_passed=True)
    feedback = dict(gates=result, real_public_selection=real_feedback_view(real), development=aggregate_feedback(rows),
        development_by_seed={str(s): aggregate_feedback([r for r in rows if r['seed'] == s]) for s in seeds})
    original = deepcopy(feedback)
    from test_campaign_feedback import _restore_preview
    preview_text = decision_summary(feedback)
    assert len(preview_text.encode('utf-8')) <= 12000
    preview = _restore_preview(json.loads(preview_text), feedback)
    parent_source = dict(gate_checks=result['checks'], per_seed=result['per_seed'],
                         real=feedback['real_public_selection'])
    parent_text = parent_decision_summary(parent_source)
    assert len(parent_text.encode('utf-8')) <= 12000
    parent = _restore_preview(json.loads(parent_text), parent_source)
    assert feedback == original
    from bioalgo.campaign_decision_facts import decision_facts
    facts = decision_facts(feedback)
    assert set(facts['real']['patients']) == set(PATIENTS)
    assert facts['real']['cohort']['joint_improved_patients'] == 4
    assert preview['gates']['checks'] == result['checks']
    assert parent['gate_checks'] == result['checks']
    for seed in seeds:
        checks = preview['gates']['per_seed'][str(seed)]['checks']
        assert checks == result['per_seed'][str(seed)]['checks']
        assert 'empirical_nb_PCC' in checks
    assert all(math.isfinite(v) for v in search_merit(result))


def test_delivery_requires_twenty_real_replays_plus_four_reference_examples():
    from bioalgo.copykat_multimodal_release import delivery_cases
    validation = {'rows': [dict(family=f, scenario='cna', observation_manifest=f, prediction=f+'-pred')
        for f in ('empirical_nb', 'empirical_resample')]}
    reference = {'rows': [dict(r, reference_free_observation=r['family']+'-inferred') for r in validation['rows']]}
    prepared = {'sections': {f'{p}-{i}': dict(with_he=f'{p}-{i}-he', without_he=f'{p}-{i}-rna')
        for p, n in cohort_policy()['real_section_counts'].items() for i in range(n)}}
    real = {'applications': {sid: {mode: dict(prediction=sid+mode) for mode in ('with_he','without_he')}
                             for sid in prepared['sections']}}
    cases = delivery_cases(validation, real, prepared, reference)
    assert len(cases) == len({name for name, _ in cases}) == 24
    del real['applications']['P9-2']['without_he']
    with pytest.raises(ValueError, match='missing an image arm'):
        delivery_cases(validation, real, prepared, reference)


def test_actual_runtime_assembly_includes_p5_p9_image_pairs(tmp_path, monkeypatch):
    from bioalgo import copykat_multimodal_runtime as runtime
    rows, real = cohort_evidence()
    prepared = {'suite_sha256': 'fixture', 'sections': {
        f'{p}-{i}': dict(patient_id=p, pair={'paired_inputs_verified': True})
        for p, n in cohort_policy()['real_section_counts'].items() for i in range(n)}}
    applications = {sid: {mode: dict(status='completed', prediction=sid+mode)
                         for mode in ('with_he', 'without_he')} for sid in prepared['sections']}
    def score(root, suite_path, predictions, output):
        assert len(predictions) == 10
        return deepcopy(real['paired_scores'][output.name])
    monkeypatch.setattr(runtime, 'score_partial_real_suite', score)
    observed = runtime._score(tmp_path, 'fixture', prepared, applications, tmp_path / 'scores')
    observed['reference_capability'] = real['reference_capability']
    assert set(observed['image_ablation']['patients']) == set(PATIENTS)
    assert len(observed['image_ablation']['patients']['P9']['sections']) == 3
    assert gate(rows, observed)['qualified']
