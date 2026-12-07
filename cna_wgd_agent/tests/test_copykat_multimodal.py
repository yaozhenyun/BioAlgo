from copy import deepcopy
import pytest

from bioalgo.copykat_multimodal import assess_multimodal_campaign, image_gain_checks, multimodal_policy, real_feedback_view
from test_copykat_protocol import passing_evidence


def multimodal_evidence():
    rows, patient = passing_evidence()
    real = {'status': 'completed', 'patients': {p: deepcopy(patient) for p in ('P2', 'P6')},
            'reference_capability': {'checks': {k: True for k in (
                'complete_cases', 'execution', 'coverage', 'positive_accuracy', 'negative_controls')}},
            'image_ablation': {'status': 'completed', 'patients': {p: {
                'status': 'completed', 'paired_inputs_verified': True, 'morphology_kind': 'actual_he',
                'with_he': {'PCC': .61, 'Macro_AUC': .80}, 'without_he': {'PCC': .60, 'Macro_AUC': .80}
            } for p in ('P2', 'P6')}}}
    return rows, real


@pytest.mark.parametrize('defect', ['none', 'missing_p2', 'p2_regression', 'reference_abstain', 'no_image_gain', 'fake_image', 'unpaired'])
def test_new_contract_cannot_pass_by_dropping_a_patient_or_capability(defect):
    rows, real = multimodal_evidence()
    if defect == 'missing_p2': del real['patients']['P2']
    if defect == 'p2_regression': real['patients']['P2']['candidate']['PCC'] = .1
    if defect == 'reference_abstain': real['reference_capability']['checks']['coverage'] = False
    if defect == 'no_image_gain':
        for p in real['image_ablation']['patients'].values(): p['with_he'] = dict(p['without_he'])
    if defect == 'fake_image': real['image_ablation']['patients']['P2']['morphology_kind'] = 'synthetic_features'
    if defect == 'unpaired': real['image_ablation']['patients']['P2']['paired_inputs_verified'] = False
    gate = assess_multimodal_campaign(rows, real, seeds=[123], semantics_passed=True)
    assert gate['qualified'] is (defect == 'none')


def test_new_policy_is_immutable_and_real_paths_stay_out_of_model_feedback():
    rows, real = multimodal_evidence()
    policy = multimodal_policy(); policy['he_mean_improvement_min'] = 0
    with pytest.raises(ValueError, match='policy changed'):
        assess_multimodal_campaign(rows, real, seeds=[123], semantics_passed=True, policy=policy)
    real['patients']['P2']['prediction'] = '/private/dna/path'
    real['reference_capability']['cases'] = [{'truth_manifest': '/private/truth'}]
    assert '/private' not in str(real_feedback_view(real))


def test_large_gain_on_one_patient_cannot_hide_harm_to_other():
    _, real = multimodal_evidence()
    real['image_ablation']['patients']['P2']['with_he']['PCC'] = .9
    real['image_ablation']['patients']['P6']['with_he']['PCC'] = .4
    checks, _ = image_gain_checks(real['image_ablation'])
    assert checks['real_he_measured_gain']
    assert not checks['real_he_P6_PCC_noninferior']


def test_patient_feedback_reaches_planner_with_exact_parent_deltas():
    from bioalgo.campaign_decision_facts import decision_facts
    from bioalgo.campaign_evidence import paired_comparison
    from bioalgo.planning_evidence import acceptance_state, reference_examples
    _, real = multimodal_evidence()
    parent = {'id': 'seed', 'code': {'sha256': 'a' * 64}}
    earlier = {'measurement_identity': {'candidate_id': 'seed', 'parent_id': None, 'code_sha256': 'a' * 64},
               'real_public_selection': real}
    later = deepcopy(earlier)
    later['measurement_identity'] = {'candidate_id': 'round-001', 'parent_id': 'seed', 'code_sha256': 'b' * 64}
    later['real_public_selection']['patients']['P2']['candidate']['PCC'] = .63
    pair = paired_comparison(parent, earlier, 'round-001', later, current_code_sha256='b' * 64)
    facts = decision_facts(later, pair)
    # Real comparisons are paired even if this isolated fixture has no simulated cases.
    assert facts['real']['patients']['P2']['metrics']['PCC']['delta_to_parent'] == pytest.approx(.03)
    assert acceptance_state(facts)['real_patients']['P6']['metrics']['PCC']['candidate'] == .6
    assert reference_examples(facts)['metric']['pointer'].startswith('/real/patients/')
