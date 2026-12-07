from copy import deepcopy
import json
from pathlib import Path

import pytest

from bioalgo.copykat_campaign import campaign_candidate_contract, supplemental_candidate_contract
from bioalgo.copykat_cohort import (
    PATIENTS, POLICY, RELATIVE_COPYKAT, VERSION, _copykat_comparison,
    assess_cohort_campaign, assess_cohort_development, cohort_policy, cohort_policy_from_config,
    supplemental_relative_acceptance, supplemental_relative_check_names,
)
from bioalgo.round_retention import _policy_template
from bioalgo.supplemental_copykat import (
    PATIENTS as SUPPLEMENTAL_PATIENTS, POLICY as SUPPLEMENTAL_POLICY,
    assess_supplemental_copykat,
)

HISTORICAL = Path('/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261124T164302Z-80d9e380-parent')


def read(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize(('candidate', 'baseline', 'passed'), [
    (0.44, 0.40, True), (0.4399, 0.40, False),
    (-0.45, -0.50, True), (-0.46, -0.50, False),
    (-0.54, -0.50, False), (0.0, 0.0, False),
    (1e-14, 0.0, True), (0.0, None, False),
    (None, 0.10, False), (1.0, 0.95, False),
])
def test_relative_gain_handles_signed_and_missing_baselines(candidate, baseline, passed):
    assert _copykat_comparison(candidate, baseline)['passed'] is passed


@pytest.fixture
def bundled_evidence():
    old = read(HISTORICAL/'round-003-feedback.json')
    development = read(HISTORICAL/'stages/round-003-development/complete.json')['result']
    real = read(HISTORICAL/'stages/round-003-real/complete.json')['result']
    reference = read(HISTORICAL/'stages/round-003-reference-free/complete.json')['result']
    return old, development, {**real, 'reference_capability': reference}


def test_legacy_assessor_and_simulated_policy_are_reproduced(bundled_evidence):
    old, development, real = bundled_evidence
    old_primary = {k: v for k, v in old['gates']['checks'].items()
        if not k.startswith(('wgd_', 'supplemental_copykat_'))}
    assert old['gates']['policy'] == POLICY
    data = (development['rows'], real)
    options = {'seeds': development['seeds'], 'semantics_passed': True}
    legacy = assess_cohort_development(*data, **options)
    new = assess_cohort_development(*data, **options, policy=cohort_policy(RELATIVE_COPYKAT))
    assert legacy['checks'] == old_primary
    def inherited_checks(gate):
        return {k: v for k, v in gate['checks'].items()
            if k.startswith('real_reference_free_') or (not k.startswith('real_') and k != 'all_development_seeds')}
    assert inherited_checks(legacy) == inherited_checks(new)
    for seed in legacy['per_seed']:
        assert inherited_checks(legacy['per_seed'][seed]) == inherited_checks(new['per_seed'][seed])
    assert _policy_template(new['policy']) is not None
    assert new['real_copykat_comparisons']['PCC']['passed']
    assert not new['real_copykat_comparisons']['Macro_AUC']['passed']


def test_primary_real_has_relative_gain_and_retains_integrity(bundled_evidence):
    _, development, real = bundled_evidence
    data = deepcopy(real)
    for patient in PATIENTS:
        for arm in ('with_he', 'without_he'):
            scores = data['paired_scores'][arm]['patients'][patient]
            for method, pcc, auc in (('candidate', 0.11, 0.55), ('CopyKAT', 0.10, 0.50)):
                scores[method].update(PCC=pcc, Macro_AUC=auc, Gain_AUC=auc, Loss_AUC=auc)
            if arm == 'with_he':
                data['patients'][patient].update(candidate=scores['candidate'], CopyKAT=scores['CopyKAT'])
            data['image_ablation']['patients'][patient][arm] = scores['candidate']
    policy = cohort_policy(RELATIVE_COPYKAT)
    options = {'seeds': development['seeds'], 'semantics_passed': True, 'policy': policy}
    result = assess_cohort_campaign(development['rows'], data, **options)
    assert result['checks']['real_equal_patient_PCC_relative_gain']
    assert result['checks']['real_equal_patient_Macro_AUC_relative_gain']
    assert not result['prior_real_performance_checks']['real_equal_patient_PCC_floor']
    assert not result['prior_real_performance_checks']['real_he_measured_gain']
    assert not any(key.endswith(('_floor', '_noninferior')) for key in result['checks'])
    assert result['checks']['real_he_complete_pairs']
    assert all(result['checks']['real_' + patient + '_ablation_score_identity'] for patient in PATIENTS)
    data['paired_scores']['with_he']['patients']['P2']['domain_coverage'] = 0.99
    result = assess_cohort_campaign(development['rows'], data, **options)
    assert not result['checks']['real_P2_with_he_coverage']


def test_supplemental_uses_equal_patients_and_preserves_integrity():
    rows = [{
        'dataset_id': region, 'patient_id': SUPPLEMENTAL_PATIENTS[region],
        'status': 'completed', 'fixed_domain_verified': True, 'full_coverage': 1.0, 'domain_coverage': 1.0,
        'candidate': {'PCC': 0.22, 'Macro_AUC': 0.55, 'Gain_AUC': 0.55, 'Loss_AUC': 0.55},
        'CopyKAT': {'PCC': 0.20, 'Macro_AUC': 0.50, 'Gain_AUC': 0.50, 'Loss_AUC': 0.50},
    } for region in SUPPLEMENTAL_POLICY['population']]
    scored = assess_supplemental_copykat(rows)
    result = supplemental_relative_acceptance(scored)
    assert result['passed'] and result['independent_patient_count'] == 5
    assert set(result['checks']) == supplemental_relative_check_names()
    assert scored['policy'] == SUPPLEMENTAL_POLICY and 'mean_PCC_noninferiority' in scored['checks']
    rows[-1]['candidate']['PCC'] = 0.2199
    result = supplemental_relative_acceptance(assess_supplemental_copykat(rows))
    assert not result['checks']['mean_PCC_relative_gain']
    rows[-1]['domain_coverage'] = 0.9
    result = supplemental_relative_acceptance(assess_supplemental_copykat(rows))
    assert not result['checks']['fixed_domain'] and not result['passed']


def test_contract_explains_effective_he_and_scoped_new_rules():
    config = {'campaign_version': VERSION, 'real_data_acceptance': RELATIVE_COPYKAT}
    policy = cohort_policy_from_config(config)
    contract = campaign_candidate_contract(policy, 600)
    for phrase in ('ResNet-18/50', 'image_coordinates', 'optical-density', 'spatially shuffled-image',
                   '10% above', 'strictly positive gain', 'NumPy, SciPy and scikit-learn'):
        assert phrase in contract
    assert 'ResNet-18/50' not in campaign_candidate_contract(cohort_policy(), 600)
    extra = supplemental_candidate_contract({'copykat_baseline': 'fixture', 'candidate_execution_limits': {},
        'candidate_timeout_seconds': 1800, 'maximum_dense_entries': 80_000_000},
        real_data_acceptance=RELATIVE_COPYKAT)
    assert 'at least 10%' in extra and 'drop <=0.02' not in extra
    with pytest.raises(ValueError, match='Unknown real data acceptance policy'):
        cohort_policy_from_config({**config, 'real_data_acceptance': 'unknown'})
