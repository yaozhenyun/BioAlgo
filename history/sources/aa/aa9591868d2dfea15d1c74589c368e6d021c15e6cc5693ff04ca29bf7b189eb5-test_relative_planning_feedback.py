"""Actual v62 evaluator outputs exercise the relative-policy planning handoff."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import runpy

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.copykat_cohort import RELATIVE_COPYKAT, assess_cohort_development, cohort_policy
from bioalgo.copykat_multimodal import real_feedback_view
from bioalgo.engineering_limits import scope

RELEASE = Path(__file__).resolve().parents[1]
GUIDE = runpy.run_path(str(RELEASE / 'studio/planning_guidance.py'))
SOURCES = json.loads((RELEASE/'evidence/relative-feedback-source.json').read_text())
HEAD = 'f5e129c3be3c383868b7c8173765fb0d284170c268e33c3a4d07c815d7b6e708'

def bound(name):
    ref = SOURCES[name]
    data = Path(ref['path']).read_bytes()
    assert hashlib.sha256(data).hexdigest() == ref['sha256']
    return json.loads(data)

@pytest.fixture(scope='module')
def measured():
    panel = bound('development')['result']
    real = bound('primary')['result']
    reference = bound('withheld')['result']
    correctness = bound('semantics')['result']
    assert correctness['status'] == 'passed' and correctness['candidate_sha256'] == HEAD
    real['reference_capability'] = reference
    gates = assess_cohort_development(panel['rows'], real, seeds=panel['seeds'],
                                     semantics_passed=True, policy=cohort_policy(RELATIVE_COPYKAT))
    view = real_feedback_view(real)
    identity = {'source':'controller','candidate_id':'round-001','code_sha256':HEAD,'parent_id':None}
    feedback = {'measurement_identity':identity,'gates':gates,'real_public_selection':view}
    record = {'id':'round-001','parent_id':None,'code':{'sha256':HEAD},'correctness':'passed',
              'summary':{'real':view,'gate_checks':gates['checks'],'per_seed':gates['per_seed']}}
    archive = {row['id']:row for row in campaign.archive_context([record],record['id'])}
    return archive, feedback, record

def test_actual_relative_primary_policy_shows_copykat_margins_and_reference_diagnostics(measured):
    archive, feedback, _ = measured
    brief = GUIDE['development_brief'](archive,{},feedback)
    assert brief['code_sha256'] == HEAD and brief['real_data_acceptance'] == RELATIVE_COPYKAT
    metrics = brief['equal_patient_metrics']
    for metric, passed in [('PCC',True),('Macro_AUC',False)]:
        actual = metrics[metric]
        expected = bound('primary_readback')['means'][metric]
        assert actual['observed'] == pytest.approx(expected['with_he'])
        assert actual['CopyKAT'] == pytest.approx(expected['copykat'])
        assert actual['minimum_delta'] == pytest.approx(.10*abs(actual['CopyKAT']))
        assert actual['margin'] == pytest.approx(actual['observed']-actual['CopyKAT']-actual['minimum_delta'])
        assert actual['passed'] is passed and actual['current_minus_paired_parent'] is None
        assert 'floor' not in actual
    diagnostic = GUIDE['measured_development_diagnostics'](archive,{},feedback)
    assert diagnostic['reference_free']['cases'] == 60
    assert diagnostic['reference_free']['negative_controls_by_scenario']['transcriptional']['failed'] == 3

@pytest.mark.parametrize('mutation', ['foreign_candidate','policy_drift','copykat_patient','gain_receipt','gain_bit'])
def test_relative_guidance_rejects_unbound_or_inconsistent_evidence(measured,mutation):
    original_archive, original, _ = measured
    archive, feedback = deepcopy(original_archive), deepcopy(original)
    if mutation == 'foreign_candidate':
        feedback['measurement_identity']['code_sha256'] = 'foreign'
    elif mutation == 'policy_drift':
        feedback['gates']['policy']['real_copykat_relative_gain'] = .15
    elif mutation == 'copykat_patient':
        feedback['real_public_selection']['patients']['P5']['CopyKAT']['PCC'] += .01
    elif mutation == 'gain_receipt':
        for row in feedback['gates']['real_copykat_comparisons'].values():
            row['minimum_delta'] = 0.
    else:
        for name in ('PCC','Macro_AUC'):
            key='real_equal_patient_'+name+'_relative_gain'
            feedback['gates']['checks'][key] = not feedback['gates']['checks'][key]
    assert GUIDE['development_brief'](archive,{},feedback) is None

def test_actual_supplemental_relative_requires_its_own_equal_patient_baseline():
    scored = bound('supplemental_seed')['result']
    observed = GUIDE['_supplemental_margins'](scored)
    assert set(observed) == {'PCC','Macro_AUC'}
    assert not any(row['passed'] for row in observed.values())
    for metric,row in observed.items():
        assert row['minimum_delta']==pytest.approx(.10*abs(row['CopyKAT']))
        assert row['paired_delta']==pytest.approx(scored['real_copykat_comparisons'][metric]['delta'])
    defective = deepcopy(scored)
    defective['patient_metrics'][1]['patient_id'] = defective['patient_metrics'][0]['patient_id']
    assert GUIDE['_supplemental_margins'](defective) == {}

def test_manager_receives_relative_and_cross_stage_feedback(measured):
    archive, feedback, record = measured
    diagnostics = GUIDE['measured_development_diagnostics'](archive,{},feedback)
    wire = json.dumps(diagnostics,separators=(',',':'),allow_nan=False)
    engineering = {'mode':'unrestricted','context_target_characters':120000,
                   'context_hard_characters':None,'planning_pacing':True,'efficient_rounds':True,
                   'model_budget_multiplier':4}
    with scope(engineering), GUIDE['install'](campaign):
        campaign.archive_context([record],record['id'])
        prompt = campaign.manager_request_prompt(record['id'],{},feedback)
    assert prompt.count(wire)==1
    assert '"real_data_acceptance":"copykat-relative-10-v1"' in prompt
    assert '"observed_minus_floor"' not in prompt

def test_reference_replay_context_is_aggregate_and_only_exact_development_cases():
    audit = bound('reference_replay')
    assert audit['candidate_sha256']==HEAD
    assert audit['rejection_counts']=={'low_group':42}
    cases=audit['outcomes']
    assert len(cases)==42 and all(row['low_group']==0 and row['archive_bytes_equal'] for row in cases)
    assert min(row['high_group'] for row in cases)==354
    assert max(row['high_group'] for row in cases)==400
    text=GUIDE['V62_REFERENCE_SCREEN_BRIEF']
    assert GUIDE['RUNTIME_FEASIBILITY_BRIEF'].count(text)==1
    assert GUIDE['RUNTIME_FEASIBILITY_BRIEF'].endswith(GUIDE['NUMPY_COMPATIBILITY_BRIEF'])
    assert HEAD not in text and all(row['id'] not in text for row in cases)


@pytest.fixture(scope='module')
def archived_membership_feedback():
    roster = json.loads((RELEASE/'evidence/membership-feedback-sources.json').read_text())
    def verified(name):
        binding = roster[name]
        raw = Path(binding['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == binding['sha256']
        return json.loads(raw)
    record = verified('archive')
    comparison = verified('comparison')
    feedback = verified('feedback')
    expected = verified('readback')['archived_membership_breakdown']
    archive = {row['id']:row for row in campaign.archive_context([record], 'round-001')}
    return archive, comparison, feedback, record, expected


def test_bound_wgd_membership_diagnostics_reach_manager_prompt(archived_membership_feedback):
    archive, comparison, feedback, record, expected = archived_membership_feedback
    diagnostics = GUIDE['measured_development_diagnostics'](archive,comparison,feedback)
    assert diagnostics['wgd']['membership_failures_by_reference'] == expected
    engineering = {'mode':'unrestricted','context_target_characters':120000,
                   'context_hard_characters':None,'planning_pacing':True,'efficient_rounds':True,
                   'model_budget_multiplier':4}
    with scope(engineering), GUIDE['install'](campaign):
        campaign.archive_context([record], record['id'])
        contract = campaign.campaign_candidate_contract(feedback['gates']['policy'], 600)
        prompt = campaign.manager_request_prompt(record['id'],comparison,feedback,contract=contract)
    assert 'zero-positive-depth observations' in contract
    key = '"membership_failures_by_reference":'
    assert prompt.count(key) == 1


@pytest.mark.parametrize('missing', ['overlap_counts','iou_matrix','truth_clones'])
def test_incomplete_membership_diagnostic_preserves_existing_feedback(archived_membership_feedback,missing):
    archive, comparison, original, _, _ = archived_membership_feedback
    expected = GUIDE['measured_development_diagnostics'](archive,comparison,original)
    expected['wgd'].pop('membership_failures_by_reference')
    feedback = deepcopy(original)
    case = next(row for row in feedback['stepwise_diagnostics']['cases'] if row['domain']=='wgd')
    case['clone_partition'].pop(missing)
    assert GUIDE['measured_development_diagnostics'](archive,comparison,feedback) == expected


@pytest.fixture(scope='module')
def diagnostic_collection_sources():
    roster = json.loads((RELEASE/'evidence/diagnostic-collection-sources.json').read_text())

    def verified(name):
        binding = roster[name]
        data = Path(binding['path']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == binding['sha256']
        return json.loads(data)

    case_receipt = verified('parent_supplied')
    feedback = verified('denovo_feedback')
    assert len(case_receipt['result']['rows']) == 60
    return case_receipt['result']['rows'], feedback


def test_campaign_scope_collects_all_valid_records_and_restores_on_exit(monkeypatch,diagnostic_collection_sources):
    from bioalgo import campaign_evidence

    cases, feedback = diagnostic_collection_sources
    default = {'mode':'unrestricted','context_target_characters':120000,
               'context_hard_characters':None}

    def fixture(root,config,run_id):
        expected = 32 if config.get('engineering_limits') else 16
        assert campaign_evidence._MAX_DIAGNOSTICS == expected
        for case in cases:
            parsed = campaign_evidence.mechanism_diagnostics(case['application'])
            assert len(parsed['stages']) == min(20, expected)
            assert parsed['rejected_records'] == max(20-expected,0)
        if run_id == 'exception':
            raise RuntimeError('fixture failure')
        return expected

    monkeypatch.setattr(campaign,'run_campaign',fixture)
    with GUIDE['install'](campaign):
        assert campaign.run_campaign(RELEASE,{},'restricted') == 16
        assert campaign.run_campaign(RELEASE,{'engineering_limits':default},'unrestricted') == 32
        with pytest.raises(RuntimeError,match='fixture failure'):
            campaign.run_campaign(RELEASE,{'engineering_limits':default},'exception')
        assert campaign_evidence._MAX_DIAGNOSTICS == 16
    assert campaign.run_campaign is fixture


def test_verified_supplemental_execution_and_acceptance_are_separate(diagnostic_collection_sources):
    _, feedback = diagnostic_collection_sources
    default = {'mode':'unrestricted','context_target_characters':120000,
               'context_hard_characters':None}
    original = campaign.decision_summary
    previous = original(feedback)
    with scope(default), GUIDE['install'](campaign):
        delivered = json.loads(campaign.decision_summary(feedback))
    assert delivered.pop('supplemental_execution_complete') is True
    assert delivered.pop('supplemental_acceptance_passed') is False
    assert delivered == json.loads(previous)
    with GUIDE['install'](campaign):
        assert campaign.decision_summary(feedback) == previous
    altered = deepcopy(feedback)
    altered['supplemental_real_development']['regions'].pop()
    with scope(default), GUIDE['install'](campaign):
        assert campaign.decision_summary(altered) == original(altered)

 
def test_he_graph_guidance_reaches_only_default_candidate_contract():
    references = json.loads((RELEASE/'evidence/he-graph-sources.json').read_text())
    proof = {}
    for name in ('graph_replay', 'official_ablation'):
        item = references[name]
        data = Path(item['path']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == item['sha256']
        proof[name] = json.loads(data)
    graph = proof['graph_replay']['summary']
    ablation = proof['official_ablation']['summary']
    assert graph['eligible_edges'] == 43 and graph['edge_rows_above_degree_cap'] == 1
    assert graph['sections_bit_equal_cna'] == ablation['sections_with_identical_relative_cna'] == 10
    assert ablation['sections_with_valid_patches'] == 10
    assert ablation['changed_graph_rows'] == ablation['changed_output_rows'] == 0
    default = {'mode':'unrestricted','context_target_characters':120000,
               'context_hard_characters':None}
    policy = cohort_policy(RELATIVE_COPYKAT)
    with GUIDE['install'](campaign):
        assert GUIDE['HE_GRAPH_DEPENDENCY_GUIDANCE'] not in campaign.campaign_candidate_contract(policy,600)
        with scope(default):
            actual = campaign.campaign_candidate_contract(policy,600)
        assert actual.count(GUIDE['HE_GRAPH_DEPENDENCY_GUIDANCE']) == 1
        for evidence in ('43 eligible edges', 'ResNet', 'image-conditioned update weights',
                         'RNA-only and shuffled-image controls', 'changed CNA rows'):
            assert evidence in actual
