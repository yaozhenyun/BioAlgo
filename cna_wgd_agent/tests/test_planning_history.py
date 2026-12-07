"""Regression: latest failed branch must not supply the incumbent's apparent scores."""
import copy
import json

from bioalgo.planning_history import planning_history_context


def test_worse_latest_branch_is_routed_separately_without_inlining_its_metrics():
    feedback = {
        'measurement_identity': {'candidate_id': 'round-003', 'parent_id': 'seed', 'code_sha256': 'a' * 64},
        'gates': {'checks': {'empirical_nb_PCC': False}},
        'real_public_selection': {'candidate': {'Macro_AUC': 0.6404295477780609}},
        'model_generation_failure': {'attempted_candidate_id': 'round-004', 'category': 'timeout',
                                     'consecutive_failures': 1, 'measurement_status': 'No new measurements'},
    }
    comparison = {'identity': {'current_id': 'round-003', 'parent_id': 'seed'},
                  'summary': {'regressed': 84}}
    before = copy.deepcopy((feedback, comparison))
    text = planning_history_context('seed', feedback, comparison)
    packet = json.loads(text)
    assert packet['incumbent_id'] == 'seed'
    assert packet['incumbent_is_selected_parent'] is False
    assert packet['latest_is_incumbent'] is False
    assert packet['latest_measurement_files']['identity'] == feedback['measurement_identity']
    assert packet['paired_history']['identity'] == comparison['identity']
    assert packet['latest_unmeasured_attempt']['attempted_candidate_id'] == 'round-004'
    assert packet['candidate_facts']['path_template'] == 'evidence/<candidate_id>.json'
    assert '0.6404295477780609' not in text
    assert 'empirical_nb_PCC' not in text
    assert (feedback, comparison) == before


def test_same_identity_and_unknown_identity_do_not_imply_parent_selection():
    same = json.loads(planning_history_context('seed', {
        'measurement_identity': {'candidate_id': 'seed', 'code_sha256': 'b' * 64, 'parent_id': None}}, {}))
    assert same['latest_is_incumbent'] is True
    assert same['incumbent_is_selected_parent'] is False
    missing = json.loads(planning_history_context('seed', {}, {}))
    assert missing['latest_is_incumbent'] is None
    assert 'latest_unmeasured_attempt' not in missing


def test_campaign_prompt_routes_latest_scores_instead_of_embedding_them_as_parent_context():
    from bioalgo.copykat_campaign import manager_request_prompt
    feedback = {'measurement_identity': {'candidate_id': 'round-003', 'code_sha256': 'c' * 64},
                'real_public_selection': {'candidate': {'Macro_AUC': 0.6404295477780609}}}
    comparison = {'identity': {'current_id': 'round-003', 'parent_id': 'seed'},
                  'summary': {'marker': 'UNSCOPED_NUMERIC_HISTORY'}}
    prompt = manager_request_prompt('seed', comparison, feedback, require_exploration=True)
    assert '0.6404295477780609' not in prompt
    assert 'UNSCOPED_NUMERIC_HISTORY' not in prompt
    assert 'evidence/<candidate_id>.json' in prompt
    assert '"latest_is_incumbent":false' in prompt
    assert 'Your next action must be explore' in prompt
