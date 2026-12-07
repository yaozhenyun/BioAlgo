import hashlib
import json

import pytest

from bioalgo.copykat_campaign import archive_context, round_memory_files
from bioalgo.development_branches import branch_portfolio, compare_profiles, development_profile
from bioalgo.experiment_manager import validate_proposal
from bioalgo.planning_evidence import planning_evidence_files, load_evidence_registry


def measured(name, pcc=0.30, brier=0.38, finite=3, section='a'):
    digest = hashlib.sha256(name.encode()).hexdigest()
    record = {'id': name, 'parent_id': None, 'code': {'sha256': digest}, 'correctness':'passed', 'summary': {}}
    score = {'clones_planned': 4, 'clones_scored': finite, 'clone_coverage': finite/4, 'brier': brier,
             'class_coverage': {'True': .5, 'False': .75}, 'clone_match_precision': .5}
    case = {'id':'world', 'stratum':'distributional', 'status':'evaluated', 'matched_clones':4,
            'wgd_regime':'branch_1', 'reference_mode':'supplied'}
    panel = {'cases':[case], 'frozen_asset':{'key':'development','panel_manifest_sha256':'f'*64}}
    feedback = {'measurement_identity':{'candidate_id':name, 'parent_id':None, 'code_sha256':digest},
                'gates':{'checks':{}, 'real_copykat_comparisons':
                         {'PCC': {'CopyKAT': .4, 'minimum_delta':.04, 'candidate':pcc}}},
                'real_public_selection':{'fixed_domain_verified':True,'sections':{'s1':{'domain_sha256':section*64}}},
                'wgd':{'cases':[case], 'policy':{'brier_max':.25,'class_coverage_min':.75,'clone_coverage_min':.75,
                                                'clone_match_precision_min':.75},
                       'by_reference':{'supplied':score}, 'metrics':score},
                'consumed_validation':{'sentinel':'private-qualification-evidence'}}
    profile = development_profile(feedback, panel)
    record['summary']['development_profile'] = profile
    return record, feedback, panel


def test_gate_margins_domains_and_unknowns():
    record, feedback, panel = measured('r')
    profile = record['summary']['development_profile']
    assert profile['metrics']['main.PCC']['signed_margin'] == pytest.approx(-.14)
    assert profile['metrics']['wgd.supplied.brier']['signed_margin'] == pytest.approx(-.13)
    assert profile['metrics']['wgd.supplied.class_coverage_True']['signed_margin'] == -.25
    assert profile['clone_counts']['supplied'] == {'planned':4,'finite':3,'matched':4}
    assert 'private-qualification-evidence' not in json.dumps(profile)
    del feedback['gates']['real_copykat_comparisons']
    feedback['wgd']['metrics']['brier'] = float('nan')
    feedback['wgd']['policy']['auroc_min'] = .65
    legacy = development_profile(feedback)
    assert 'main.PCC' not in legacy['metrics'] and 'wgd' not in legacy['domains']
    assert legacy['metrics']['wgd.all.brier']['signed_margin'] is None
    assert legacy['metrics']['wgd.all.auroc']['value'] is None
    json.dumps(legacy, allow_nan=False)
    panel['frozen_asset']['key'] = 'qualification'
    assert 'wgd' not in development_profile(feedback, panel)['domains']


def test_mixed_gains_include_losses_and_do_not_replace_incumbent():
    first, _, _ = measured('seed')
    alternative, _, _ = measured('r2',pcc=.40, brier=.50, finite=2)
    table = branch_portfolio([first, alternative], 'seed')
    delta = table['alternate_parents']['r2']
    assert 'main.PCC' in delta['closer_to_gate']
    assert {'wgd.supplied.brier','wgd.supplied.clone_coverage'} <= set(delta['farther_from_gate'])
    assert table['incumbent_id'] == 'seed'
    alternative['correctness'] = 'failed'
    assert branch_portfolio([first, alternative], 'seed')['alternate_parents'] == {}
    alternative['summary']['development_profile']['candidate_id'] = 'seed'
    with pytest.raises(ValueError, match='identity'):
        branch_portfolio([first, alternative], 'seed')


def test_no_branch_on_a_tie_above_gate_or_across_domains():
    first, _, _ = measured('seed',pcc=.54)
    other, _, _ = measured('r2',pcc=.74)
    assert branch_portfolio([first, other],'seed')['alternate_parents'] == {}
    first, _, _ = measured('seed',pcc=.24)
    changed, _, _ = measured('r3',pcc=.6, section='b')
    assert 'main.PCC' in compare_profiles(changed['summary']['development_profile'],
                                         first['summary']['development_profile'])['unpaired']
    assert branch_portfolio([first, changed], 'seed')['alternate_parents'] == {}


def test_older_branch_is_available_to_planner_with_citable_values():
    old, feedback, _ = measured('old',pcc=.41)
    incumbent, _, _ = measured('seed')
    others = [measured('recent'+str(i))[0] for i in range(12)]
    records = [old, incumbent, *others]
    view = archive_context(records, 'seed')
    ids = {r['id'] for r in view}
    assert {'seed','old'} <= ids
    proposal = {'action':'refine', 'parent_id':'old', 'hypothesis':'Test the closer CNA margin',
                'change':'Compare one segment estimator','expected_observation':'Pair the CNA and WGD gate distances',
                'failure_risk':'Loss of clone match precision'}
    assert validate_proposal(proposal, view)['parent_id'] == 'old'
    memory = json.loads(round_memory_files([], 'seed',development_records=records)['round_memory.json'])
    assert 'old' in memory['development_branches']['alternate_parents']
    assert 'development_branches' not in json.loads(round_memory_files([], None)['round_memory.json'])
    files = planning_evidence_files([old],lambda row:feedback)
    registry = load_evidence_registry(files,[{'id':'old','code_sha256':old['code']['sha256']}])
    assert registry['old']['facts']['development_profile']['metrics']['main.PCC']['value'] == .41
