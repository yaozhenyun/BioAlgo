from copy import deepcopy
from bioalgo.copykat_protocol import assess_campaign
from bioalgo.copykat_campaign_runtime import assess_development,search_merit
from bioalgo.campaign_feedback import decision_summary
from test_copykat_protocol import passing_evidence
import json


def test_positive_mean_cannot_hide_a_failed_old_seed():
    rows,real=passing_evidence()
    other=deepcopy(rows)
    for row in other:
        row['seed']=456
        row['candidate']['PCC']=.49
    combined=rows+other
    assert assess_campaign(combined,real,seeds=[123,456],semantics_passed=True)['qualified']
    result=assess_development(combined,real,seeds=[123,456],semantics_passed=True)
    assert not result['qualified']
    assert not result['per_seed']['456']['checks']['empirical_nb_PCC']
    assert search_merit(result)[1] < 0


def test_search_prefers_improving_weak_seed_over_inflating_easy_seed():
    a={'per_seed':{'1':{'checks':{'ok':True},'simulation_improvements':{'PCC':.5}},
                   '2':{'checks':{'ok':False},'simulation_improvements':{'PCC':-.1}}}}
    b=deepcopy(a)
    b['per_seed']['1']['simulation_improvements']['PCC']=.2
    b['per_seed']['2']['simulation_improvements']['PCC']=-.05
    assert search_merit(b)>search_merit(a)


def test_consumed_validation_is_visible_in_prompt_summary():
    failure={'gates':{'qualified':False,'simulation_improvements':{'PCC':-.15}}}
    summary=json.loads(decision_summary({'consumed_validation':failure}))
    assert summary['consumed_validation']==failure
