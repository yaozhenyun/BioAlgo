import json
import pytest
from bioalgo import partition_specialist as ps


@pytest.mark.parametrize('role',['experiment_manager','code_reviewer'])
def test_parent_design_receives_its_own_development_counts_without_implementation(role):
    chosen=dict(head={'source_sha256':'module_sha','method':'group comparison','source_path':'private_source'},
                score={'results':{'inferred':dict(planned=2,scored=2,matched=3,truth=6,groups=4,called=2,unused='private_measurement'),
                                  'private_mode':{'private':'private_measurement'}}},
                reserved_development={'results':{'inferred':dict(planned=3,scored=3,matched=1,truth=9,groups=2,called=2)}})
    prompt,files=ps.design_study_context('parent',role,'plan',{'contract':'kept'},dict(chosen=chosen))
    assert 'own proposal' in prompt and files['contract']=='kept'
    text=files['current_membership_study.json']
    packet=json.loads(text)
    assert packet['source_sha256']=='module_sha' and packet['pilot']['inferred']['matched']==3
    assert packet['different_development_seeds']['inferred']['matched']==1
    assert 'private_' not in text and 'partition_study_source.py' not in files


@pytest.mark.parametrize('role',['idea_generator','code_reviewer'])
def test_fresh_prospective_protocol_is_identical_for_any_study_outcome(role):
    inputs={'task_contract.md':'fixture'}
    first=ps.design_study_context('denovo',role,'draft',inputs,dict(chosen=None))
    second=ps.design_study_context('denovo',role,'draft',inputs,dict(chosen={'secret':'never paste this'}))
    assert first==second and first[1] is inputs
    assert 'prospective comparison' in first[0] and 'never paste' not in first[0]


def test_no_parent_study_and_unrelated_roles_keep_original_files():
    files={'contract':'X'}
    for route,role in [('parent','experiment_manager'),('denovo','literature_researcher')]:
        assert ps.design_study_context(route,role,'P',files,dict(chosen=None))==('P',files)
