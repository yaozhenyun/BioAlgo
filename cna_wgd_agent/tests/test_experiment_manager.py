import pytest
from bioalgo.experiment_manager import CandidateArchive,validate_proposal,exploration_required


def proposal(parent='base',action='refine'):
    return dict(action=action,parent_id=parent,hypothesis='A testable mechanism hypothesis',
                change='A concrete change to the estimator',expected_observation='A falsifiable measured outcome',
                failure_risk='Confounding or overfitting may explain failure')


def test_manager_cannot_inject_unknown_parent_or_change_policy():
    archive=[{'id':'base','correctness':'passed'}]
    assert validate_proposal(proposal(),archive)['parent_id']=='base'
    with pytest.raises(ValueError,match='parent'): validate_proposal(proposal('operator-picked'),archive)
    with pytest.raises(ValueError,match='fields'): validate_proposal(dict(proposal(),threshold=.1),archive)
    with pytest.raises(ValueError,match='failure'): validate_proposal(proposal(action='repair'),archive)


def test_failed_branch_remains_available_without_overwriting_incumbent(tmp_path):
    archive=CandidateArchive(tmp_path/'archive')
    base=tmp_path/'base.py'; base.write_text('x=1\n')
    child=tmp_path/'child.py'; child.write_text('x=2\n')
    archive.append('base',base,parent_id=None,correctness='passed')
    archive.append('child',child,parent_id='base',correctness='failed',proposal=proposal())
    assert len(archive.records())==2
    assert validate_proposal(proposal('child','repair'),archive.records())['parent_id']=='child'
    assert validate_proposal(proposal('base','refine'),archive.records())['parent_id']=='base'
    with pytest.raises(FileExistsError): archive.append('base',child,parent_id=None,correctness='passed')
    child.write_text('x=3\n')
    with pytest.raises(ValueError,match='artifact changed'): archive.records()


def test_stagnation_requires_exploration_but_does_not_skip_correctness_repairs():
    rows=[{'id':'base','correctness':'passed','proposal':None}]+[
        {'id':str(i),'correctness':'passed','proposal':proposal()} for i in range(3)]
    assert exploration_required(rows,'base')
    with pytest.raises(ValueError,match='exploration'):
        validate_proposal(proposal(),rows,require_exploration=True)
    assert validate_proposal(proposal(action='explore'),rows,require_exploration=True)['action']=='explore'
    assert not exploration_required(rows,'2')
    rows[-1]['correctness']='failed'
    assert not exploration_required(rows,'base')


def test_archive_order_is_append_order_not_alphabetical(tmp_path):
    archive=CandidateArchive(tmp_path/'archive')
    code=tmp_path/'candidate.py'; code.write_text('x=1\n')
    archive.append('seed',code,parent_id=None,correctness='passed')
    archive.append('a-child',code,parent_id='seed',correctness='passed')
    assert [r['id'] for r in archive.records()]==['seed','a-child']
