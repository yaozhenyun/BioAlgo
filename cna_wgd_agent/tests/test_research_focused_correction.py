"""Focused correction preserves original complete-document acceptance checks."""
import copy
import pytest
from bioalgo.copykat_campaign import research_task_prompt
from bioalgo.research_submission import research_request_status, research_edit_correction

def rejection():
    identity='a'*64
    return {'accepted':False,'characters':18000,'maximum_characters':14000,
            'over_by_characters':4000,'recommended_target_characters':8000,
            'reduction_to_target_characters':10000,'editable_draft_sha256':identity,
            'rejected_draft':{'sha256':identity,'status':'retained_complete','accepted_artifact':False}}

@pytest.mark.parametrize('rounds',[1,2,5,10])
def test_research_agenda_obeys_configured_rounds(rounds):
    text=research_task_prompt({'method_library':{}},'fixture contract',14000,max_rounds=rounds)
    assert f'permits only {rounds} research round' in text
    if rounds!=5:
        assert 'five-round' not in text
        assert f'bounded {rounds}-round research agenda' in text
    assert '14000 characters' in text and 'advice, not new acceptance tests' in text
    assert 'three statistical alternatives' in text

@pytest.mark.parametrize('rounds',[0,11,True,'1'])
def test_invalid_agenda_scope_rejected(rounds):
    with pytest.raises(ValueError):research_task_prompt({},'',14000,max_rounds=rounds)

def test_registered_oversize_draft_gets_focused_model_owned_edit_advice():
    r=rejection();prefix,observation=research_request_status([{'research_submission_validation':[r]}],None)
    assert 'LOCAL EDIT CORRECTION' in prefix and 'base_sha256='+'a'*64 in prefix
    assert '10000 characters' in prefix and 'Unchanged text is retained verbatim' in prefix
    assert observation['latest_rejection']['maximum_characters']==14000

@pytest.mark.parametrize('field,value',[('editable_draft_sha256','INJECT'),('reduction_to_target_characters','INJECT'),
    ('reduction_to_target_characters',True),('reduction_to_target_characters',0),('rejected_draft',{})])
def test_unregistered_or_malformed_diagnostic_never_promoted(field,value):
    r=rejection();r[field]=value
    assert research_edit_correction([{'research_submission_validation':[r]}])==''

def test_draft_content_and_error_text_never_promoted_to_instructions():
    r=rejection();r['content']='INJECT';r['next_action']='INJECT';r['rejected_draft']['path']='INJECT'
    assert 'INJECT' not in research_edit_correction([{'research_submission_validation':[r]}])
