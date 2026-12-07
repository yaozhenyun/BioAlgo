"""Research handoff keeps complete limitations under the actual role budget."""
import pytest
from bioalgo import copykat_campaign as campaign
from bioalgo.campaign_feedback import validate_submission
from bioalgo.provider import ProviderError


def test_budget_reserves_all_lessons_and_accepts_exact_boundary():
    lessons='history'*1600
    maximum=campaign.research_character_budget(lessons)
    tail=' important limitations'
    text='r'*(maximum-len(tail))+tail
    campaign.validate_research_handoff(text,lessons)
    from bioalgo.research_handoff import make_handoff, direct_handoff, ResearchHandoffContext
    handoff=make_handoff(text,lessons)
    prompt,brief=direct_handoff('Fixed task.',handoff)
    delivery=ResearchHandoffContext(handoff,'experiment_manager',prompt,brief)
    assert handoff['research']==text and handoff['lessons']==lessons
    assert delivery.contract['documents'][0]['characters']==maximum
    assert len(brief)<=24000 and len(prompt)<=40000
    with pytest.raises(ValueError,match='at most'):
        campaign.validate_research_handoff('r'*(maximum+1),lessons)


def test_oversized_report_is_model_output_error_not_silently_truncated(tmp_path):
    path=tmp_path/'evidence.md'
    path.write_text('r'*14509)
    with pytest.raises(ProviderError) as exc:
        validate_submission({},['evidence.md'],lambda *_:path,
            lambda result:campaign.validate_research_handoff(path.read_text(),'L'*10137))
    assert exc.value.category=='model_output'
    assert len(path.read_text())==14509


def test_empty_research_and_exhausted_context_are_rejected():
    with pytest.raises(ValueError):
        campaign.validate_research_handoff('  ','lessons')
    with pytest.raises(ValueError,match='No room'):
        campaign.research_character_budget('L'*24000)


def test_smaller_transport_synthesis_limit_preserves_complete_lessons_and_rejects_oversize():
    lessons = 'historical limits\n' * 500
    assert campaign.research_character_budget(lessons, maximum=8000) == 8000
    report = 'a' * 7950 + ' unresolved limitations remain.'
    campaign.validate_research_handoff(report, lessons, maximum=8000)
    assert campaign.bounded_research_brief(report, lessons) == report + campaign.RESEARCH_LESSONS_HEADER + lessons
    with pytest.raises(ValueError, match='at most 8000'):
        campaign.validate_research_handoff('r' * 8001, lessons, maximum=8000)
    assert campaign.research_character_budget('short legacy lessons') == 14000


def test_research_task_leaves_drafting_margin_without_changing_hard_limit():
    prompt = campaign.research_task_prompt({}, 'Fixed scientific contract', 8000)
    assert 'Complete synthesis limit: 8000 characters' in prompt
    assert 'Drafting target: at most 6400 characters' in prompt
    assert 'Do not aim at the exact limit' in prompt
    assert 'never omit a scientific caveat' in prompt
    # The drafting target is advice, not an added artifact acceptance threshold.
    campaign.validate_research_handoff('a'*8000, '', maximum=8000)
