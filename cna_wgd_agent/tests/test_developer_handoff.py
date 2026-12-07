import pytest
from bioalgo.developer_handoff import focused_developer_handoff


def test_context_routing_preserves_full_task_evidence_and_source():
    initial={'candidate.py':'source\n', 'experiment.json':'{"change":"complete estimator"}',
             'comparison.json':'all measurements'}
    original=dict(initial)
    prompt, files, context=focused_developer_handoff('FULL CONTRACT\n'+'rule '*3000,initial,'research '*4000)
    assert initial==original
    assert all(files[key]==value for key,value in original.items())
    assert files['development_task.md']=='FULL CONTRACT\n'+'rule '*3000
    assert files['research_context.md']=='research '*4000
    assert context is None
    assert 'development_task.md' in prompt and 'research_context.md' in prompt


def test_handoff_cannot_replace_an_existing_reference():
    with pytest.raises(ValueError,match='collision'):
        focused_developer_handoff('task',{'development_task.md':'original'},None)


def test_nontext_evidence_is_not_silently_stringified():
    with pytest.raises(ValueError,match='text'):
        focused_developer_handoff('task',{}, {'data':'unexpected'})
