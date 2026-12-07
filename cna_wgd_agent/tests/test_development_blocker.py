import json
from pathlib import Path

import pytest

from bioalgo.campaign_feedback import with_generation_failure
from bioalgo.development_blocker import make_development_blocker
from bioalgo.provider import ProviderError
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response


PLAN = 'Use edge-dependent penalties but implement the named scalar-only solver.'
ARGUMENTS = dict(source_file='experiment.json', exact_quote=PLAN,
    implementation_conflict='The selected objective has varying edge penalties; the named solver specification only covers a scalar.',
    required_planner_decision='Specify the weighted solver steps or clarify how the original objective must be implemented.')


def test_citations_use_original_snapshot_and_do_not_accept_fabricated_quote(tmp_path):
    submitted, blockers = [], []
    original = json.dumps({'implementation': PLAN})
    tool = make_development_blocker(tmp_path, {'experiment.json': original}, submitted, blockers)
    (tmp_path/'experiment.json').write_text('forged task statement')
    rejected = json.loads(tool.invoke({**ARGUMENTS, 'exact_quote': 'forged task statement'}))
    assert not rejected['accepted'] and not submitted and not blockers
    accepted = json.loads(tool.invoke(ARGUMENTS))
    assert accepted['accepted'] and not accepted['candidate_accepted']
    assert blockers[0]['exact_quote'] == PLAN
    assert not (tmp_path/'candidate.py').exists()
    assert not json.loads(tool.invoke(ARGUMENTS))['accepted']


@pytest.mark.parametrize('backend', ['native','json_action'])
def test_real_worker_exits_to_planning_feedback_without_accepting_candidate(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch, request_limit=8)
    monkeypatch.setattr(provider, '_transport', lambda payload: tool_response(
        backend, 'request_plan_clarification', ARGUMENTS, 'clarify'))
    with pytest.raises(ProviderError) as raised:
        DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'developer', 'Implement the supplied experiment.', tmp_path/'workers',
            required_artifacts=['candidate.py','design.md'],
            initial_files={'candidate.py':'value = 1\n', 'experiment.json': json.dumps({'implementation': PLAN})})
    assert raised.value.category == 'development_clarification'
    assert provider.request_count == 1
    old = {'measurement_identity': {'candidate_id': 'previous'}, 'gates': {'passed': False}}
    feedback = with_generation_failure(old, raised.value)
    assert feedback['measurement_identity'] == old['measurement_identity']
    assert 'model_generation_failure' not in old
    failure = feedback['model_generation_failure']
    assert failure['consecutive_failures'] == 1
    assert failure['development_blocker']['exact_quote'] == PLAN
    again = with_generation_failure(feedback, raised.value)
    assert again['model_generation_failure']['consecutive_failures'] == 2
    workspace = next((tmp_path/'workers').iterdir())
    assert (workspace/'candidate.py').read_text() == 'value = 1\n'
    assert (workspace/'development_blocker.json').is_file()
    assert not (workspace/'worker_result.json').exists()
