from pathlib import Path
from runpy import run_path

import pytest
import yaml

from bioalgo.engineering_limits import scope
from bioalgo.workers import DeepAgentsWorker


ANALYSIS_FIXTURES = run_path('/opt/bioalgo/cna_wgd_agent/tests/test_analysis_submission.py')
provider_for, tool_response, bound_tools = (
    ANALYSIS_FIXTURES[name] for name in ('provider_for', 'tool_response', 'bound_tools'))
RELEASE = Path(__file__).resolve().parents[1]
BAD_SOURCE = 'value = )\n'
GOOD_SOURCE = 'value = 1\n'
DESIGN = 'Fixture study design. No scientific claims.'


@pytest.mark.parametrize('backend', ['native', 'json_action'])
@pytest.mark.parametrize('repeated', [True, False])
def test_repeated_reads_start_controlled_precheck_with_six_requests_left(
        tmp_path, monkeypatch, backend, repeated):
    provider = provider_for(tmp_path, monkeypatch)
    engineering = yaml.safe_load((RELEASE/'dual.yaml').read_text())['engineering_limits']
    files = {'candidate.py': BAD_SOURCE, **{f'evidence-{i}.txt': str(i) for i in range(33)}}
    requests = []
    precheck = 31 if repeated else 34

    def transport(payload):
        requests.append(payload)
        index = len(requests)
        tool_names = bound_tools(payload, backend)
        assert not {'execute', 'task'} & tool_names
        if index < precheck:
            assert 'read_file' in tool_names
            filename = 'candidate.py' if repeated else f'evidence-{index - 1}.txt'
            return tool_response(backend, 'read_file', {'file_path': '/' + filename}, f'read-{index}')
        if index == precheck:
            assert tool_names == {'submit_candidate'}
            return tool_response(backend, 'submit_candidate', {}, 'precheck')
        assert index == precheck + 1
        assert 'submit_candidate' in tool_names
        return tool_response(backend, 'submit_candidate', {
            'candidate_edits': [{'old_string': 'value = )', 'new_string': 'value = 1'}],
            'design_content': DESIGN}, 'submit')

    monkeypatch.setattr(provider, '_transport', transport)
    with scope(engineering), provider.role_budget('developer', max_requests=36, timeout_seconds=120):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True, max_steps=64).run(
            'developer', 'Use the supplied evidence to repair the draft, then submit both files.',
            tmp_path/'workers', required_artifacts=['candidate.py', 'design.md'], initial_files=files)
        assert provider.role_budget_snapshot()['requests'] == precheck + 1
    assert len(requests) == provider.request_count == precheck + 1
    assert (Path(result.workspace)/'candidate.py').read_text() == GOOD_SOURCE
    assert (Path(result.workspace)/'design.md').read_text() == DESIGN
    audit = result.audit['effective_model_bindings']
    assert audit[precheck - 1]['candidate_submission_validation'][0]['accepted'] is False
    assert audit[precheck]['candidate_submission_validation'] == [{'accepted': True, 'errors': []}]
