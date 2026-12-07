"""A long submitted report must reach durable feedback and bounded prompts."""
from pathlib import Path

from bioalgo.util import read_json, sha256
from test_autonomous_controller import ControllerHarness


def test_long_analysis_preserves_recommendation_tail_for_next_developer(tmp_path, monkeypatch):
    from bioalgo import workers

    harness = ControllerHarness(tmp_path, monkeypatch, ['coverage', 'good'])
    worker_type = workers.DeepAgentsWorker
    original = worker_type.run
    report = ('HEAD_ANALYSIS_EVIDENCE\n' + 'Fixture measurement discussion.\n' * 400
              + '\nTAIL_RECOMMENDATION_MUST_REACH_DEVELOPER')
    assert len(report) > 6000

    def run(self, role, prompt, workspace, **kwargs):
        result = original(self, role, prompt, workspace, **kwargs)
        if role == 'performance_analyst':
            path = Path(result.workspace) / 'analysis.md'
            path.write_text(report)
            result.artifacts = [{'path': str(path), 'sha256': sha256(path)}]
        return result

    monkeypatch.setattr(worker_type, 'run', run)
    result = harness.run()
    assert result['status'] == 'qualified'
    saved = read_json(tmp_path / 'runs/fixture-controller/round-002-feedback.json')
    assert saved['analysis'] == report
    developers = [call for call in harness.model_calls if call['role'] == 'developer']
    assert len(developers) == 2
    assert 'HEAD_ANALYSIS_EVIDENCE' in developers[1]['prompt']
    assert 'TAIL_RECOMMENDATION_MUST_REACH_DEVELOPER' in developers[1]['prompt']
    assert len(developers[1]['prompt']) < 40000
    assert saved['gates']['qualified'] is False
    assert len(saved['development']) == 21
