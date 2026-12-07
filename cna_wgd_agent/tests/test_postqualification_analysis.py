"""Every failed measured stage receives diagnosis before the next revision."""
from pathlib import Path

import pytest

from bioalgo.util import read_json, sha256
from test_autonomous_controller import ControllerHarness


@pytest.mark.parametrize('mode,key', [
    ('validation_failure', 'previous_validation_now_consumed_as_development'),
    ('real_equal', 'real_public_selection'),
    ('real_export_failure', 'real_execution_failure'),
])
def test_measured_failure_is_analyzed_before_next_developer(tmp_path, monkeypatch, mode, key):
    harness = ControllerHarness(tmp_path, monkeypatch, [mode, 'good'], real_export_failure=True)
    result = harness.run()
    assert result['status'] == 'qualified', result
    analysts = [c for c in harness.model_calls if c['role'] == 'performance_analyst']
    developers = [c for c in harness.model_calls if c['role'] == 'developer']
    assert len(analysts) == 1 and len(developers) == 2
    analysis = analysts[0]
    assert harness.model_calls.index(analysis) < harness.model_calls.index(developers[1])
    assert key in analysis['prompt']
    assert set(analysis['initial_files']) == {'candidate.py', 'design.md', 'baseline.py'}
    source = Path(harness.generated_sources[0][0])
    assert analysis['initial_files']['candidate.py'] == source.read_text()
    assert analysis['initial_files']['design.md'] == source.with_name('design.md').read_text()
    baseline = tmp_path / 'runs/fixture-controller/stages/baseline-source/attempt-000/candidate.py'
    assert analysis['initial_files']['baseline.py'] == baseline.read_text()
    assert sha256(baseline) == harness.config['baseline']['code_sha256']
    saved = read_json(tmp_path / 'runs/fixture-controller/round-002-feedback.json')
    assert key in saved
    assert saved['analysis'] == 'Explicit development failure analysis fixture.'
    assert saved['analysis'] in developers[1]['prompt']
    if mode == 'real_equal':
        assert saved[key]['qualified'] is False
        assert saved[key]['checks']['pcc_improvement'] is False
        assert saved[key]['checks']['macro_auc_improvement'] is False
        assert 'not unseen clinical validation' in saved['scope']
    if mode == 'validation_failure':
        batches = [b for b in harness.batches if b['split'] == 'evaluation']
        assert len(batches) == 2 and set(batches[0]['seeds']).isdisjoint(batches[1]['seeds'])


def test_resume_reuses_real_failure_analysis_without_repeating_model_calls(tmp_path, monkeypatch):
    from bioalgo import workers
    harness = ControllerHarness(tmp_path, monkeypatch, ['real_equal', 'good'])
    worker = workers.DeepAgentsWorker
    original = worker.run
    interrupted = False

    def run(self, role, prompt, workspace, **kwargs):
        nonlocal interrupted
        if (role == 'developer' and not interrupted
                and any(c['role'] == 'performance_analyst' for c in harness.model_calls)):
            interrupted = True
            raise RuntimeError('Explicit interruption after completed diagnosis')
        return original(self, role, prompt, workspace, **kwargs)

    monkeypatch.setattr(worker, 'run', run)
    stopped = harness.run()
    assert stopped['status'] == 'blocked'
    assert len([c for c in harness.model_calls if c['role'] == 'performance_analyst']) == 1
    receipt = tmp_path / 'runs/fixture-controller/stages/round-001-analysis/complete.json'
    before = sha256(receipt)
    result = harness.run()
    assert result['status'] == 'qualified', result
    assert sha256(receipt) == before
    assert len([c for c in harness.model_calls if c['role'] == 'performance_analyst']) == 1


def test_failed_diagnosis_cannot_silently_skip_to_next_revision(tmp_path, monkeypatch):
    from bioalgo import workers
    from bioalgo.provider import ProviderError
    harness = ControllerHarness(tmp_path, monkeypatch, ['real_equal', 'good'])
    worker = workers.DeepAgentsWorker
    original = worker.run

    def run(self, role, prompt, workspace, **kwargs):
        if role == 'performance_analyst':
            raise ProviderError('authentication', 'Explicit fixture service rejection')
        return original(self, role, prompt, workspace, **kwargs)

    monkeypatch.setattr(worker, 'run', run)
    result = harness.run()
    assert result['status'] == 'blocked'
    assert len([c for c in harness.model_calls if c['role'] == 'developer']) == 1
    assert not (tmp_path / 'runs/fixture-controller/release').exists()
