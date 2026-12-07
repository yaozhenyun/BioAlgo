"""Real controller/gates/journal, real NPZ release comparisons, fake external jobs."""
from pathlib import Path

import pytest

from bioalgo import real_execution
from bioalgo.util import read_json, write_json, sha256
from test_autonomous_controller import ControllerHarness


def test_controller_publishes_only_after_verified_staged_execution(tmp_path, monkeypatch):
    harness = ControllerHarness(tmp_path, monkeypatch, ['good'])
    result = harness.run()
    assert result['status'] == 'qualified', result
    assert harness.release_applications == ['api-r001']
    release = read_json(result['release'])
    ref = release['verification']
    assert sha256(Path(ref['receipt'])) == ref['sha256']
    verified = read_json(ref['receipt'])['result']
    assert verified['comparison']['called_entries'] > 0
    assert verified['comparison']['observed_positive_entries'] > 0
    source = Path(verified['source_candidate']['path'])
    packaged = Path(verified['inputs']['packaged_candidate']['path'])
    executed = Path(verified['application']['job']['spec']['workspace']) / 'candidate.py'
    assert source.read_bytes() == packaged.read_bytes() == executed.read_bytes()
    assert not list((tmp_path / 'runs/fixture-controller').glob('release-pending-*'))
    assert harness.run()['status'] == 'qualified'
    assert harness.release_applications == ['api-r001']


@pytest.mark.parametrize('failure', ['failed', 'unknown_after_restart'])
def test_release_failure_never_publishes_or_duplicates_unknown_job(tmp_path, monkeypatch, failure):
    harness = ControllerHarness(tmp_path, monkeypatch, ['good'])
    original = real_execution.apply_candidate
    def injected(observation, candidate, out, **kwargs):
        app = original(observation, candidate, out, **kwargs)
        if any(p.name.endswith('-release-verification') for p in out.parents):
            app['status'] = app['job']['status'] = failure
            app['job']['exit_code'] = 1 if failure == 'failed' else None
            write_json(Path(app['job']['output_dir']).parent / 'job.json', app['job'])
            write_json(out / 'application.json', app)
        return app
    monkeypatch.setattr(real_execution, 'apply_candidate', injected)
    for _ in range(2):
        result = harness.run()
        assert result['status'] == 'blocked', result
        assert not (tmp_path / 'runs/fixture-controller/release').exists()
    assert harness.release_applications == ['api-r001']
    assert len([call for call in harness.model_calls if call['role'] == 'developer']) == 1


@pytest.mark.parametrize('mutation', ['missing_link', 'receipt', 'completed_job', 'raw_array'])
def test_published_resume_rechecks_verification_without_model_or_job(tmp_path, monkeypatch, mutation):
    harness = ControllerHarness(tmp_path, monkeypatch, ['good'])
    first = harness.run()
    assert first['status'] == 'qualified'
    manifest = Path(first['release'])
    info = read_json(manifest)
    receipt = Path(info['verification']['receipt'])
    result = read_json(receipt)['result']
    if mutation == 'missing_link':
        del info['verification']
        write_json(manifest, info)
    elif mutation == 'receipt':
        receipt.write_text('{}')
    else:
        output = Path(result['application']['job']['output_dir'])
        (output.parent / 'job.json' if mutation == 'completed_job' else output / 'predictions.npz').write_bytes(b'tamper')
    calls = len(harness.model_calls)
    with pytest.raises(ValueError): harness.run()
    assert len(harness.model_calls) == calls
    assert harness.release_applications == ['api-r001']
