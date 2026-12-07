"""Source-probe failures remain failures while safe diagnostics locate errors."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from bioalgo import source_probe as probes

IMAGE = 'sha256:' + 'a' * 64
SOURCE = 'def transform(value):\n    return [value][5]\n'
PROBE = 'def probe(module):\n    return {"value": module.transform(2)}\n'


def diagnostic(**updates):
    return {"schema": "bioalgo-source-probe-failure-v1", "phase": "probe_execution",
            "exception_type": "IndexError", "frames": [{"source": "source", "line": 2}], **updates}


def write_record(tmp_path, value):
    path = tmp_path / 'result.json'
    path.write_text(json.dumps(value))
    return path


def read(path):
    return probes.failure_diagnostic(path, source=SOURCE, probe_code=PROBE)


def run_bootstrap(tmp_path, source=SOURCE, probe=PROBE):
    work = tmp_path / 'input'
    work.mkdir()
    (work / 'source.py').write_text(source)
    (work / 'model_probe.py').write_text(probe)
    # Only fixed, locally authored fixtures execute here; no model source/data.
    bootstrap = probes.BOOTSTRAP.replace('/work/', str(work) + '/')
    script = work / 'bootstrap.py'
    script.write_text(bootstrap)
    output = tmp_path / 'output.json'
    output.touch()
    process = subprocess.run([sys.executable, '-B', str(script), str(output)],
                             capture_output=True, text=True, timeout=5)
    return process, output


def test_candidate_exception_returns_location_but_remains_exit_one(tmp_path):
    process, output = run_bootstrap(tmp_path)
    assert process.returncode == 1
    assert process.stdout == process.stderr == ''
    value = read(output)
    assert value['phase'] == 'probe_execution'
    assert value['exception_type'] == 'IndexError'
    assert value['frames'][-1] == {'source': 'source', 'line': 2}
    assert value['frames'][-2] == {'source': 'probe', 'line': 2}
    with pytest.raises(ValueError):
        probes.scalar_result(output, ['value'])


@pytest.mark.parametrize('source,probe,phase,error', [
    ('raise ValueError("secret")\n', PROBE, 'source_import', 'ValueError'),
    (SOURCE, 'raise ImportError("secret")\n', 'probe_import', 'ImportError'),
    (SOURCE, 'def probe(module):\n    raise KeyError("secret")\n', 'probe_execution', 'KeyError'),
    (SOURCE, 'def probe(module):\n    return {"value": float("nan")}\n', 'result_serialization', 'ValueError'),
    (SOURCE, 'def probe(module):\n    class SecretNamedError(Exception): pass\n    raise SecretNamedError("secret")\n', 'probe_execution', 'OtherError'),
])
def test_only_fixed_error_labels_and_phase_escape_the_bootstrap(tmp_path, source, probe, phase, error):
    process, output = run_bootstrap(tmp_path, source, probe)
    assert process.returncode == 1
    assert process.stdout == process.stderr == ''
    assert 'secret' not in output.read_text().lower()
    value = probes.failure_diagnostic(output, source=source, probe_code=probe)
    assert (value['phase'], value['exception_type']) == (phase, error)


def test_success_preserves_original_scalar_protocol_and_suppresses_output(tmp_path):
    process, output = run_bootstrap(tmp_path, 'print("secret")\ndef transform(x):\n    return x + 1\n')
    assert process.returncode == 0
    assert process.stdout == process.stderr == ''
    assert probes.scalar_result(output, ['value']) == {'value': 3}
    with pytest.raises(ValueError):
        read(output)


def test_system_exit_has_no_fabricated_diagnostic(tmp_path):
    process, output = run_bootstrap(tmp_path, 'raise SystemExit(1)\n')
    assert process.returncode == 1
    assert output.read_bytes() == b''


def test_deep_stack_has_only_last_eight_bounded_locations(tmp_path):
    source = 'def transform(n):\n    if n: return transform(n-1)\n    raise ValueError("secret")\n'
    probe = 'def probe(module):\n    return {"value": module.transform(30)}\n'
    process, output = run_bootstrap(tmp_path, source, probe)
    assert process.returncode == 1
    value = probes.failure_diagnostic(output, source=source, probe_code=probe)
    assert len(value['frames']) == 8
    assert value['frames'][-1] == {'source': 'source', 'line': 3}


@pytest.mark.parametrize('value', [
    [], None, {}, diagnostic(extra='secret'), diagnostic(schema='wrong'),
    diagnostic(phase='secret'), diagnostic(phase=[]),
    diagnostic(exception_type='SecretError'), diagnostic(exception_type=[]),
    diagnostic(frames={}), diagnostic(frames=[{}] * 9),
    diagnostic(frames=[{'source': '/private/path', 'line': 1}]),
    diagnostic(frames=[{'source': [], 'line': 1}]),
    diagnostic(frames=[{'source': 'source', 'line': 1, 'message': 'secret'}]),
    diagnostic(frames=[{'source': 'source', 'line': 0}]),
    diagnostic(frames=[{'source': 'source', 'line': True}]),
    diagnostic(frames=[{'source': 'source', 'line': 3}]),
    diagnostic(frames=[{'source': 'probe', 'line': 1.0}]),
    diagnostic(frames=[{'source': 'bootstrap', 'line': 100000}]),
])
def test_diagnostic_schema_rejects_unbounded_text_and_invalid_locations(tmp_path, value):
    with pytest.raises(ValueError):
        read(write_record(tmp_path, value))


@pytest.mark.parametrize('text', ['{', '[' * 1500 + '0' + ']' * 1500,
    '{"schema":"bioalgo-source-probe-failure-v1","schema":"other"}', 'x' * 4097, ''])
def test_malformed_or_oversized_diagnostics_are_rejected(tmp_path, text):
    path = tmp_path / 'result.json'
    path.write_text(text)
    with pytest.raises(ValueError):
        read(path)


def test_symlink_and_missing_diagnostics_are_rejected(tmp_path):
    original = write_record(tmp_path, diagnostic())
    link = tmp_path / 'link.json'
    link.symlink_to(original)
    for path in (link, tmp_path / 'missing.json'):
        with pytest.raises(ValueError):
            read(path)


def fake_runner(monkeypatch, payload, *, status='failed', exit_code=1):
    class FakeRunner:
        def __init__(self, root, registry):
            self.output = Path(root) / 'probe/output'
        def submit_job(self, *args, **kwargs):
            self.output.mkdir(parents=True)
            if payload is not None:
                (self.output / 'probe_result.json').write_text(json.dumps(payload))
            return {'id': 'probe'}
        def wait_until_terminal(self, *args, **kwargs):
            return {'status': status, 'exit_code': exit_code, 'fingerprint': 'fixture',
                    'output_dir': str(self.output)}
    monkeypatch.setattr(probes, 'JobRunner', FakeRunner)


def test_failed_job_attaches_safe_diagnostic_without_scalar_or_success(tmp_path, monkeypatch):
    fake_runner(monkeypatch, diagnostic())
    result = probes.run_source_probe(SOURCE, PROBE, ['value'], tmp_path / 'run', image=IMAGE)
    assert result['status'] == result['job_status'] == 'failed'
    assert result['exit_code'] == 1
    assert result['category'] == 'probe_execution_failed'
    assert result['failure_diagnostic'] == diagnostic()
    assert len(result['failure_diagnostic_sha256']) == 64
    assert 'not independent proof' in result['failure_diagnostic_limits']
    assert 'scalars' not in result and 'result_sha256' not in result


@pytest.mark.parametrize('payload,status,exit_code', [
    (None, 'failed', 1), ({'value': 123}, 'failed', 1),
    (diagnostic(extra='secret'), 'failed', 1),
    (diagnostic(), 'timeout', 124), (diagnostic(), 'failed', 137),
    (diagnostic(), 'running', None),
])
def test_absent_invalid_or_unresolved_failure_diagnostics_do_not_change_job_state(tmp_path, monkeypatch, payload, status, exit_code):
    fake_runner(monkeypatch, payload, status=status, exit_code=exit_code)
    result = probes.run_source_probe(SOURCE, PROBE, ['value'], tmp_path / 'run', image=IMAGE)
    assert result['status'] == 'failed'
    assert result['job_status'] == status
    assert result['category'] == 'probe_execution_failed'
    assert 'failure_diagnostic' not in result and 'scalars' not in result


def test_failure_envelope_on_completed_job_is_never_accepted_as_success(tmp_path, monkeypatch):
    fake_runner(monkeypatch, diagnostic(), status='completed', exit_code=0)
    result = probes.run_source_probe(SOURCE, PROBE, ['value'], tmp_path / 'run', image=IMAGE)
    assert result['status'] == 'failed'
    assert result['category'] == 'invalid_scalar_result'
    assert 'scalars' not in result and 'failure_diagnostic' not in result
