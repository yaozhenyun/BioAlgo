"""Finite source probes are isolated examples, never synthetic gate evidence."""
import hashlib
import json
from pathlib import Path

import pytest

from bioalgo import source_probe as probes


IMAGE = 'sha256:' + 'a' * 64
SOURCE = 'def transform(value):\n    return value + 1\n'
PROBE = 'def probe(module):\n    return {"offset": module.transform(2) - 2}\n'


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def test_probe_validation_never_executes_source():
    probes.validate_probe('def probe(module):\n    raise AssertionError("not on host")\n', ['value'])


@pytest.mark.parametrize('code,fields', [
    ('raise RuntimeError("top-level")', ['value']),
    ('def wrong(module):\n    return {}', ['value']),
    ('def probe(module=print("side effect")):\n    return {}', ['value']),
    ('@print\ndef probe(module):\n    return {}', ['value']),
    (PROBE, ['offset', 'offset']),
    (PROBE, ['patient/name']),
    (PROBE, ['v'] * 25),
    ('x' * 12001, ['value']),
])
def test_invalid_contracts_are_rejected_before_execution(code, fields):
    with pytest.raises((ValueError, SyntaxError)):
        probes.validate_probe(code, fields)


@pytest.mark.parametrize('content', [
    '{"offset":"patient ABC secret"}', '{"offset":[1,2]}',
    '{"offset":NaN}', '{"offset":1e309}', '{"offset":1e101}',
    '{"offset":3,"unrequested":4}', '{"offset":3,"offset":4}',
    '{"other":3}', '[]', 'x' * 4097, '[' * 1500 + '0' + ']' * 1500,
])
def test_scalar_reader_rejects_unrequested_nonfinite_or_textual_results(tmp_path, content):
    file = tmp_path / 'result.json'
    file.write_text(content)
    with pytest.raises((ValueError, OverflowError)):
        probes.scalar_result(file, ['offset'])


def test_scalar_reader_accepts_flat_numbers_and_booleans(tmp_path):
    file = tmp_path / 'result.json'
    file.write_text('{"offset":3.0,"equal":false}')
    assert probes.scalar_result(file, ['offset', 'equal']) == {'offset': 3.0, 'equal': False}


def test_scalar_reader_rejects_symbolic_links(tmp_path):
    original = tmp_path / 'original.json'
    original.write_text('{"offset":3}')
    link = tmp_path / 'result.json'
    link.symlink_to(original)
    with pytest.raises(ValueError):
        probes.scalar_result(link, ['offset'])


@pytest.fixture
def tool_state(tmp_path, monkeypatch):
    directory = tmp_path / 'workers/session_fixture'
    directory.mkdir(parents=True)
    (directory / 'parent.py').write_text(SOURCE)
    (directory / 'feedback.json').write_text('{"not_mounted":"secret patient marker"}')
    calls = []

    def fake_run(source, probe_code, fields, output, *, image):
        calls.append((source, probe_code, fields, output, image))
        output.mkdir(parents=True, exist_ok=False)
        result = {'status': 'completed', 'scalars': {'offset': 1}, 'limitations': probes.LIMITATIONS}
        (output / 'evidence.json').write_text(json.dumps(result))
        return result

    monkeypatch.setattr(probes, 'run_source_probe', fake_run)
    audit = [{}]
    tool = probes.make_source_probe(directory, {'parent.py': SOURCE, 'feedback.json': '{}'}, IMAGE, audit)
    args = {'source_name': '/parent.py', 'source_sha256': digest(SOURCE),
            'probe_code': PROBE, 'expected_fields': ['offset']}
    return directory, calls, audit, tool, args


def test_only_initial_bound_sources_are_available(tool_state):
    directory, calls, audit, tool, args = tool_state
    for name in ('../parent.py', 'feedback.json', '/etc/passwd', 'missing.py'):
        assert json.loads(tool.invoke({**args, 'source_name': name}))['accepted'] is False
    mismatch = json.loads(tool.invoke({**args, 'source_sha256': '0' * 64}))
    assert mismatch['category'] == 'source_identity_mismatch'
    assert mismatch['expected_source_sha256'] == digest(SOURCE)
    assert digest(SOURCE) in tool.description
    assert audit[0]['source_probe_rejections'][-1] == mismatch
    (directory / 'parent.py').write_text(SOURCE + '\n# changed')
    assert json.loads(tool.invoke(args))['category'] == 'initial_source_changed'
    assert calls == []


def test_probe_quota_and_evidence_are_outside_worker_writable_root(tool_state):
    directory, calls, audit, tool, args = tool_state
    first = json.loads(tool.invoke(args))
    second = json.loads(tool.invoke(args))
    rejected = json.loads(tool.invoke(args))
    assert first['status'] == second['status'] == 'completed'
    assert second['remaining_probes'] == 0
    assert rejected['category'] == 'probe_budget_exhausted'
    assert len(calls) == len(audit[0]['source_probes']) == 2
    for _, _, _, output, _ in calls:
        assert not output.is_relative_to(directory)
        assert output.is_relative_to(directory.parent)
    assert 'secret patient marker' not in json.dumps(first)
    assert 'performance' in first['limitations']


def test_wrong_probe_schema_is_correctable_without_spending_execution_quota(tool_state):
    _, calls, _, tool, args = tool_state
    assert json.loads(tool.invoke({**args, 'extra': 'forbidden'}))['accepted'] is False
    assert json.loads(tool.invoke({**args, 'probe_code': 'return 1'}))['category'] == 'compile_error'
    assert calls == []
    assert json.loads(tool.invoke(args))['remaining_probes'] == 1


def test_runner_uses_only_minimal_source_and_docker_limits(tmp_path, monkeypatch):
    recorded = {}

    class FakeRunner:
        def __init__(self, root, registry):
            recorded['registry'] = registry
            self.root = Path(root)

        def submit_job(self, env, workspace, script, **options):
            recorded.update(environment=env, workspace=workspace, script=script, options=options)
            output = self.root / 'probe/output'
            output.mkdir(parents=True)
            (output / 'probe_result.json').write_text('{"offset":1}')
            return {'id': 'probe'}

        def wait_until_terminal(self, job, **options):
            return {'status': 'completed', 'exit_code': 0, 'fingerprint': 'fixture',
                    'output_dir': str(self.root / 'probe/output')}

    monkeypatch.setattr(probes, 'JobRunner', FakeRunner)
    result = probes.run_source_probe(SOURCE, PROBE, ['offset'], tmp_path / 'probe', image=IMAGE)
    spec = recorded['registry'].resolve('synthetic-source-probe')
    assert spec.kind == 'docker' and spec.image == IMAGE
    assert spec.memory_limit == '1g' and spec.cpu_limit == 1
    assert recorded['options']['timeout'] == 30
    assert recorded['options']['single_output_file'] == 'probe_result.json'
    assert recorded['options']['args'] == ['{output_file}']
    assert sorted(p.name for p in recorded['workspace'].iterdir()) == ['bootstrap.py', 'model_probe.py', 'source.py']
    assert result['source_sha256'] == digest(SOURCE)
    assert result['scalars'] == {'offset': 1}
    assert (tmp_path / 'probe/evidence.json').is_file()


def test_unpinned_image_rejected_before_output_creation(tmp_path):
    output = tmp_path / 'probe'
    with pytest.raises(ValueError, match='pinned'):
        probes.run_source_probe(SOURCE, PROBE, ['offset'], output, image='latest')
    assert not output.exists()
