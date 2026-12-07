import json
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import start_recovered_cycle as module
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    parent = tmp_path / 'runs' / module.PARENT
    parent.mkdir(parents=True)
    config = {'mode': 'live', 'budgets': {'max_model_requests': 24}, 'seeds': [137],
              'provider': {'max_retries': 0}}
    (parent / 'configuration.json').write_text(json.dumps({'config': config}))
    (parent / 'live_status.json').write_text(json.dumps({'status': 'blocked', 'category': 'http_error'}))
    (parent / 'model_requests.jsonl').write_text(''.join(json.dumps({'event': 'request_start', 'request_id': str(i)}) + '\n' for i in range(3)))
    (tmp_path / 'configs').mkdir()
    config['provider'] = {'max_retries': 2, 'retry_http_statuses': [502, 503, 504]}
    (tmp_path / 'configs/first_cycle.yaml').write_text(yaml.safe_dump(config))
    monkeypatch.setattr('sys.argv', ['start_recovered_cycle'])
    return module


def test_linked_launch_uses_remaining_budget_and_refuses_repeat(launcher, monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    calls = []
    def run(root, config, run_id):
        calls.append(config['budgets']['max_model_requests'])
        return {'status': 'completed'}
    monkeypatch.setattr(launcher, 'run_live', run)
    assert launcher.main() == 0
    assert launcher.main() == 2
    assert calls == [21]
    link = json.loads((launcher.ROOT / 'runs' / launcher.CHILD / 'continuation_link.json').read_text())
    assert link['aggregate_request_limit'] == 24 and link['parent_requests_used'] == 3


def test_missing_key_does_not_create_run_or_consume_budget(launcher, monkeypatch):
    monkeypatch.delenv('LLM_API_KEY', raising=False)
    monkeypatch.setattr(launcher, 'run_live', lambda *a: pytest.fail('No credentials'))
    assert launcher.main() == 2
    assert not (launcher.ROOT / 'runs' / launcher.CHILD).exists()


def test_scientific_changes_are_not_silently_inherited(launcher):
    config = launcher.ROOT / 'configs/first_cycle.yaml'
    changed = yaml.safe_load(config.read_text())
    changed['seeds'] = [999]
    config.write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError, match='Scientific configuration changed'):
        launcher.prepare()


def test_optimized_launch_records_explicit_unlimited_authorization(launcher, monkeypatch):
    import shutil
    parent = launcher.ROOT / 'runs' / launcher.CHILD
    shutil.copytree(launcher.ROOT / 'runs' / launcher.PARENT, parent)
    (parent / 'live_status.json').write_text(json.dumps({'status': 'blocked', 'category': 'protocol'}))
    path = launcher.ROOT / 'configs/first_cycle.yaml'
    config = yaml.safe_load(path.read_text())
    config['budgets']['max_model_requests'] = None
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr('sys.argv', ['start_recovered_cycle', '--optimized'])
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    calls = []
    def run(root, config, run_id):
        calls.append(config['budgets']['max_model_requests'])
        return {'status': 'completed'}
    monkeypatch.setattr(launcher, 'run_live', run)
    assert launcher.main() == 0 and launcher.main() == 2
    assert calls == [None]
    link = json.loads((launcher.ROOT / 'runs/live-wsl-optimized-evidence-20260922/continuation_link.json').read_text())
    assert link['unlimited_requests_authorized'] and link['aggregate_request_limit'] is None
