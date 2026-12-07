"""Request controls are explicit, validated and recorded without secrets."""
import pytest

from bioalgo.provider import Provider


def test_reasoning_and_token_limit_reach_wire_and_ledger(monkeypatch, tmp_path):
    monkeypatch.setenv('LLM_API_KEY', 'fixture-secret')
    provider = Provider(tmp_path / 'ledger.jsonl', reasoning_effort='low', max_output_tokens=4096, max_retries=0)
    payloads = []
    def transport(payload):
        payloads.append(payload)
        return {'status': 'completed', 'output': [{'type': 'message', 'role': 'assistant', 'content': [
            {'type': 'output_text', 'text': 'fixture'}]}]}
    monkeypatch.setattr(provider, '_transport', transport)
    provider.request('fixture', role='planner')
    assert payloads[0]['reasoning'] == {'effort': 'low'}
    assert payloads[0]['max_output_tokens'] == 4096
    assert provider.records[0]['reasoning_effort'] == 'low'
    assert provider.records[0]['max_output_tokens'] == 4096
    assert 'fixture-secret' not in provider.log_path.read_text()
    default = Provider(max_retries=0)
    monkeypatch.setattr(default, '_transport', transport)
    default.request('fixture')
    assert 'reasoning' not in payloads[1] and 'max_output_tokens' not in payloads[1]


@pytest.mark.parametrize('value', [0, -1, 1.5, True, 131073, '4096'])
def test_invalid_token_limits_rejected(value):
    with pytest.raises(ValueError):
        Provider(max_output_tokens=value)


def test_invalid_reasoning_effort_rejected():
    with pytest.raises(ValueError):
        Provider(reasoning_effort='disabled')
