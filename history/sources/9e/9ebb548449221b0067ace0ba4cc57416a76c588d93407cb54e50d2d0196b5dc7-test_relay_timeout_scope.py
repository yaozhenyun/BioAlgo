import pytest

from bioalgo.provider import Provider


def test_extended_socket_deadline_only_for_unrestricted_server_relay(monkeypatch):
    monkeypatch.setenv('LLM_BASE_URL', 'http://127.0.0.1:18765/v1')
    assert Provider(timeout=690, unrestricted=True)._socket_timeout() == 690
    with pytest.raises(ValueError, match='timeout <=300'):
        Provider(timeout=690)
    monkeypatch.setenv('LLM_BASE_URL', 'https://api.openai.com/v1')
    assert Provider(timeout=300, unrestricted=True)._socket_timeout() == 300
    with pytest.raises(ValueError, match='timeout <=300'):
        Provider(timeout=690, unrestricted=True)
