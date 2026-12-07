"""A truncated HTTP body is discarded and retried within the existing bounded client."""
from http.client import IncompleteRead
import pytest
from bioalgo import literature_catalog as catalog


class Response:
    def __init__(self, chunks):
        self.chunks = list(chunks)
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def read1(self, _limit):
        value = self.chunks.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value


@pytest.mark.parametrize('prefix', [[], [b'partial'], [b'first', b'second']])
def test_incomplete_body_is_discarded_before_successful_retry(monkeypatch, prefix):
    replies = [Response([*prefix, IncompleteRead(b'untrusted-tail', 100)]),
               Response([b'complete-primary-document', b''])]
    calls = []
    def open_response(request, **kwargs):
        calls.append(request.full_url)
        return replies.pop(0)
    monkeypatch.setattr(catalog, 'urlopen', open_response)
    monkeypatch.setattr(catalog.time, 'sleep', lambda _: None)
    raw, url = catalog._EntrezClient().request('efetch', db='pubmed', id='123')
    assert raw == b'complete-primary-document'
    assert calls == [url, url] and not replies


def test_repeated_incomplete_bodies_become_explicit_retrieval_failure(monkeypatch):
    calls = []
    def open_response(request, **kwargs):
        calls.append(request.full_url)
        return Response([b'private-partial-content', IncompleteRead(b'untrusted-tail', 100)])
    monkeypatch.setattr(catalog, 'urlopen', open_response)
    monkeypatch.setattr(catalog.time, 'sleep', lambda _: None)
    with pytest.raises(catalog.LiteratureCatalogError, match='IncompleteRead') as captured:
        catalog._EntrezClient().request('efetch', db='pmc', id='123')
    assert len(calls) == 2
    assert 'private-partial-content' not in str(captured.value)
    assert 'untrusted-tail' not in str(captured.value)


def test_incomplete_read_does_not_extend_original_deadline(monkeypatch):
    now = [0.0]
    calls = []
    class ExpiredResponse(Response):
        def read1(self, _limit):
            now[0] = 11.0
            raise IncompleteRead(b'untrusted-tail', 100)
    def open_response(request, **kwargs):
        calls.append(request.full_url)
        return ExpiredResponse([])
    monkeypatch.setattr(catalog, 'urlopen', open_response)
    monkeypatch.setattr(catalog.time, 'sleep', lambda _: None)
    monkeypatch.setattr(catalog.time, 'monotonic', lambda: now[0])
    with pytest.raises(catalog.LiteratureCatalogError, match='bounded deadline'):
        catalog._EntrezClient(deadline_seconds=10).request('efetch', db='pmc', id='123')
    assert len(calls) == 1
