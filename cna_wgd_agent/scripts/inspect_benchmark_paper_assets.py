"""Inspect publisher-listed small supplementary assets without fetching raw data."""
import hashlib
import json
from pathlib import Path
from urllib.parse import urljoin
from html.parser import HTMLParser

import requests
from pypdf import PdfReader

from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/st_cnabench/discovery/paper-assets'
URL = 'https://www.nature.com/articles/s41467-026-77500-5'


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if fields.get('href'):
            self.links.add(urljoin(URL, fields['href']))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = ROOT / 'sources/papers/s41467-026-77500-5_reference.pdf'
    pdf_links = set()
    for page in PdfReader(pdf).pages:
        for ref in page.get('/Annots', []):
            annotation = ref.get_object()
            action = annotation.get('/A', {})
            if action.get('/URI'):
                pdf_links.add(str(action['/URI']))
    record = {'publisher_url': URL, 'pdf_links': sorted(pdf_links)}
    try:
        with requests.get(URL, stream=True, timeout=(15, 30)) as response:
            record['http_status'] = response.status_code
            response.raise_for_status()
            content = bytearray()
            for chunk in response.iter_content(64 * 1024):
                content.extend(chunk)
                if len(content) > 8 * 1024**2:
                    raise ValueError('Publisher HTML exceeds bounded metadata limit')
            path = OUT / 'publisher.html'
            path.write_bytes(content)
            parsed = Links()
            parsed.feed(content.decode('utf-8', errors='replace'))
            record.update(html_bytes=len(content), html_sha256=hashlib.sha256(content).hexdigest(),
                supplementary_links=sorted(u for u in parsed.links if 'MOESM' in u or 'supp' in u.lower() or 'source-data' in u.lower()),
                status='inspected')
    except (requests.RequestException, ValueError) as exc:
        record.update(status='publisher_unavailable', error_type=type(exc).__name__)
    write_json(OUT / 'inspection.json', record)
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
