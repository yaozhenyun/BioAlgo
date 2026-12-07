"""Inspect official processed-data portals and high-resolution raw asset sizes."""
import concurrent.futures
import json
from pathlib import Path
import re
from urllib.parse import urljoin

import requests

from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/st_cnabench/discovery/portals'


def fetch(item):
    name, url = item
    record = {'id': name, 'url': url}
    try:
        response = requests.get(url, timeout=(15, 45))
        path = OUT / (name + '.txt')
        path.write_bytes(response.content)
        record.update(http_status=response.status_code, final_url=response.url,
                      sha256=file_hash(path), bytes=len(response.content), path=str(path.relative_to(ROOT)))
    except requests.RequestException as exc:
        record['error'] = str(exc)
    return record


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = (OUT.parent / 'HRA011129-download.txt').read_text()
    ids = sorted(set(re.findall(r'href="(HRR\d+/)"', index)))
    work = [(name.rstrip('/'), urljoin('https://download.cncb.ac.cn/gsa-human/HRA011129/', name)) for name in ids]
    work += [('spatch', 'http://spatch.pku-genomics.org/'),
             ('scp-api-docs', 'https://singlecell.broadinstitute.org/single_cell/api/v1'),
             ('scp-openapi', 'https://singlecell.broadinstitute.org/single_cell/api/v1/api_docs'),
             ('biad1900', 'https://www.ebi.ac.uk/biostudies/api/v1/studies/S-BIAD1900')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch, work))
    write_json(OUT / 'inventory.json', {'results': results, 'HRA011129_run_directories': len(ids)})
    assets = []
    for item in results:
        if not item['id'].startswith('HRR') or item.get('http_status') != 200:
            continue
        content = (ROOT / item['path']).read_text()
        for name, size in re.findall(r'<a href="([^"/]+)">[^<]+</a>\s+\d{2}-\w{3}-\d{4}\s+\d{2}:\d{2}\s+(\d+)', content):
            assets.append({'run': item['id'], 'url': urljoin(item['url'], name), 'name': name,
                           'bytes': int(size), 'paper_sample_match': 'not yet verified'})
    write_json(OUT / 'HRA011129_assets.json', {'assets': assets, 'total_bytes': sum(x['bytes'] for x in assets),
               'scope': 'Entire source-study directory; select benchmark-paper samples only after provenance matching'})
    print(json.dumps({'sources_checked': len(results), 'run_directories': len(ids),
                      'http_200': sum(x.get('http_status') == 200 for x in results)}))


if __name__ == '__main__':
    main()
