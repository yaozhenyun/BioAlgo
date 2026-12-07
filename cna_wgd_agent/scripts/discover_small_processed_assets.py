"""Inspect documented public metadata endpoints without downloading raw data."""
import concurrent.futures
import json
import re
from urllib.parse import urljoin

from discover_processed_portals import OUT, fetch
from bioalgo.util import write_json


def main():
    html = (OUT / 'spatch.txt').read_text()
    scripts = re.findall(r'<script\b[^>]*\bsrc=[\"\']?([^\s\"\'>]+)', html)
    jobs = [('scp1278-file-info', 'https://singlecell.broadinstitute.org/single_cell/api/v1/studies/SCP1278/file_info')]
    for index, src in enumerate(scripts):
        if src.startswith('./static/') and ('app.' in src or 'config.js' in src or 'manifest.' in src):
            jobs.append((f'spatch-script-{index}', urljoin('http://spatch.pku-genomics.org/', src)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(fetch, jobs))
    manifest = OUT / 'spatch-script-2.txt'
    if manifest.exists():
        match = re.search(r'3:"([a-f0-9]+)"', manifest.read_text())
        if match:
            results.append(fetch(('spatch-download-page',
                f'http://spatch.pku-genomics.org/static/js/3.{match[1]}.js')))
    write_json(OUT / 'small-processed-discovery.json', {'results': results})
    for item in results:
        print(json.dumps(item), flush=True)


if __name__ == '__main__':
    main()
