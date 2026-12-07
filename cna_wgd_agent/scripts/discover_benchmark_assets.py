"""Persist public repository metadata for every paper cohort; no access bypasses."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time

import requests

from bioalgo.datasets import COHORTS


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/st_cnabench/discovery'


def retrieve(item):
    name, url = item
    record = {'id': name, 'url': url, 'checked_at': time.time()}
    try:
        response = requests.get(url, timeout=(12, 40))
        record.update(http_status=response.status_code, final_url=response.url,
                      bytes=len(response.content), content_type=response.headers.get('Content-Type'))
        path = OUT / (name + '.txt')
        path.write_bytes(response.content)
        record.update(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(response.content).hexdigest())
        record['status'] = 'retrieved' if response.ok else 'http_error'
    except requests.RequestException as exc:
        record.update(status='network_error', error=str(exc))
    return record


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    queries = []
    for accession in ['GSE144240', 'GSE288483']:
        base = f'https://ftp.ncbi.nlm.nih.gov/geo/series/{accession[:-3]}nnn/{accession}'
        queries.extend([(accession + '-supplementary', base + '/suppl/'),
                        (accession + '-family', base + '/soft/')])
    queries.append(('PRJNA768453-runs', 'https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJNA768453&result=read_run&fields=run_accession,sample_accession,sample_title,fastq_ftp,fastq_md5,fastq_bytes&format=tsv'))
    for accession in ['HRA000437', 'HRA011129']:
        queries.append((accession, 'https://ngdc.cncb.ac.cn/gsa-human/browse/' + accession))
    for accession in ['EGAS00001006124', 'EGAD00001008781', 'EGAD00001008029']:
        kind = 'studies' if accession.startswith('EGAS') else 'datasets'
        queries.append((accession, f'https://ega-archive.org/{kind}/{accession}'))
    queries.extend([
        ('HRA011129-download', 'https://download.cncb.ac.cn/gsa-human/HRA011129/'),
        ('SCP1278-processed', 'https://singlecell.broadinstitute.org/single_cell/study/SCP1278'),
        ('high-resolution-original-paper', 'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12534522/fullTextXML'),
        ('paired-spatial-original-paper', 'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9301586/fullTextXML'),
        ('benchmark-zenodo', 'https://zenodo.org/api/records/21263938'),
    ])
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(retrieve, queries))
    result = {'cohorts': COHORTS, 'source_checks': records,
              'scope': 'Metadata discovery only; retrieved metadata does not prove data or truth acquired',
              'paper_doi': '10.1038/s41467-026-77500-5'}
    (OUT / 'inventory.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
