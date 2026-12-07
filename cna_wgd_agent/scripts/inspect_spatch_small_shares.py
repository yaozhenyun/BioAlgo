"""Resolve public SPATCH COAD share metadata using the site's own public flow."""
import json
from pathlib import Path

import requests

from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/st_cnabench/discovery/portals'
API = 'https://bj21400.api.aliyunfile.com/v2/'


def public_items(session, share):
    response = session.post(API + 'share_link/get_share_token',
                            json={'share_id': share, 'ignoreError': True}, timeout=(15, 45))
    response.raise_for_status()
    token = response.json()['share_token']
    response = session.post(API + 'file/list',
        headers={'x-share-token': token},
        json={'share_id': share, 'parent_file_id': 'root', 'limit': 100, 'marker': ''},
        timeout=(15, 45))
    response.raise_for_status()
    result = response.json()
    if result.get('next_marker'):
        raise ValueError('Unexpected paginated share; inspect before downloading')
    return result['items']


def main():
    candidates = []
    for category, field in [('spatial', 'transcriptome'), ('pairedRna', 'expressionMatrix')]:
        catalog = json.loads((OUT / f'spatch-{category}-catalog.json').read_text())
        for record in catalog['records']:
            if record['cancer'] == 'COAD' and record.get(field):
                candidates.append({'category': category, 'platform': record.get('platform', 'scRNA-seq'),
                                   'share_id': record[field], 'advertised_size': record.get(field + 'Size')})
    with requests.Session() as session:
        for candidate in candidates:
            try:
                items = public_items(session, candidate['share_id'])
                candidate['files'] = [{k: item[k] for k in ('name', 'size', 'type', 'content_hash', 'content_hash_name') if k in item} for item in items]
                candidate['status'] = 'metadata_resolved'
            except (requests.RequestException, KeyError, ValueError) as exc:
                candidate.update(status='unavailable', error=str(exc))
            print(json.dumps(candidate), flush=True)
    write_json(OUT / 'spatch-coad-share-inventory.json', {'candidates': candidates,
        'scope': 'COAD source-study candidates; exact benchmark sample correspondence still to verify'})


if __name__ == '__main__':
    main()
