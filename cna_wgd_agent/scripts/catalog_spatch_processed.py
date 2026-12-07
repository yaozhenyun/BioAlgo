"""Save the official SPATCH download table; no dataset files are fetched."""
import json
from pathlib import Path

import requests

from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/st_cnabench/discovery/portals'


def main():
    for category in ('spatial', 'pairedRna'):
        url = f'https://spatch.pku-genomics.org/spatch/download/{category}/pageInfo'
        records = []
        for page in range(1, 101):
            response = requests.post(url, data={'page': page, 'limit': 20}, timeout=(15, 45))
            response.raise_for_status()
            payload = response.json()
            if payload.get('status') != 600200:
                raise ValueError(f'Official portal rejected metadata request: {category}')
            data = payload['data']
            records.extend(data['records'])
            if len(records) >= data['total']:
                break
            if not data['records']:
                raise ValueError('Empty page before advertised total')
        else:
            raise ValueError('Metadata pagination limit reached')
        write_json(OUT / f'spatch-{category}-catalog.json',
                   {'source': url, 'total': data['total'], 'records': records})
        print(json.dumps({'category': category, 'records': len(records)}), flush=True)


if __name__ == '__main__':
    main()
