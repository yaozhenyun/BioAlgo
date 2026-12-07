"""Download bounded publisher-listed supplement/source-data files with hashes."""
import json
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse
import zipfile

import requests

from bioalgo.util import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
DISCOVERY = ROOT / 'data/st_cnabench/discovery/paper-assets/inspection.json'
OUT = ROOT / 'data/st_cnabench/paper_assets'
LIMIT = 256 * 1024**2


def main():
    discovery = json.loads(DISCOVERY.read_text())
    urls = [u for u in discovery['supplementary_links'] if '41467_2026_77500_MOESM' in u]
    if len(urls) != 4:
        raise ValueError('Exactly four observed publisher assets expected')
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for url in urls:
        parsed = urlparse(url)
        if parsed.scheme != 'https' or parsed.hostname != 'media.springernature.com':
            raise ValueError('Unexpected supplementary host')
        name = PurePosixPath(parsed.path).name
        path = OUT / name
        receipt = path.with_suffix(path.suffix + '.source.json')
        if path.exists():
            saved = json.loads(receipt.read_text())
            if sha256(path) != saved['sha256'] or saved['source_url'] != url:
                raise ValueError('Existing publisher asset changed')
            records.append(saved)
            continue
        print(json.dumps({'status': 'requesting', 'asset': name}), flush=True)
        record = {'asset': name, 'source_url': url, 'publisher_page': discovery['publisher_url'],
                  'discovery_sha256': sha256(DISCOVERY), 'download_limit_bytes': LIMIT}
        try:
            with requests.get(url, stream=True, timeout=(15, 45)) as response:
                response.raise_for_status()
                declared = response.headers.get('Content-Length')
                if declared and int(declared) > LIMIT:
                    record.update(status='excluded_size', declared_bytes=int(declared))
                    records.append(record)
                    continue
                part = path.with_suffix(path.suffix + '.part')
                if part.exists():
                    raise ValueError('Inspect prior partial download before retrying')
                count = 0
                with part.open('xb') as stream:
                    for chunk in response.iter_content(256 * 1024):
                        count += len(chunk)
                        if count > LIMIT:
                            raise ValueError('Bounded asset download limit exceeded')
                        stream.write(chunk)
                if declared and count != int(declared):
                    raise ValueError('Truncated publisher download')
                if path.suffix == '.pdf':
                    with part.open('rb') as stream:
                        if not stream.read(5) == b'%PDF-':
                            raise ValueError('Expected PDF content')
                else:
                    with zipfile.ZipFile(part) as archive:
                        members = archive.infolist()
                        if sum(m.file_size for m in members) > 1024**3:
                            raise ValueError('Source ZIP expands beyond inspection budget')
                        for member in members:
                            rel = PurePosixPath(member.filename)
                            if rel.is_absolute() or '..' in rel.parts or '\\' in member.filename:
                                raise ValueError('Unsafe ZIP member path')
                        if archive.testzip() is not None:
                            raise ValueError('Source ZIP CRC mismatch')
                        record['members'] = [{'name': m.filename, 'bytes': m.file_size, 'compressed_bytes': m.compress_size} for m in members]
                part.replace(path)
                record.update(status='verified', bytes=count, sha256=sha256(path))
                write_json(receipt, record)
        except (requests.RequestException, ValueError, zipfile.BadZipFile) as exc:
            record.update(status='blocked', error_type=type(exc).__name__, reason=str(exc)[:300])
        records.append(record)
        write_json(OUT / 'catalog.json', {'status': 'partial', 'assets': records})
        print(json.dumps({k: v for k, v in record.items() if k != 'members'}), flush=True)
    write_json(OUT / 'catalog.json', {'status': 'complete' if all(r['status'] == 'verified' for r in records) else 'partial', 'assets': records})


if __name__ == '__main__':
    main()
