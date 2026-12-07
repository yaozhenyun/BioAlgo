"""Download small official GEO packages; inventory but exclude raw FASTQs."""
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/st_cnabench/public'
MAX_ASSET_BYTES = 2 * 1024**3


def checksum(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def write(path, record):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2), encoding='utf-8')
    tmp.replace(path)


def transfer_ranges(asset, part, record, manifest):
    """Commit only complete verified range responses; final MD5 verifies the file."""
    expected = asset['bytes']
    offset = part.stat().st_size if part.exists() else 0
    if offset > expected:
        raise ValueError('Partial file exceeds official size')
    if shutil.disk_usage(DEST).free < expected - offset + 5 * 1024**3:
        raise OSError('Insufficient free space including reserve')
    with requests.Session() as session:
        while offset < expected:
            end = min(offset + 32 * 1024**2, expected) - 1
            for attempt in range(6):
                try:
                    with session.get(asset['url'], headers={'Range': f'bytes={offset}-{end}',
                                     'Accept-Encoding': 'identity'}, stream=True, timeout=(20, 90)) as response:
                        response.raise_for_status()
                        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                        if response.status_code != 206 or not match or tuple(map(int, match.groups())) != (offset, end, expected):
                            raise ValueError('Unexpected bounded range response')
                        data = bytearray()
                        for block in response.iter_content(1024**2):
                            data.extend(block)
                            if len(data) > end - offset + 1:
                                raise ValueError('Bounded transfer exceeded range')
                        if len(data) != end - offset + 1:
                            raise requests.ConnectionError('Truncated range response')
                    with part.open('ab') as out:
                        out.write(data)
                        out.flush()
                    offset = end + 1
                    record.update(downloaded_bytes=offset, expected_bytes=expected,
                                  transport='bounded 32 MiB range requests')
                    write(manifest, record)
                    break
                except requests.RequestException:
                    if attempt == 5:
                        raise
                    time.sleep(min(2 ** attempt, 16))


def download(asset):
    if asset['name'].lower().endswith(('.fastq.gz', '.fq.gz', '.bam', '.cram')):
        return {'file': asset['name'], 'status': 'excluded_raw_data'}
    if asset.get('bytes', 0) > MAX_ASSET_BYTES:
        return {'file': asset['name'], 'status': 'excluded_size_policy'}
    target = DEST / asset['cohort'] / asset['name']
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = target.with_suffix(target.suffix + '.download.json')
    record = {**asset, 'status': 'running', 'started_at': time.time()}
    if target.exists() and manifest.exists():
        old = json.loads(manifest.read_text())
        if old.get('status') == 'completed' and checksum(target, 'sha256') == old.get('sha256'):
            return {'file': asset['name'], 'status': 'verified_existing'}
        raise ValueError('Existing completed file has changed: ' + str(target))
    part = target.with_suffix(target.suffix + '.part')
    write(manifest, record)
    try:
        if asset.get('bytes') is not None:
            transfer_ranges(asset, part, record, manifest)
        for attempt in range(0 if asset.get('bytes') is not None else 3):
            offset = part.stat().st_size if part.exists() else 0
            try:
                with requests.get(asset['url'], headers={'Range': f'bytes={offset}-', 'Accept-Encoding': 'identity'},
                                  stream=True, timeout=(20, 90)) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                        if not match or int(match[1]) != offset:
                            raise ValueError('Invalid resumed range')
                        expected = int(match[3])
                    elif response.status_code == 200 and offset == 0:
                        expected = int(response.headers['Content-Length'])
                    else:
                        raise ValueError('Server cannot safely resume this download')
                    if asset.get('bytes') is not None and expected != asset['bytes']:
                        raise ValueError('Remote size differs from official inventory')
                    if expected > MAX_ASSET_BYTES:
                        raise ValueError('Remote asset exceeds small-data limit (2 GiB)')
                    if shutil.disk_usage(DEST).free < expected - offset + 5 * 1024**3:
                        raise OSError('Insufficient free space including reserve')
                    last = time.monotonic()
                    with part.open('ab') as out:
                        for block in response.iter_content(4 * 1024**2):
                            out.write(block)
                            offset += len(block)
                            if offset > expected:
                                raise ValueError('Response exceeded expected size')
                            if time.monotonic() - last > 10:
                                out.flush()
                                record.update(downloaded_bytes=offset, expected_bytes=expected)
                                write(manifest, record)
                                last = time.monotonic()
                    if offset != expected:
                        raise requests.ConnectionError('Truncated download')
                    break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        if asset.get('md5') and checksum(part, 'md5') != asset['md5']:
            raise ValueError('Official MD5 mismatch; partial file retained for inspection')
        record.update(status='completed', bytes=part.stat().st_size,
                      sha256=checksum(part, 'sha256'), completed_at=time.time())
        part.replace(target)
        write(manifest, record)
        return {'file': asset['name'], 'status': 'completed', 'bytes': record['bytes']}
    except Exception as exc:
        record.update(status='failed', error=str(exc))
        write(manifest, record)
        return {'file': asset['name'], 'status': 'failed', 'error': str(exc)}


def main():
    assets = []
    for acc in ['GSE144240', 'GSE288483']:
        base = f'https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}'
        for folder, name in [('suppl', acc + '_RAW.tar'), ('suppl', 'filelist.txt'), ('soft', acc + '_family.soft.gz')]:
            assets.append({'cohort': acc, 'name': name, 'url': f'{base}/{folder}/{name}'})
    excluded = []
    report = ROOT / 'data/st_cnabench/discovery/PRJNA768453-runs.txt'
    for row in csv.DictReader(report.open(), delimiter='\t'):
        for url, md5, size in zip(row['fastq_ftp'].split(';'), row['fastq_md5'].split(';'), row['fastq_bytes'].split(';'), strict=True):
            if not url:
                continue
            excluded.append({'cohort': 'PRJNA768453', 'name': url.rsplit('/', 1)[1],
                           'status': 'excluded_raw_data', 'reason': 'User requested small processed data only',
                           'url': 'https://' + url, 'md5': md5, 'bytes': int(size),
                           'run': row['run_accession'], 'sample': row['sample_accession'],
                           'sample_title': row['sample_title']})
    DEST.mkdir(parents=True, exist_ok=True)
    write(DEST / 'excluded_assets.json', excluded)
    write(DEST / 'planned_assets.json', assets)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(download, asset) for asset in assets]
        results = []
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            print(json.dumps(results[-1]), flush=True)
            write(DEST / 'transfer_results.json', results)
    return int(any(r['status'] == 'failed' for r in results))


if __name__ == '__main__':
    raise SystemExit(main())
