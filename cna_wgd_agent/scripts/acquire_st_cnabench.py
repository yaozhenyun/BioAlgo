"""Acquire pinned upstream sources and the complete public P6 demo, without executing them.

Uses the previously inspected TAR index but rechecks every member header against
the remote archive. Files are resumed via atomic fixed-size range transfers.
Existing historical acquisition records are never modified.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import time

import requests

from bioalgo.datasets import BENCH_COMMIT, P6_URL, RangeReader, safe_member


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def acquire_sources(root):
    destination = root / 'external' / ('ST-CNABench-' + BENCH_COMMIT)
    archive = root / 'data' / 'st_cnabench' / ('upstream-' + BENCH_COMMIT + '.tar.gz')
    archive.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://codeload.github.com/YangLabHKUST/ST-CNABench/tar.gz/{BENCH_COMMIT}'
    if not archive.exists():
        with requests.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            temporary = archive.with_suffix('.part')
            with temporary.open('wb') as out:
                for block in response.iter_content(1024**2):
                    out.write(block)
        temporary.replace(archive)
    files = []
    with tarfile.open(archive, 'r:gz') as source:
        for member in source:
            safe = safe_member(member.name)
            relative = Path(*safe.parts[1:])
            target = destination / relative
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ValueError('Upstream archive contains a nonregular member')
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as inp, target.open('wb') as out:
                shutil.copyfileobj(inp, out)
            files.append({'path': str(relative), 'bytes': member.size, 'sha256': digest(target)})
    save(archive.parent / 'upstream.json', {'url': url, 'commit': BENCH_COMMIT,
         'archive_sha256': digest(archive), 'directory': str(destination), 'files': files})
    print(json.dumps({'upstream_files': len(files), 'directory': str(destination)}), flush=True)


def acquire_p6(root, include_raw):
    if include_raw:
        raise ValueError('Raw BAM acquisition disabled by user small-data policy')
    old_root = root / 'data' / 'P6_vis_rep1'
    old = json.loads((old_root / 'acquisition.json').read_text())
    destination = root / 'data' / 'st_cnabench' / 'P6_complete'
    status_path = destination / 'acquisition.json'
    state = json.loads(status_path.read_text()) if status_path.exists() else {
        'url': P6_URL, 'benchmark_commit': BENCH_COMMIT, 'transferred_bytes': 0,
        'files': {}, 'started_at': time.time(), 'status': 'running'}
    state['status'] = 'running'
    state['scope'] = 'all regular archive members' if include_raw else 'all non-BAM archive members'
    persist = lambda: save(status_path, state)
    persist()
    reader = RangeReader(P6_URL, 100 * 1024**3, state, persist)
    members = sorted(old['members'], key=lambda m: ('/GT/' not in m['name'], m['header_offset']))
    historical = {f['path']: f for f in old['files']}
    try:
        for entry in members:
            if not entry['size'] or entry['size'] > 2 * 1024**3 or entry['name'].endswith(('.bam', '.bai')):
                continue
            name = entry['name']
            target = destination / 'raw' / Path(*safe_member(name).parts)
            previous = state['files'].get(name)
            if previous and target.exists() and target.stat().st_size == entry['size'] and digest(target) == previous['sha256']:
                continue
            header = reader.get(entry['header_offset'], 512)
            remote = tarfile.TarInfo.frombuf(header, encoding='utf-8', errors='strict')
            if remote.name != name or remote.size != entry['size'] or not remote.isfile():
                raise ValueError('Remote TAR differs from inspected index: ' + name)
            target.parent.mkdir(parents=True, exist_ok=True)
            prior_path = 'acquired/' + name
            prior = historical.get(prior_path)
            local = old_root / prior_path
            if prior and local.is_file() and digest(local) == prior['sha256']:
                shutil.copyfile(local, target)
            else:
                part = target.with_suffix(target.suffix + '.part')
                done = part.stat().st_size if part.exists() else 0
                if done > remote.size:
                    raise ValueError('Partial file larger than expected')
                if shutil.disk_usage(destination).free < remote.size - done + 1024**3:
                    raise OSError('Insufficient disk space including 1 GiB reserve')
                with part.open('ab') as out:
                    while done < remote.size:
                        block = reader.get(entry['header_offset'] + 512 + done, min(16 * 1024**2, remote.size - done))
                        out.write(block)
                        out.flush()
                        done += len(block)
                        state['current'] = {'path': name, 'bytes': done, 'expected_bytes': remote.size}
                        persist()
                part.replace(target)
            state['files'][name] = {'bytes': target.stat().st_size, 'sha256': digest(target)}
            persist()
            print(json.dumps({'acquired': name, 'bytes': target.stat().st_size}), flush=True)
        state['status'] = 'completed'
        state.pop('current', None)
        persist()
    except Exception as exc:
        state.update(status='failed', error=str(exc))
        persist()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-raw', action='store_true', help='Also acquire the 5.58 GB BAM and index')
    parser.add_argument('--p6-only', action='store_true', help='Reuse existing pinned sources and acquire only small P6 members')
    args = parser.parse_args()
    if args.include_raw:
        parser.error('--include-raw is disabled: current scope is small processed data and truth')
    root = Path(__file__).resolve().parents[1]
    if not args.p6_only:
        acquire_sources(root)
    acquire_p6(root, args.include_raw)
