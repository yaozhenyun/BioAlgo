"""Verify and unpack downloaded GEO supplementary files; preserve raw provenance.

This produces a sample/file catalog, not invented DNA ground truth or claims of
benchmark readiness. Archive files are never executed or deserialized as code.
"""
import gzip
import json
from pathlib import Path
import shutil
import tarfile

from bioalgo.datasets import safe_member
from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]


def prepare(accession):
    base = ROOT / 'data/st_cnabench/public' / accession
    archive = base / (accession + '_RAW.tar')
    provenance = json.loads(archive.with_suffix('.tar.download.json').read_text())
    if provenance['status'] != 'completed' or file_hash(archive) != provenance['sha256']:
        raise ValueError('Archive is incomplete or modified')
    expected = {}
    for line in (base / 'filelist.txt').read_text().splitlines():
        fields = line.split('\t')
        if fields[0] == 'File':
            expected[fields[1]] = int(fields[3])
    destination = base / 'extracted'
    destination.mkdir(exist_ok=True)
    files = []
    seen = set()
    with tarfile.open(archive) as stream:
        for member in stream:
            relative = safe_member(member.name)
            if not member.isfile() or member.name in seen or member.name not in expected:
                raise ValueError('Unexpected archive member: ' + member.name)
            if member.size != expected[member.name]:
                raise ValueError('Member differs from official filelist')
            seen.add(member.name)
            target = destination / Path(*relative.parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Extraction path escaped destination')
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + '.part')
            with stream.extractfile(member) as inp, temporary.open('wb') as out:
                shutil.copyfileobj(inp, out)
            temporary.replace(target)
            files.append({'name': member.name, 'bytes': member.size, 'sha256': file_hash(target)})
    if seen != set(expected):
        raise ValueError('Archive does not contain all files in official filelist')
    samples, current = [], None
    soft = base / (accession + '_family.soft.gz')
    soft_record = json.loads(soft.with_suffix(soft.suffix + '.download.json').read_text())
    if soft_record['status'] != 'completed' or file_hash(soft) != soft_record['sha256']:
        raise ValueError('SOFT metadata is incomplete or modified')
    with gzip.open(soft, 'rt') as stream:
        for line in stream:
            if line.startswith('^SAMPLE = '):
                current = {'accession': line.strip().split(' = ', 1)[1], 'metadata': {}}
                samples.append(current)
            elif current is not None and line.startswith('!Sample_') and ' = ' in line:
                key, value = line.strip().split(' = ', 1)
                current['metadata'].setdefault(key.removeprefix('!Sample_'), []).append(value)
    for sample in samples:
        sample['local_files'] = [f['name'] for f in files if f['name'].startswith(sample['accession'] + '_')]
    record = {'accession': accession, 'status': 'sources_prepared',
              'archive_sha256': provenance['sha256'], 'files': files, 'samples': samples,
              'truth_status': 'Not inferred from expression or file existence; paired truth must be acquired and validated separately'}
    write_json(base / 'sample_catalog.json', record)
    print(json.dumps({'accession': accession, 'files': len(files), 'samples': len(samples)}))


if __name__ == '__main__':
    for accession in ['GSE144240', 'GSE288483']:
        prepare(accession)
