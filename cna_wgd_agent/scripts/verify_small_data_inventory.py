"""Recheck acquired source bytes against receipts; no download or truth inference."""
import json
from pathlib import Path

from bioalgo.util import read_json, sha256, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root / 'runs/benchmark-readiness-20260924/small_data_inventory.json'
    if destination.exists():
        raise FileExistsError('Fresh verification receipt required')
    checked, catalogs, groups = {}, {}, {}

    def load(relative):
        path = root / relative
        catalogs[relative] = sha256(path)
        return read_json(path)

    def verify(path, digest, size=None):
        path = Path(path).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Source path outside project: ' + str(path))
        actual = sha256(path)
        length = path.stat().st_size
        if actual != digest or (size is not None and size != length):
            raise ValueError('Acquired source changed: ' + str(path))
        checked[str(path.relative_to(root))] = {'sha256': actual, 'bytes': length}

    for accession in ('GSE144240', 'GSE288483'):
        folder = root / 'data/st_cnabench/public' / accession
        catalog = load(f'data/st_cnabench/public/{accession}/sample_catalog.json')
        verify(folder / (accession + '_RAW.tar'), catalog['archive_sha256'])
        for item in catalog['files']:
            verify(folder / 'extracted' / item['name'], item['sha256'], item['bytes'])
        groups[accession] = {'source_files': len(catalog['files']), 'archive_verified': True}
        print(json.dumps({accession: groups[accession]}), flush=True)

    spatch = load('data/st_cnabench/public/SPATCH_COAD/verified_catalog.json')
    for item in spatch['datasets']:
        path = root / 'data/st_cnabench/public/SPATCH_COAD' / item['share_id']
        path /= 'transcriptome.zip' if item['category'] == 'spatial' else 'adata.h5ad'
        verify(path, item['sha256'], item['bytes'])
        print(json.dumps({'SPATCH': item['platform'], 'verified_bytes': item['bytes']}), flush=True)
    groups['SPATCH'] = {'source_files': len(spatch['datasets'])}

    p6 = load('data/st_cnabench/P6_small_complete_20260924/acquisition.json')
    for name, item in p6['files'].items():
        verify(root / 'data/st_cnabench/P6_small_complete_20260924/raw' / name, item['sha256'], item['bytes'])
    groups['P6'] = {'source_files': len(p6['files']), 'scope': p6['scope']}

    paired = load('data/st_cnabench/paired_spatial_original/acquisition.json')
    folder = root / 'data/st_cnabench/paired_spatial_original'
    verify(folder / (paired['commit'] + '.tar.gz'), paired['archive_sha256'])
    for item in paired['files']:
        verify(folder / 'source' / item['path'], item['sha256'], item['bytes'])
    groups['paired_spatial_original'] = {'source_files': len(paired['files']), 'commit': paired['commit'],
                                        'scope': 'Original analysis repository, processed coordinates/labels; not unavailable RNA matrix'}

    publisher = load('data/st_cnabench/paper_assets/current_acquisition_20260924.json')
    for item in publisher['assets']:
        verify(root / item['path'], item['sha256'], item['bytes'])
    tables = load('data/st_cnabench/paper_assets/source_tables/catalog.json')
    for item in tables['files']:
        verify(root / 'data/st_cnabench/paper_assets/source_tables' / item['file'], item['sha256'], item['bytes'])
    groups['publisher'] = {'attachments': len(publisher['assets']), 'source_tables': len(tables['files'])}

    native = load('data/st_cnabench/upstream.json')
    folder = root / 'external' / ('ST-CNABench-' + native['commit'])
    for item in native['files']:
        verify(folder / item['path'], item['sha256'], item['bytes'])
    groups['upstream'] = {'files': len(native['files']), 'commit': native['commit']}
    result = {'status': 'verified', 'groups': groups, 'catalog_sha256': catalogs,
              'verified_files': len(checked), 'verified_bytes': sum(r['bytes'] for r in checked.values()),
              'files': checked, 'downloads': 0, 'model_api_calls': 0,
              'scope': 'Current acquired small-source inventory, checked against acquisition receipts. Does not certify unavailable inputs or validate biological truth from file existence.',
              'exclusions': ['Large raw archives excluded by user (HRA011129, paired FASTQs, P6 BAM/BAI).',
                             'Controlled-access cohorts and unavailable CRC processed RNA are not marked acquired.',
                             'Prepared canonical count views and inference outputs have their separate verification/run receipts.']}
    write_json(destination, result)
    print(json.dumps({k: v for k, v in result.items() if k not in {'files', 'catalog_sha256'}}, indent=2), flush=True)


if __name__ == '__main__':
    main()
