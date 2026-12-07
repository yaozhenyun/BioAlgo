"""Prepare verified SPATCH H5AD sources and audit metadata without assigning truth."""
import json
from pathlib import Path
import shutil
import zipfile

import anndata as ad

from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/public/SPATCH_COAD'


def main():
    catalog = json.loads((BASE / 'verified_catalog.json').read_text())
    summaries = []
    for entry in catalog['datasets']:
        folder = BASE / entry['share_id']
        if entry['category'] == 'spatial':
            source = folder / 'transcriptome.zip'
            if file_hash(source) != entry['sha256']:
                raise ValueError('Source archive changed')
            target = folder / 'prepared' / 'adata.h5ad'
            receipt = target.with_suffix('.source.json')
            if target.exists():
                saved = json.loads(receipt.read_text())
                if saved['archive_sha256'] != entry['sha256'] or file_hash(target) != saved['sha256']:
                    raise ValueError('Prepared source changed')
            else:
                with zipfile.ZipFile(source) as archive:
                    members = [member for member in archive.infolist() if not member.is_dir()]
                    if len(members) != 1 or members[0].filename != 'transcriptome/adata.h5ad':
                        raise ValueError('Unexpected archive layout')
                    if members[0].file_size > 4 * 1024**3:
                        raise ValueError('Expanded file exceeds source preparation limit')
                    if shutil.disk_usage(BASE).free < members[0].file_size + 5 * 1024**3:
                        raise OSError('Insufficient space for prepared source')
                    target.parent.mkdir(exist_ok=True)
                    part = target.with_suffix('.part')
                    with archive.open(members[0]) as inp, part.open('wb') as out:
                        shutil.copyfileobj(inp, out, length=1024**2)
                    if part.stat().st_size != members[0].file_size:
                        raise ValueError('Incomplete extraction')
                    digest = file_hash(part)
                    part.replace(target)
                    write_json(receipt, {'archive_sha256': entry['sha256'], 'sha256': digest,
                                        'member': members[0].filename})
        else:
            target = folder / 'adata.h5ad'
            if file_hash(target) != entry['sha256']:
                raise ValueError('Reference matrix changed')
        data = ad.read_h5ad(target, backed='r')
        try:
            summary = {'platform': entry['platform'], 'share_id': entry['share_id'],
                       'path': str(target.relative_to(ROOT)), 'shape': list(data.shape),
                       'obs_columns': list(data.obs.columns), 'var_columns': list(data.var.columns),
                       'obsm': {k: list(data.obsm[k].shape) for k in data.obsm},
                       'layers': list(data.layers.keys()), 'uns_keys': list(data.uns.keys()),
                       'unique_observation_ids': bool(data.obs_names.is_unique),
                       'unique_gene_ids': bool(data.var_names.is_unique),
                       'gene_examples': data.var_names[:5].tolist(),
                       'sample_metadata': {},
                       'truth_status': entry['truth_status']}
            for col in data.obs.columns:
                if any(word in col.lower() for word in ('sample', 'patient', 'tissue', 'batch', 'annotation', 'celltype', 'cell_type')):
                    counts = data.obs[col].astype(str).value_counts()
                    if len(counts) <= 100:
                        summary['sample_metadata'][col] = {str(k): int(v) for k, v in counts.items()}
            summaries.append(summary)
            print(json.dumps({'platform': entry['platform'], 'shape': summary['shape'],
                              'obs_columns': summary['obs_columns'], 'layers': summary['layers']}), flush=True)
        finally:
            data.file.close()
    write_json(BASE / 'prepared_catalog.json', {'datasets': summaries,
        'scope': 'Source matrices only; not yet standardized bioalgo bundles or scored truth'})


if __name__ == '__main__':
    main()
