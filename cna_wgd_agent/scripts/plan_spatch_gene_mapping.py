"""Freeze unambiguous autosomal feature mappings without loading expression."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from bioalgo.datasets import BENCH_COMMIT
from bioalgo.real_benchmark import file_hash
from bioalgo.util import write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/st_cnabench/public/SPATCH_COAD'
OUT = ROOT / 'data/st_cnabench/aggregated/SPATCH_COAD/gene_mapping'
PANEL = {'CosMx 6K', 'Xenium 5K', 'Visium HD FFPE', 'Stereo-seq v1.3', 'scRNA-seq'}


def annotation_maps(path):
    identifiers, symbols = defaultdict(set), defaultdict(set)
    with path.open() as stream:
        for row in csv.reader(stream, delimiter='\t'):
            if len(row) < 5 or row[0] not in {str(i) for i in range(1, 23)}:
                continue
            value = (row[4], row[0], int(row[1]) - 1, int(row[2]))
            if value[2] < 0 or value[3] <= value[2]:
                continue
            identifiers[row[4]].add(value)
            symbols[row[3]].add(value)
    return identifiers, symbols


def map_features(var, identifiers, symbols):
    rows = []
    for i, (name, metadata) in enumerate(var.iterrows()):
        name = str(name)
        declared = str(metadata.get('gene_ids', name))
        # A declared Ensembl identifier is authoritative; do not silently replace
        # an unknown ID with a similarly named gene. Symbols use exact matches.
        is_ensembl = re.fullmatch(r'ENSG\d+(?:\.\d+)?', declared) is not None
        key = declared.split('.')[0] if is_ensembl else name
        matches = (identifiers if is_ensembl else symbols).get(key, set())
        reason = 'unmapped_or_non_autosomal' if not matches else 'ambiguous_annotation' if len(matches) > 1 else 'included'
        if 'feature_types' in metadata and metadata['feature_types'] != 'Gene Expression':
            reason = 'non_gene_expression'
        gene = next(iter(matches)) if reason == 'included' else ('', '', -1, -1)
        rows.append({'source_index': i, 'source_feature': name, 'mapping_key': key,
                     'mapping_kind': 'ensembl' if is_ensembl else 'exact_symbol', 'status': reason,
                     'gene_id': gene[0], 'chromosome': gene[1], 'start': gene[2], 'end': gene[3]})
    counts = Counter(row['gene_id'] for row in rows if row['status'] == 'included')
    for row in rows:
        if row['status'] == 'included' and counts[row['gene_id']] > 1:
            row['status'] = 'duplicate_target_gene'
    selected = sorted((r for r in rows if r['status'] == 'included'),
                      key=lambda r: (int(r['chromosome']), r['start'], r['gene_id']))
    return rows, selected


def main():
    annotation = ROOT / 'external' / ('ST-CNABench-' + BENCH_COMMIT) / 'refs/hg38_genome_info/hg38_genes_annot.txt'
    upstream = json.loads((ROOT / 'data/st_cnabench/upstream.json').read_text())
    digest = next(r['sha256'] for r in upstream['files'] if r['path'] == 'refs/hg38_genome_info/hg38_genes_annot.txt')
    if file_hash(annotation) != digest:
        raise ValueError('Pinned annotation changed')
    identifiers, symbols = annotation_maps(annotation)
    entries = json.loads((BASE / 'prepared_catalog.json').read_text())['datasets']
    entries = [e for e in entries if e['platform'] in PANEL]
    if {e['platform'] for e in entries} != PANEL or len(entries) != len(PANEL):
        raise ValueError('Exactly four spatial platforms plus paired scRNA required')
    OUT.mkdir(parents=True, exist_ok=True)
    records, gene_sets = [], {}
    for entry in entries:
        path = ROOT / entry['path']
        receipt = path.with_suffix('.source.json') if entry['platform'] != 'scRNA-seq' else path.with_suffix('.h5ad.download.json')
        expected = json.loads(receipt.read_text())['sha256']
        if file_hash(path) != expected:
            raise ValueError('Source H5AD changed')
        data = ad.read_h5ad(path, backed='r')
        try:
            rows, selected = map_features(data.var, identifiers, symbols)
        finally:
            data.file.close()
        if not selected:
            raise ValueError('No unambiguous autosomal features')
        dest = OUT / entry['share_id']
        dest.mkdir(exist_ok=True)
        arrays = dict(source_indices=np.array([r['source_index'] for r in selected]),
            gene_ids=np.array([r['gene_id'] for r in selected]), chromosomes=np.array([r['chromosome'] for r in selected]),
            starts=np.array([r['start'] for r in selected]), ends=np.array([r['end'] for r in selected]))
        audit_text = pd.DataFrame(rows).to_csv(sep='\t', index=False)
        mapping_path, audit_path = dest / 'mapping.npz', dest / 'feature_audit.tsv'
        if mapping_path.exists() or audit_path.exists():
            if not mapping_path.exists() or not audit_path.exists() or audit_path.read_text() != audit_text:
                raise ValueError('Incomplete or changed prior feature audit')
            with np.load(mapping_path, allow_pickle=False) as old:
                if set(old.files) != set(arrays) or any(not np.array_equal(old[k], v) for k, v in arrays.items()):
                    raise ValueError('Prior feature mapping changed')
        else:
            audit_path.write_text(audit_text)
            np.savez_compressed(mapping_path, **arrays)
        gene_sets[entry['platform']] = {r['gene_id'] for r in selected}
        record = {'platform': entry['platform'], 'share_id': entry['share_id'], 'source_path': entry['path'],
            'source_sha256': expected, 'n_source_features': len(rows), 'n_mapped_genes': len(selected),
            'feature_status_counts': dict(Counter(r['status'] for r in rows)),
            'mapping': str((dest / 'mapping.npz').relative_to(ROOT)), 'mapping_sha256': file_hash(dest / 'mapping.npz'),
            'audit_sha256': file_hash(dest / 'feature_audit.tsv')}
        records.append(record)
        print(json.dumps(record), flush=True)
    write_json(OUT / 'catalog.json', {'status': 'mapping_verified', 'datasets': records,
        'annotation_sha256': digest, 'annotation_commit': BENCH_COMMIT, 'genome_build': 'GRCh38',
        'interval_convention': '0-based-half-open',
        'n_common_genes_all_five': len(set.intersection(*gene_sets.values())),
        'paired_scrna_common_genes': {k: len(v & gene_sets['scRNA-seq']) for k, v in gene_sets.items() if k != 'scRNA-seq'},
        'scope': 'Feature mapping only; expression not filtered or imputed; scRNA remains an RNA proxy, not DNA truth',
        'annotation_limitation': 'Pinned upstream gene annotation release unspecified; starts interpreted as 1-based then converted'})


if __name__ == '__main__':
    main()
