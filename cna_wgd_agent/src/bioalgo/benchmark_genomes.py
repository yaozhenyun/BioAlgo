"""Explicit reference extension for mm10; pinned upstream hg38 remains unchanged."""
import importlib
from pathlib import Path

import pandas as pd

from .util import read_json, sha256

MM10_SHA = '55463d59f400b2c8260d100f4b521800ee773fa9711fe3f6dad9c7887db2574f'
MM10_URL = 'https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.chrom.sizes'


def reference_bins(root, genome_build, bin_size=100000):
    if type(bin_size) is not int or bin_size <= 0:
        raise ValueError('Positive integer bin size required')
    if genome_build == 'GRCh38':
        generate = importlib.import_module('st_cnabench.evaluate.utils.genomics').generate_ref_bins
        return generate(bin_size=bin_size), {'genome_build': genome_build, 'implementation': 'pinned upstream hg38 reference'}
    if genome_build != 'GRCm38':
        raise ValueError('Unsupported genome; expected GRCh38 or GRCm38')
    base = Path(root) / 'data/st_cnabench/references/mm10_ucsc'
    path, receipt_path = base / 'mm10.chrom.sizes', base / 'receipt.json'
    receipt = read_json(receipt_path)
    if (sha256(path) != MM10_SHA or receipt.get('sha256') != MM10_SHA or receipt.get('status') != 'verified'
            or receipt.get('source_url') != MM10_URL or receipt.get('genome_build') != 'GRCm38'):
        raise ValueError('Verified pinned UCSC mm10 chromosome-size reference required')
    table = pd.read_csv(path, sep='\t', header=None, names=['Chromosome', 'Size'])
    if table.Chromosome.duplicated().any():
        raise ValueError('Duplicate reference chromosome')
    sizes = table.set_index('Chromosome').Size.to_dict()
    canonical = [str(c) for c in range(1, 20)] + ['X', 'Y']
    rows = []
    for chromosome in canonical:
        length = int(sizes['chr' + chromosome])
        for start in range(0, length, bin_size):
            rows.append((chromosome, start, min(start + bin_size, length), f'chr{chromosome}_{start // bin_size}'))
    bins = pd.DataFrame(rows, columns=['Chromosome', 'Start', 'End', 'BinID'])
    return bins, {'genome_build': 'GRCm38', 'assembly_alias': 'mm10', 'source_url': MM10_URL,
        'reference_sha256': MM10_SHA, 'receipt_sha256': sha256(receipt_path),
        'chromosomes': canonical, 'excluded_contigs': 'Mitochondrial, random and unplaced contigs',
        'implementation': 'Bioalgo explicit mm10 reference extension; zero-based half-open bins, final bin clipped to chromosome size'}


def align_clones_to_reference(frames, bins):
    """Pinned mean-overlap/intersection semantics with an explicit supplied genome."""
    native = importlib.import_module('st_cnabench.evaluate.utils.binning')
    profiles = {}
    for method, frame in frames.items():
        for clone, group in frame.groupby('Clone_ID', sort=False):
            profiles[(method, clone)] = native.map_to_bin(group[['Chromosome', 'Start', 'End', 'CN_Score']].rename(
                columns={'CN_Score': 'Value'}), bins, method='mean')
    shared = native.intersect_bins(profiles)
    result = {}
    for method in frames:
        pieces = []
        for (model, clone), series in shared.items():
            if model == method:
                values = series.rename('CN_Score').rename_axis('BinID').reset_index()
                frame = bins.merge(values, on='BinID', how='inner', validate='one_to_one')
                frame['Clone_ID'] = clone
                pieces.append(frame[['BinID', 'Clone_ID', 'Chromosome', 'Start', 'End', 'CN_Score']])
        if not pieces:
            raise ValueError('No aligned clones for method')
        result[method] = pd.concat(pieces, ignore_index=True)
    return result
