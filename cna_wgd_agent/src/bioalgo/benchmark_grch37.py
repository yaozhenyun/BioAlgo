"""Explicit, provenance-bound GRCh37 extension; never relabel hg19 as hg38."""
import gzip
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from .util import read_json, sha256

REFERENCE_URLS = {
    'hg19.chrom.sizes': 'https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.chrom.sizes',
    'cytoBand.txt.gz': 'https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/cytoBand.txt.gz',
}
REFERENCE_HASHES = {
    'hg19.chrom.sizes': 'b404927655a4aada254ea94ad4da0c8901ed0737e67a0dcabedf673354b1f505',
    'cytoBand.txt.gz': 'f9b82309b2bca1eb9d91a5cb2c6aa0528351158e6e20b51d82cca36d01735cba',
}
CANONICAL = [str(c) for c in range(1, 23)] + ['X', 'Y']


def reference_evidence(root):
    base = Path(root) / 'data/st_cnabench/references/hg19_ucsc'
    receipt_path = base / 'acquisition.json'
    receipt = read_json(receipt_path)
    if receipt.get('status') != 'verified' or receipt.get('genome_build') != 'GRCh37':
        raise ValueError('Verified UCSC hg19 reference receipt required')
    rows = receipt.get('files', [])
    if len(rows) != 2 or {row.get('name') for row in rows} != set(REFERENCE_URLS):
        raise ValueError('Exact hg19 chromosome-size and cytoband references required')
    evidence = {str(receipt_path.resolve()): sha256(receipt_path)}
    for row in rows:
        path = base / row['name']
        if (row.get('source_url') != REFERENCE_URLS[row['name']] or sha256(path) != row.get('sha256')
                or row['sha256'] != REFERENCE_HASHES[row['name']]):
            raise ValueError('GRCh37 reference hash or source mismatch')
        evidence[str(path.resolve())] = row['sha256']
    return evidence


def chromosome_info(root):
    evidence = reference_evidence(root)
    base = Path(root) / 'data/st_cnabench/references/hg19_ucsc'
    sizes = pd.read_csv(base / 'hg19.chrom.sizes', sep='\t', header=None, names=['chromosome', 'length'])
    if sizes.chromosome.duplicated().any():
        raise ValueError('Duplicate GRCh37 reference chromosome')
    lengths = sizes.set_index('chromosome').length.to_dict()
    with gzip.open(base / 'cytoBand.txt.gz', 'rt') as stream:
        bands = pd.read_csv(stream, sep='\t', header=None, names=['chromosome', 'start', 'end', 'band', 'stain'])
    result = {}
    for chromosome in CANONICAL:
        length = int(lengths['chr' + chromosome])
        centromere = bands[(bands.chromosome == 'chr' + chromosome) & (bands.stain == 'acen')]
        if len(centromere) != 2 or length <= 0:
            raise ValueError('Two GRCh37 centromeric cytobands required per canonical chromosome')
        left, right = centromere.sort_values('start').itertuples(index=False)
        if int(left.end) != int(right.start) or not 0 < int(left.start) < int(right.end) < length:
            raise ValueError('Invalid GRCh37 centromere interval')
        # UCSC acen p/q junction is the explicit arm boundary (not a guessed hg38 value).
        result[chromosome] = {'len': length, 'cen': int(left.end)}
    if result['1']['len'] != 249250621 or result['X']['len'] != 155270560:
        raise ValueError('Reference chromosome lengths do not identify GRCh37')
    return result, {'genome_build': 'GRCh37', 'assembly_alias': 'hg19',
        'implementation': 'Bioalgo GRCh37 extension; UCSC canonical chromosome sizes and acen p/q junctions',
        'evidence_files': evidence, 'excluded_contigs': 'Mitochondrial, haplotype, random and unplaced contigs'}


def reference_bins(root, bin_size):
    if type(bin_size) is not int or bin_size <= 0:
        raise ValueError('Positive integer bin size required')
    info, provenance = chromosome_info(root)
    rows = [(chrom, start, min(start + bin_size, value['len']), f'chr{chrom}_{start // bin_size}')
        for chrom, value in info.items() for start in range(0, value['len'], bin_size)]
    return pd.DataFrame(rows, columns=['Chromosome', 'Start', 'End', 'BinID']), provenance


def load_total_copy(vcf, info):
    """Load validated inclusive FACETS segments without manufacturing minor-copy truth."""
    rows = []
    for line in Path(vcf).read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        fields = line.split('\t')
        values = dict(item.split('=', 1) for item in fields[7].split(';') if '=' in item)
        chromosome = fields[0].removeprefix('chr')
        start, end, total = int(fields[1]) - 1, int(values['END']), int(values['TCN_EM'])
        if chromosome not in info or end > info[chromosome]['len']:
            raise ValueError('FACETS interval outside canonical GRCh37 reference')
        length = end - start
        cen = info[chromosome]['cen']
        arm = cen if (start + end) / 2 < cen else info[chromosome]['len'] - cen
        rows.append((chromosome, start, end, f'{chromosome}_{start}_{end}',
            float(np.log2(max(total, .1) / 2)), 1 if total > 2 else -1 if total < 2 else 0,
            length < 3_000_000, length < .25 * arm))
    result = pd.DataFrame(rows, columns=['Chromosome', 'Start', 'End', 'ID', 'GT_Score', 'GT_Event',
        'Is_Focal_Type1', 'Is_Focal_Type2'])
    for _, group in result.sort_values('Start').groupby('Chromosome'):
        if (group.Start.to_numpy()[1:] < np.maximum.accumulate(group.End.to_numpy())[:-1]).any():
            raise ValueError('Overlapping FACETS truth intervals')
    return result


def align_total_copy(gt, frames, bins):
    """Pinned native mean/mode/max and shared-intersection rules on supplied bins."""
    native = importlib.import_module('st_cnabench.evaluate.utils.binning')
    columns = {}
    for name, frame in {'GT': gt, **frames}.items():
        score = 'GT_Score' if name == 'GT' else 'CN_Score'
        out = 'GT_Score' if name == 'GT' else name + '_CN_Score'
        columns[out] = native.map_to_bin(frame[['Chromosome', 'Start', 'End', score]].rename(columns={score: 'Value'}), bins)
        if name == 'GT':
            for field, method, fill in [('GT_Event', 'mode', np.nan), ('Is_Focal_Type1', 'max', 0), ('Is_Focal_Type2', 'max', 0)]:
                columns[field] = native.map_to_bin(frame[['Chromosome', 'Start', 'End', field]].rename(columns={field: 'Value'}),
                    bins, method=method, fill_value=fill)
    shared = pd.DataFrame(native.intersect_bins(columns)).rename_axis('BinID').reset_index()
    return {'CN_Profile': bins.merge(shared, on='BinID', how='inner', validate='one_to_one')}
