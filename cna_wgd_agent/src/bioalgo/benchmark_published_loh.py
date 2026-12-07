"""Published CN-LOH bins, kept separate from original FACETS VCF evaluation."""
import importlib
import json
from pathlib import Path
import re

import pandas as pd

from .benchmark_published_dna import ARCHIVE_SHA, published_table, validate_bins
from .datasets import BENCH_COMMIT
from .real_benchmark import checked_artifact, file_hash, upstream
from .util import write_json

TABLE = 'Supplementary_Figure_6b_LOH_karyogram.tsv'
TABLE_SHA = 'db4103fd903c407eb73bfc0472d1bedc09a4da50ff6f87b27f5291ae33c94182'
CASES = {'cHC-1L': 'cHC-1', 'ccRCC_PD43824_g': 'PD43824'}


def published_loh_profiles(root, dataset, bins):
    if dataset not in CASES:
        raise ValueError('Unsupported published CN-LOH case')
    source, record = published_table(root, TABLE)
    if record['sha256'] != TABLE_SHA:
        raise ValueError('Published CN-LOH source hash changed')
    frames = {}
    for method, rows in source.loc[source.dataset == dataset].groupby('method', sort=False):
        frame = rows.rename(columns={'bin_id': 'BinID', 'chromosome': 'Chromosome',
            'start': 'Start', 'end': 'End', 'loh_score': 'LOH_Status'})
        frame = validate_bins(frame, bins, 'LOH_Status')
        if not frame.LOH_Status.between(0, 1).all():
            raise ValueError('Published CN-LOH values outside [0,1]')
        frames[method] = frame
    if 'GT' not in frames or set(frames['GT'].LOH_Status) != {0, 1}:
        raise ValueError('Binary published truth with both event classes required')
    return frames


def evaluate_published_loh(root, predictions, truth_manifest, output, *, minimum_coverage=.5):
    if (not predictions or isinstance(minimum_coverage, bool) or not 0 < minimum_coverage <= 1
            or any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', n) or n == 'GT' for n in predictions)):
        raise ValueError('Valid predictions and coverage gate required')
    upstream(root)
    bins = importlib.import_module('st_cnabench.evaluate.utils.genomics').generate_ref_bins(bin_size=100000)
    bins['Chromosome'] = bins.Chromosome.astype(str)
    tm, path = checked_artifact(truth_manifest, 'loh_profile')
    dataset = tm.get('dataset_id')
    expected = {'patient_id': CASES.get(dataset), 'genome_build': 'GRCh38',
        'interval_convention': '0-based-half-open', 'bin_size': 100000,
        'truth_kind': 'published_dna_cn_loh_bins', 'event_definition': 'TCN=2 and LCN=0',
        'source_table': TABLE, 'source_table_sha256': TABLE_SHA, 'source_archive_sha256': ARCHIVE_SHA}
    if dataset not in CASES or any(tm.get(k) != v for k, v in expected.items()):
        raise ValueError('Published CN-LOH truth provenance mismatch')
    gt = validate_bins(pd.read_csv(path, sep='\t', dtype={'Chromosome': str}), bins, 'LOH_Status')
    published = published_loh_profiles(root, dataset, bins)
    original = published['GT']
    pd.testing.assert_frame_equal(gt.sort_values('BinID').reset_index(drop=True),
        original.sort_values('BinID').reset_index(drop=True), check_dtype=False, check_exact=True)
    common = gt.rename(columns={'LOH_Status': 'GT_LOH_Status'})
    provenance, coverage = {}, {}
    for name, manifest in predictions.items():
        pm, table = checked_artifact(manifest, 'loh_profile')
        if any(pm.get(k) != tm.get(k) for k in ('dataset_id', 'patient_id', 'genome_build', 'interval_convention', 'event_definition')):
            raise ValueError('CN-LOH prediction sample/build/event mismatch')
        if pm.get('signal_units') != 'cn_loh_probability_or_fraction' or not pm.get('allele_evidence'):
            raise ValueError('CN-LOH prediction requires allele evidence and probability/fraction units')
        frame = validate_bins(pd.read_csv(table, sep='\t', dtype={'Chromosome': str}), bins, 'LOH_Status')
        if not frame.LOH_Status.between(0, 1).all():
            raise ValueError('CN-LOH probability outside [0,1]')
        if pm.get('prediction_origin') == 'published_figure_cn_loh':
            display = pm.get('source_method_display')
            if (display not in published or display == 'GT' or pm.get('source_table_sha256') != TABLE_SHA
                    or pm.get('source_table') != TABLE or pm.get('source_archive_sha256') != ARCHIVE_SHA):
                raise ValueError('Published CN-LOH prediction provenance mismatch')
            pd.testing.assert_frame_equal(frame.sort_values('BinID').reset_index(drop=True),
                published[display].sort_values('BinID').reset_index(drop=True), check_dtype=False,
                check_exact=False, atol=1e-12, rtol=1e-12)
        provenance[name] = {'manifest_sha256': file_hash(manifest), 'metadata': pm}
        coverage[name] = len(frame)
        common = common.merge(frame[['BinID', 'LOH_Status']].rename(columns={'LOH_Status': name + '_LOH_Status'}),
                              on='BinID', how='inner', validate='one_to_one')
    fingerprints = [r['metadata'].get('observation_manifest_sha256') for r in provenance.values()]
    if any(fingerprints) and (not all(fingerprints) or len(set(fingerprints)) != 1):
        raise ValueError('Methods must use the same observation input')
    if len(common) / len(gt) < minimum_coverage or common.GT_LOH_Status.nunique() != 2:
        raise ValueError('Insufficient shared coverage or missing truth event class; no neutral imputation')
    metrics = importlib.import_module('st_cnabench.evaluate.tasks.cna_profile.metrics').run_metrics
    scores = metrics({'LOH_Profile': common})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    scores.to_csv(output / 'metrics.tsv', sep='\t', index=False)
    common.to_csv(output / 'aligned.tsv', sep='\t', index=False)
    undefined = sorted(set(scores.loc[scores.Value.isna(), 'Method']))
    result = {'status': 'partial' if undefined else 'completed', 'task': 'published_cn_loh',
        'upstream_commit': BENCH_COMMIT, 'truth': tm, 'truth_manifest_sha256': file_hash(truth_manifest),
        'predictions': provenance, 'reference_bins': len(gt), 'method_bins': coverage,
        'common_bins': len(common), 'common_reference_coverage': len(common) / len(gt),
        'minimum_coverage': minimum_coverage, 'metrics': json.loads(scores.to_json(orient='records', double_precision=15)),
        'unscored_methods': undefined, 'overall_accuracy_score': None,
        'limitations': ['Published DNA-derived binary bins, not a reconstruction of original FACETS VCF.',
            'Reference subset is selected by the published comparison; no missing bins filled with zero.',
            'No per-spot allele truth or WGD accuracy.',
            'Maximum F1 is truth-optimized and is not a deployable threshold.',
            'Imported published profiles are not locally executed callers.']}
    write_json(output / 'result.json', result)
    return result
