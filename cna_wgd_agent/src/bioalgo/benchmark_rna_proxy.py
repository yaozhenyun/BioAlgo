"""RNA consensus concordance, deliberately separate from independent DNA accuracy."""
import importlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .datasets import BENCH_COMMIT
from .paths import resolve_artifact
from .real_benchmark import checked_artifact, file_hash, upstream
from .util import write_json

SHARES = {'3YUkMGpF6kp', 'Pdrp2CtWvxT', 'YTVzKjBmESy', 'h3tacUixPxw'}
LABELS = {-1: 'loss', 0: 'neutral_or_uncertain', 1: 'gain'}


def checked_spatch_pairing(root, profile):
    """Trace an exported profile to a verified canonical source-study observation."""
    root = Path(root)
    if profile.get('section_id') not in SHARES:
        raise ValueError('Profile is not a registered SPATCH COAD section')
    mapping_catalog = json.loads((root / 'data/st_cnabench/aggregated/SPATCH_COAD/gene_mapping/catalog.json').read_text())
    mapping = next((m for m in mapping_catalog['datasets'] if m['share_id'] == profile['section_id']), None)
    if not mapping or mapping_catalog['status'] != 'mapping_verified':
        raise ValueError('Verified source-study feature mapping required')
    for folder in ('SPATCH_COAD', 'SPATCH_COAD_QC100'):
        catalog = root / 'data/st_cnabench/observations' / folder / 'catalog.json'
        if not catalog.exists():
            continue
        for item in json.loads(catalog.read_text())['datasets']:
            if item['id'] != profile.get('dataset_id'):
                continue
            manifest = resolve_artifact(item['manifest'], base=root)
            digest = file_hash(manifest)
            verification = json.loads(resolve_artifact(item['verification'], base=root).read_text())
            if (digest != item['manifest_sha256'] or digest != profile.get('observation_manifest_sha256')
                    or verification.get('manifest_sha256') != digest or verification.get('status') != 'completed'):
                raise ValueError('Profile observation provenance mismatch')
            observation = json.loads(manifest.read_text())
            feature = observation.get('source_files', {}).get('feature_mapping', {})
            if (observation.get('origin') != 'real' or observation.get('genome_build') != 'GRCh38'
                    or feature.get('sha256') != mapping['mapping_sha256']
                    or file_hash(resolve_artifact(feature.get('path', ''), base=root)) != mapping['mapping_sha256']):
                raise ValueError('Profile is not backed by the registered COAD source mapping')
            return {'dataset_id': item['id'], 'platform': item['platform'], 'resolution': item['resolution'],
                    'observation_manifest_sha256': digest, 'original_source_sha256': mapping['source_sha256'],
                    'source_quality_policy': observation.get('source_quality_policy', 'Source high_quality==1 only'),
                    'scope': 'Full tissue extension; exact paper ROI membership not reproduced'}
    raise ValueError('No verified source-study observation matches the exported profile')


def checked_reference(path):
    meta, table = checked_artifact(path, 'reference')
    if (meta.get('kind') != 'published_scrna_consensus' or meta.get('source_case') != 'SPATCH_COAD'
            or meta.get('independent_dna_truth') is not False
            or meta.get('neutral_or_uncertain_is_confirmed_diploid') is not False
            or meta.get('genome_build') != 'GRCh38' or meta.get('bin_size') != 100000
            or meta.get('interval_convention') != '0-based-half-open'):
        raise ValueError('Explicit SPATCH RNA-proxy reference with uncertain zero semantics required')
    frame = pd.read_csv(table, sep='\t', dtype={'Chromosome': str})
    if frame.empty or frame['BinID'].duplicated().any():
        raise ValueError('Nonempty unique reference bins required')
    if not frame['Consensus_Call'].isin(LABELS).all() or not (frame['Consensus_Call'].map(LABELS) == frame['Consensus_Label']).all():
        raise ValueError('Reference state labels changed')
    if (not np.isfinite(frame[['Start', 'End', 'Consensus_Call']]).all().all()
            or not np.equal(frame[['Start', 'End']], np.floor(frame[['Start', 'End']])).all().all()):
        raise ValueError('Reference coordinates must be finite integers')
    return meta, frame


def verify_published_source(root, meta, consensus):
    base = Path(root) / 'data/st_cnabench/paper_assets/source_tables'
    catalog = json.loads((base / 'catalog.json').read_text())
    name = 'Supplementary_Figure_11e_scRNA_consensus_gt_components.tsv'
    record = next((r for r in catalog['files'] if r['file'] == name), None)
    if (not record or catalog.get('status') != 'verified'
            or catalog['archive_sha256'] != meta.get('source_archive_sha256')
            or record['sha256'] != meta.get('source_tables', {}).get(name)
            or file_hash(base / name) != record['sha256']):
        raise ValueError('Reference does not trace to verified publisher source data')
    raw = pd.read_csv(base / name, sep='\t', dtype=str, keep_default_na=False)
    original = raw.loc[raw['component'] == 'consensus_gt_z1p0'].rename(columns={
        'bin_id': 'BinID', 'chromosome': 'Chromosome', 'start': 'Start', 'end': 'End',
        'consensus_call': 'Consensus_Call', 'consensus_label': 'Consensus_Label'})
    columns = ['BinID', 'Chromosome', 'Start', 'End', 'Consensus_Call', 'Consensus_Label']
    if len(original) != len(consensus) or original['BinID'].duplicated().any():
        raise ValueError('Reference does not preserve every published consensus bin')
    original = original[columns].sort_values('BinID').reset_index(drop=True)
    observed = consensus[columns].astype(str).sort_values('BinID').reset_index(drop=True)
    if not original.equals(observed):
        raise ValueError('Reference differs from published consensus states or coordinates')


def evaluate_rna_proxy(root, profiles, reference, output):
    if not profiles or any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]*', name) or name == 'GT' for name in profiles):
        raise ValueError('Named nonreserved method profiles required')
    meta, consensus = checked_reference(reference)
    verify_published_source(root, meta, consensus)
    upstream(root)
    bins = importlib.import_module('st_cnabench.evaluate.utils.genomics').generate_ref_bins(bin_size=100000)
    bins['Chromosome'] = bins['Chromosome'].astype(str)
    joined = consensus.merge(bins, on='BinID', how='left', suffixes=('', '_ref'), validate='one_to_one')
    if any(not (joined[key] == joined[key + '_ref']).all() for key in ('Chromosome', 'Start', 'End')):
        raise ValueError('Reference does not match pinned hg38 bin coordinates')
    frames, provenance, pairing = {}, {}, {}
    for name, path in profiles.items():
        pm, table = checked_artifact(path, 'profile')
        if (pm.get('genome_build') != 'GRCh38' or pm.get('interval_convention') != '0-based-half-open'
                or pm.get('signal_units') != 'log2_relative_expression'):
            raise ValueError('Unsupported RNA profile build, coordinates or units')
        pairing[name] = checked_spatch_pairing(root, pm)
        frame = pd.read_csv(table, sep='\t', dtype={'Chromosome': str})
        numeric = frame[['Start', 'End', 'CN_Score']]
        if (frame.empty or not np.isfinite(numeric.to_numpy()).all()
                or (frame['Start'] < 0).any() or (frame['End'] <= frame['Start']).any()
                or not np.equal(frame[['Start', 'End']], np.floor(frame[['Start', 'End']])).all().all()):
            raise ValueError('Invalid RNA profile intervals or values')
        frames[name], provenance[name] = frame, pm
    if len({p['observation_manifest_sha256'] for p in pairing.values()}) != 1:
        raise ValueError('Compare methods on exactly the same observation input')
    gt = consensus[['Chromosome', 'Start', 'End']].copy()
    gt['GT_Score'] = consensus['Consensus_Call']
    gt['GT_Event'] = consensus['Consensus_Call']
    mapping = importlib.import_module('st_cnabench.evaluate.tasks.cna_profile.mapping').run_mapping
    metrics = importlib.import_module('st_cnabench.evaluate.tasks.cna_profile.metrics').run_metrics
    map_bins = importlib.import_module('st_cnabench.evaluate.utils.binning').map_to_bin
    aligned = mapping({'CN_Profile': {'GT': gt, **frames}}, bin_size=100000)
    common = aligned['CN_Profile']
    if len(common) < 2 or common['GT_Score'].nunique() < 2:
        raise ValueError('Insufficient common bins or reference variation')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    common.to_csv(output / 'aligned_rna_consensus.tsv', sep='\t', index=False)
    scores = metrics(aligned, save_dir=str(output))
    result = {'status': 'completed', 'task': 'rna_proxy_profile',
        'scope': 'RNA-to-RNA published consensus concordance; not independent DNA accuracy',
        'upstream_commit': BENCH_COMMIT, 'reference_manifest_sha256': file_hash(reference), 'reference': meta,
        'profiles': provenance, 'pairing': pairing, 'reference_bins': len(consensus), 'common_bins': len(common),
        'common_reference_coverage': len(common) / len(consensus),
        'method_bins': {name: int(map_bins(frame[['Chromosome', 'Start', 'End', 'CN_Score']].rename(columns={'CN_Score': 'Value'}), bins).notna().sum()) for name, frame in frames.items()},
        'common_reference_state_counts': {str(int(k)): int(v) for k, v in common['GT_Event'].value_counts().sort_index().items()},
        'metrics': json.loads(scores.to_json(orient='records')),
        'threshold_policy': 'Official maximum F1 is an evaluation oracle, not a deployable threshold.',
        'zero_policy': 'Published code 0 (neutral_or_uncertain) retained unchanged in three-class concordance; never interpreted as confirmed diploid.',
        'score_policy': 'Correlation uses ordinal consensus calls -1/0/+1, not quantitative DNA copy ratios.',
        'limitations': meta['limitations'] + ['Published method scores on paper ROIs are not directly comparable to these full-tissue extension scores.'],
        'independent_dna_truth': False, 'wgd_accuracy': None, 'overall_accuracy_score': None}
    write_json(output / 'result.json', result)
    return result
