"""Pinned upstream exploratory tree inference, without invented tree truth."""
import importlib
from pathlib import Path
import re

import numpy as np

from .datasets import BENCH_COMMIT
from .real_benchmark import checked_artifact, file_hash, upstream
from .util import jsonable, write_json


def infer_evolution(root, profiles, output, *, mode='parsimony', subset_tolerance=.05):
    import pandas as pd
    import networkx as nx
    if mode not in {'parsimony', 'subset'} or not 0 <= subset_tolerance <= 1 or not profiles:
        raise ValueError('Valid tree mode, tolerance and clone profiles required')
    frames, provenance, identity = {}, {}, None
    columns = {'BinID', 'Clone_ID', 'Chromosome', 'Start', 'End', 'CN_Score'}
    for name, manifest in profiles.items():
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]*', name):
            raise ValueError('Invalid method name')
        meta, path = checked_artifact(manifest, 'clone_profiles')
        if any(not meta.get(key) for key in ('dataset_id', 'patient_id', 'clone_definition', 'binning_provenance')):
            raise ValueError('Missing sample/clone/bin provenance')
        if meta.get('genome_build') != 'GRCh38' or meta.get('interval_convention') != '0-based-half-open' or meta.get('signal_units') != 'log2_relative_expression':
            raise ValueError('Requires GRCh38 half-open relative log2 clone profiles')
        sample = (meta['dataset_id'], meta['patient_id'])
        if identity is not None and sample != identity:
            raise ValueError('Methods must refer to the same sample and patient')
        identity = sample
        frame = pd.read_csv(path, sep='\t', dtype={'BinID': str, 'Clone_ID': str, 'Chromosome': str})
        if set(frame.columns) != columns or frame.empty or frame.isna().any().any():
            raise ValueError('Complete nonempty clone/bin table required')
        if frame.duplicated(['BinID', 'Clone_ID']).any():
            raise ValueError('Duplicate clone/bin pair')
        numeric = frame[['Start', 'End', 'CN_Score']].to_numpy(float)
        if not np.isfinite(numeric).all() or not np.equal(numeric[:, :2], np.floor(numeric[:, :2])).all():
            raise ValueError('Nonfinite scores or noninteger intervals')
        if (frame.Start < 0).any() or (frame.End <= frame.Start).any():
            raise ValueError('Invalid bin interval')
        frame['Chromosome'] = frame.Chromosome.str.replace(r'^chr', '', regex=True)
        if not frame.Chromosome.isin([str(c) for c in range(1, 23)] + ['X', 'Y']).all():
            raise ValueError('Unsupported chromosome')
        if (frame.groupby('BinID')[['Chromosome', 'Start', 'End']].nunique() > 1).any().any():
            raise ValueError('Inconsistent coordinates for bin ID')
        matrix = frame.pivot(index='BinID', columns='Clone_ID', values='CN_Score')
        if matrix.isna().any().any():
            raise ValueError('Missing clone/bin values; refusing upstream neutral imputation')
        if matrix.shape[1] < 2:
            raise ValueError('At least two clones required for evolution inference')
        bins = frame[['BinID', 'Chromosome', 'Start', 'End']].drop_duplicates().sort_values(['Chromosome', 'Start'])
        if bins.duplicated(['Chromosome', 'Start', 'End']).any():
            raise ValueError('Duplicate genomic bins')
        for _, group in bins.groupby('Chromosome'):
            if (group.Start.to_numpy()[1:] < np.maximum.accumulate(group.End.to_numpy())[:-1]).any():
                raise ValueError('Overlapping genomic bins')
        frames[name] = frame
        provenance[name] = {'manifest_sha256': file_hash(manifest), 'metadata': meta,
                            'n_clones': matrix.shape[1], 'n_bins': matrix.shape[0]}
    upstream(root)
    native = importlib.import_module('st_cnabench.evaluate.tasks.clonal_evolution.tree_inference')
    trees = native.run_tree_inference(frames, tree_mode=mode, subset_tolerance=subset_tolerance)
    if set(trees) != set(frames):
        raise ValueError('Upstream failed to infer one or more trees; no success report emitted')
    serialized = {}
    for name, graph in trees.items():
        if not nx.is_arborescence(graph):
            raise ValueError('Upstream result is not a rooted directed tree')
        observed = set(frames[name].Clone_ID)
        if not observed <= set(map(str, graph.nodes)):
            raise ValueError('Tree dropped observed clones')
        serialized[name] = {'nodes': [{'id': str(node), **jsonable(attrs)} for node, attrs in graph.nodes(data=True)],
                            'edges': [{'source': str(a), 'target': str(b), **jsonable(attrs)} for a, b, attrs in graph.edges(data=True)]}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, frame in frames.items():
        frame.to_csv(output / f'{name}.clone_profiles.tsv', sep='\t', index=False)
    result = {'status': 'completed', 'task': 'clonal_evolution', 'mode': mode,
        'subset_tolerance': subset_tolerance, 'upstream_commit': BENCH_COMMIT,
        'profiles': provenance, 'trees': serialized, 'tree_accuracy': None,
        'scope': 'Exploratory inferred clone relationships; no validated evolutionary tree truth',
        'limitations': ['Native GMM discretization and rooting are model assumptions.',
                       'An inferred tree is not evidence of historical WGD or mutation timing.',
                       'Missing clone/bin entries are rejected instead of neutral-imputed.']}
    write_json(output / 'result.json', result)
    return result
