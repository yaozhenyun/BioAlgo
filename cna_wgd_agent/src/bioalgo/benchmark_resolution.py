"""Descriptive CNA event lengths; never a boundary-accuracy score."""
import importlib
from pathlib import Path
import re

import numpy as np

from .datasets import BENCH_COMMIT
from .real_benchmark import checked_artifact, file_hash, upstream
from .util import write_json


def evaluate_resolution(root, predictions, output):
    import pandas as pd
    if not predictions:
        raise ValueError('At least one segment prediction required')
    frames, manifests, summaries = {}, {}, {}
    comparison = None
    for name, manifest in predictions.items():
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]*', name):
            raise ValueError('Invalid method name')
        meta, path = checked_artifact(manifest, 'segments')
        required = ('dataset_id', 'patient_id', 'genome_build', 'analysis_unit', 'event_definition', 'eligible_units')
        if any(not meta.get(key) for key in required):
            raise ValueError('Segment manifest lacks sample, unit or event provenance')
        if meta.get('interval_convention') != '0-based-half-open' or meta.get('segment_kind') != 'called_cna_events':
            raise ValueError('Requires called CNA events, not gene intervals or all segmentation bins')
        units = meta['eligible_units']
        if not isinstance(units, list) or not all(isinstance(x, str) and x for x in units) or len(set(units)) != len(units):
            raise ValueError('Eligible units must be unique nonempty identifiers')
        identity = tuple(meta[key] for key in ('dataset_id', 'patient_id', 'genome_build', 'analysis_unit')) + (tuple(sorted(units)),)
        if comparison is not None and comparison != identity:
            raise ValueError('Resolution comparisons require the same sample, build and eligible units')
        comparison = identity
        frame = pd.read_csv(path, sep='\t', dtype={'Unit': str, 'Chromosome': str})
        if set(frame.columns) != {'Unit', 'Chromosome', 'Start', 'End'}:
            raise ValueError('Segments require Unit, Chromosome, Start, End')
        if frame[['Unit', 'Chromosome']].isna().any().any() or not set(frame.Unit) <= set(units):
            raise ValueError('Missing or ineligible segment units/chromosomes')
        coords = frame[['Start', 'End']].to_numpy(dtype=float)
        if not np.isfinite(coords).all() or not np.equal(coords, np.floor(coords)).all():
            raise ValueError('Segment coordinates must be finite integers')
        if (frame.Start < 0).any() or (frame.End <= frame.Start).any():
            raise ValueError('Invalid segment interval')
        frame['Chromosome'] = frame.Chromosome.str.replace(r'^chr', '', regex=True)
        if not frame.Chromosome.isin([str(x) for x in range(1, 23)] + ['X', 'Y']).all():
            raise ValueError('Only canonical human chromosomes supported')
        frame = frame.sort_values(['Unit', 'Chromosome', 'Start', 'End'])
        for _, group in frame.groupby(['Unit', 'Chromosome']):
            if (group.Start.to_numpy()[1:] < np.maximum.accumulate(group.End.to_numpy())[:-1]).any():
                raise ValueError('Overlapping CNA events within one unit')
        frame['Length'] = frame.End - frame.Start
        summaries[name] = {'n_events': len(frame), 'n_eligible_units': len(units),
            'n_units_with_events': int(frame.Unit.nunique()),
            'median_event_length_bp': float(frame.Length.median()) if len(frame) else None,
            'event_definition': meta['event_definition']}
        frames[name] = {'called_events': frame}
        manifests[name] = {'manifest_sha256': file_hash(manifest), 'metadata': meta}
    upstream(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, values in frames.items():
        values['called_events'].to_csv(output / f'{name}.events.tsv', sep='\t', index=False)
    has_events = any(summary['n_events'] for summary in summaries.values())
    if has_events:
        import matplotlib
        matplotlib.use('Agg')
        plot = importlib.import_module('st_cnabench.evaluate.tasks.cna_resolution.plot').run_plot_resolution
        plot(frames, output / 'resolution.png')
    record = {'task': 'cna_resolution', 'status': 'completed', 'upstream_commit': BENCH_COMMIT,
        'scope': 'Descriptive called-event lengths; no truth comparison', 'methods': summaries,
        'predictions': manifests, 'plot': 'resolution.png' if has_events else None,
        'accuracy_score': None, 'ranking': None,
        'limitations': ['Shorter segments do not establish better boundary accuracy.',
            'Event calling thresholds and analysis units affect this distribution.',
            'Pinned upstream plot shows lengths between 10 kb and 1 Gb; TSV and summaries retain all events.']}
    write_json(output / 'result.json', record)
    return record
