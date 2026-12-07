"""Exercise the parent-only local split pilot with known sparse and homogeneous fixtures."""
from pathlib import Path
import runpy

import numpy as np


PILOT = runpy.run_path(str(Path(__file__).resolve().parents[1]/'clone_partition_reference.py'))


def observed(effect):
    # Two alternating populations recur in independent sections; half of the genome is silent.
    n, g = 72, 96
    y = np.full((n, g), 16, dtype=np.int64)
    row = np.arange(n)
    signal = (row % 2 == 1) & (row >= 6)
    if effect:
        y[signal, 24:32] = 80
        y[signal, 54:62] = 4
    y[:, 80:] = 0
    meta = dict(counts=y, count_mask=np.ones_like(y, bool), gene_to_bin=np.arange(g),
                bin_chromosomes=np.repeat(['1','2','3','4'], 24),
                spot_ids=np.array([f'spot-{i}' for i in row]),
                section_ids=np.where(row < n//2, 'first', 'second'), reference_mask=row < 6)
    return meta, np.where(row < 6, -1, 0), signal


def test_reciprocal_split_handles_rare_interval_and_preserves_abstentions():
    from threadpoolctl import threadpool_limits
    a, parent, signal = observed(True)
    with threadpool_limits(limits=1):
        labels, audit = PILOT['transferable_partitions'](a, parent)
    assert np.array_equal(labels < 0, parent < 0)
    assert audit['confirmed'] == 1
    assert np.unique(labels[signal]).size == 1
    assert np.unique(labels[(~signal)&(parent>=0)]).size == 1
    assert labels[signal][0] != labels[(~signal)&(parent>=0)][0]


def test_homogeneous_population_and_insufficient_section_support():
    from threadpoolctl import threadpool_limits
    a, parent, _ = observed(False)
    with threadpool_limits(limits=1):
        labels, audit = PILOT['transferable_partitions'](a, parent)
    assert np.array_equal(labels, parent)
    assert audit['confirmed'] == 0
    a['section_ids'][:] = 'one'
    labels, audit = PILOT['transferable_partitions'](a, parent)
    assert np.array_equal(labels, parent)
    assert not audit['eligible']
