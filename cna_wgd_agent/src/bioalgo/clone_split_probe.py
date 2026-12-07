"""Independent observation-only engineering fixture for the split-capable candidate path."""
from pathlib import Path
import hashlib

import numpy as np

from .util import sha256, write_json


VERSION = 'split-contrast-counts-v1'


BOUNDARY_VERSION = 'sparse-reference-neighbor-control-v1'


def write_observation(directory, *, boundary=False):
    """Generate only public RNA counts, genomic/spatial axes and a supplied normal mask."""
    directory = Path(directory)
    directory.mkdir(exist_ok=False)
    rng = np.random.default_rng(692731)
    n_sections, per_section = 2, 48
    chromosome = np.repeat(np.arange(1, 9), 150)
    n = n_sections * per_section
    # Independent ordering per section. Neither coordinates nor row identifiers encode membership.
    groups = np.concatenate([rng.permutation(np.repeat([0, 1, 2], [12, 18, 18]))
                             for _ in range(n_sections)])
    rate = rng.uniform(8, 18, chromosome.size)
    dosage = np.ones((3, chromosome.size))
    dosage[1:, chromosome <= 2] = 1.9
    dosage[1, (chromosome == 3) | (chromosome == 4)] = 3.0
    dosage[2, (chromosome == 3) | (chromosome == 4)] = 0.35
    dosage[1, (chromosome == 5) | (chromosome == 6)] = 0.35
    dosage[2, (chromosome == 5) | (chromosome == 6)] = 3.0
    counts = rng.poisson(rate * dosage[groups] * rng.uniform(.85, 1.15, n)[:, None]).astype(np.int32)
    starts = np.tile(np.arange(150, dtype=np.int64), 8) * 100000
    arrays = directory / 'observations.npz'
    sections = np.repeat(['section_a', 'section_b'], per_section)
    coordinates = rng.uniform(0, 500, (n, 2))
    supplied = groups == 0
    if boundary:
        # Large sections keep the global fit supported; two-row sections exercise small local graphs.
        sections = sections.astype('<U20')
        for j in range(4):
            rows = [j, per_section+j]
            sections[rows] = 'small_' + str(j)
            coordinates[rows] = [[0., 0.], [0.3, 0.2]]
        sparse = np.zeros_like(supplied)
        for section in ('section_a', 'section_b'):
            eligible = np.flatnonzero((sections == section) & supplied)
            sparse[eligible[:2]] = True
        supplied = sparse
    np.savez_compressed(arrays, counts=counts, count_mask=np.ones(counts.shape, dtype=bool),
                        chromosomes=chromosome.astype(str), starts=starts, ends=starts + 10000,
                        spot_ids=np.asarray([f'spot_{i:03d}' for i in range(n)]),
                        section_ids=sections,
                        gene_ids=np.asarray([f'gene_{i:04d}' for i in range(chromosome.size)]),
                        coordinates=coordinates, reference_mask=supplied)
    manifest = directory / 'manifest.json'
    version = BOUNDARY_VERSION if boundary else VERSION
    write_json(manifest, {'id': version, 'schema_version': '1.0', 'origin': 'simulation',
        'arrays_file': arrays.name, 'arrays_sha256': sha256(arrays), 'genome_build': 'GRCh38',
        'interval_convention': '0-based-half-open', 'coordinate_units': 'micrometre',
        'counts_units': 'integer_gene_counts', 'morphology_kind': 'absent',
        'information_tier': 'supplied_reference', 'reference_provenance': 'Synthetic declared normals',
        'prepared_shape': list(counts.shape)})
    return {'id': version, 'observation_manifest': str(manifest), 'observation_sha256': sha256(manifest)}


def partition_signature(labels):
    """Bind the assignment mask and group partition without depending on arbitrary group IDs."""
    labels = np.asarray(labels)
    members = np.flatnonzero(labels >= 0)
    canonical = np.full(labels.shape, -1, dtype='<i8')
    if members.size:
        _, first, inverse = np.unique(labels[members], return_index=True, return_inverse=True)
        canonical[members] = members[first[inverse]]
    return {'partition_sha256': hashlib.sha256(canonical.tobytes()).hexdigest(),
            'assigned_spots': int(members.size), 'emitted_groups': int(np.unique(canonical[members]).size)}


def output_signatures(arrays):
    labels = np.asarray(arrays['clone_labels'])
    result = partition_signature(labels)
    if 'normal_reference_mask' in arrays:
        mask = np.asarray(arrays['normal_reference_mask'], dtype=bool)
        result['reference_mask_sha256'] = hashlib.sha256(mask.tobytes()).hexdigest()
    if 'wgd_clone_ids' in arrays and 'wgd_score' in arrays:
        ids, scores = np.asarray(arrays['wgd_clone_ids']), np.asarray(arrays['wgd_score'])
        members = np.flatnonzero(labels >= 0)
        if (ids.ndim == 1 and scores.shape == ids.shape
                and np.array_equal(np.sort(ids), np.unique(labels[members]))):
            # Per-assigned-spot scores are invariant to clone-ID relabeling. Keep abstention explicit.
            order = np.argsort(ids)
            mapped = np.asarray(scores[order][np.searchsorted(ids[order], labels[members])], dtype='<f8')
            mapped[np.isnan(mapped)] = np.nan
            mapped[mapped == 0] = 0
            result['wgd_by_member_sha256'] = hashlib.sha256(mapped.tobytes()).hexdigest()
    if 'relative_cna' in arrays and 'callable_mask' in arrays:
        values = np.array(arrays['relative_cna'], dtype='<f8', copy=True)
        values[np.isnan(values)] = np.nan
        values[values == 0] = 0
        result['relative_cna_sha256'] = hashlib.sha256(values.tobytes()).hexdigest()
        result['callable_mask_sha256'] = hashlib.sha256(np.asarray(arrays['callable_mask'], dtype=bool).tobytes()).hexdigest()
    return result


def compare_seed(probe, seed):
    if not seed or seed.get('status') != 'completed' or probe.get('status') != 'completed':
        return {'status': 'unavailable'}
    if not probe.get('input_sha256') or probe['input_sha256'] != seed.get('input_sha256'):
        return {'status': 'unpaired', 'reason': 'Exported count inputs differ'}
    if not all('partition_sha256' in row for row in (probe, seed)):
        return {'status': 'unavailable'}
    return {'status': 'paired_outputs', 'seed_code_sha256': seed['candidate_sha256'],
            'seed_partition_sha256': seed['partition_sha256'],
            'relative_cna_equal': (probe['relative_cna_sha256'] == seed['relative_cna_sha256']
                                   if all('relative_cna_sha256' in row for row in (probe, seed)) else None),
            'callable_masks_equal': (probe['callable_mask_sha256'] == seed['callable_mask_sha256']
                                     if all('callable_mask_sha256' in row for row in (probe, seed)) else None),
            'reference_masks_equal': (probe['reference_mask_sha256'] == seed['reference_mask_sha256']
                                      if all('reference_mask_sha256' in row for row in (probe, seed)) else None),
            'per_member_wgd_equal': (probe['partition_sha256'] == seed['partition_sha256']
                                     and probe['wgd_by_member_sha256'] == seed['wgd_by_member_sha256']
                                     if all('wgd_by_member_sha256' in row for row in (probe, seed)) else None),
            'partitions_equal_up_to_relabeling': probe['partition_sha256'] == seed['partition_sha256']}
