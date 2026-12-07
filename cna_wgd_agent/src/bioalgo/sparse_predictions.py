"""Validated blockwise relative-CNA predictions and high-resolution feasibility."""
import json
import os
from pathlib import Path

import numpy as np

from .observations import ObservationReader, local_file
from .util import sha256, write_json

FILES = ('relative_cna.bin', 'callable_mask.bin', 'observation_indices.npy', 'gene_indices.npy')


def retention_gate(input_observations, input_genes, retained_observations, retained_genes):
    if (input_observations <= 0 or input_genes <= 0 or not 0 <= retained_observations <= input_observations
            or not 0 <= retained_genes <= input_genes):
        raise ValueError('Invalid input/retained dimensions')
    passed = retained_observations * 10 >= input_observations
    return {'status': 'passed' if passed else 'failed', 'input_observations': input_observations,
            'retained_observations': retained_observations, 'observation_retention': retained_observations / input_observations,
            'input_genes': input_genes, 'retained_genes': retained_genes, 'gene_retention': retained_genes / input_genes,
            'minimum_observation_retention': .1,
            'rule': 'Paper high-resolution feasibility: fewer than 10% retained after method preprocessing/QC is failed',
            'scope': 'Preprocessing retention, separate from prediction callability and biological accuracy'}


class BlockPredictionReader:
    def __init__(self, manifest_path, observation):
        self.path = Path(manifest_path).resolve()
        self.manifest = json.loads(self.path.read_text())
        pm = self.manifest
        if (pm.get('prediction_format') != 'bioalgo_relative_cna_v1'
                or pm.get('observation_manifest_sha256') != sha256(observation.path)
                or pm.get('observation_id') != observation.manifest['id']
                or pm.get('genome_build') != observation.manifest['genome_build']
                or pm.get('signal_units') != 'log2_relative_expression'):
            raise ValueError('Prediction contract or observation provenance mismatch')
        if set(pm['files']) != set(FILES):
            raise ValueError('Prediction file inventory mismatch')
        paths = {}
        for name, record in pm['files'].items():
            path = local_file(self.path.parent, name)
            if path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
                raise ValueError('Prediction artifact hash/size mismatch')
            paths[name] = path
        self.rows = np.load(paths['observation_indices.npy'], allow_pickle=False)
        self.genes = np.load(paths['gene_indices.npy'], allow_pickle=False)
        for indices, bound in [(self.rows, observation.shape[0]), (self.genes, observation.shape[1])]:
            if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or (indices < 0).any()
                    or (indices >= bound).any() or (np.diff(indices) <= 0).any()):
                raise ValueError('Retained prediction indices must be unique ordered input subsets')
        self.shape = (len(self.rows), len(self.genes))
        if list(self.shape) != pm['shape']:
            raise ValueError('Prediction shape differs from retained axes')
        size = int(self.shape[0]) * int(self.shape[1])
        if paths['relative_cna.bin'].stat().st_size != size * 4 or paths['callable_mask.bin'].stat().st_size != size:
            raise ValueError('Prediction buffer size differs from shape')
        self.signal = np.memmap(paths['relative_cna.bin'], mode='r', dtype='<f4', shape=self.shape) if size else np.empty(self.shape, dtype='<f4')
        self.mask = np.memmap(paths['callable_mask.bin'], mode='r', dtype='u1', shape=self.shape) if size else np.empty(self.shape, dtype='u1')
        self.retention = retention_gate(*observation.shape, *self.shape)

    def blocks(self, block_rows=256):
        if not isinstance(block_rows, int) or block_rows <= 0:
            raise ValueError('Positive integer block size required')
        for start in range(0, self.shape[0], block_rows):
            stop = min(start + block_rows, self.shape[0])
            values, calls = self.signal[start:stop], self.mask[start:stop]
            if not np.isin(calls, [0, 1]).all():
                raise ValueError('Prediction mask bytes must be zero or one')
            calls = calls.astype(bool)
            if not np.isfinite(values[calls]).all():
                raise ValueError('Called predictions must be finite')
            yield self.rows[start:stop], values, calls

    def close(self):
        for value in (self.signal, self.mask):
            if isinstance(value, np.memmap):
                value._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def assemble_sparse_prediction(observation_manifest, raw_output, output, *, input_sha256, candidate_sha256, origin):
    if origin not in {'build_time_reference', 'runtime_api_generated', 'external_baseline'}:
        raise ValueError('Explicit supported candidate origin required')
    raw_output, output = Path(raw_output), Path(output)
    raw = json.loads((raw_output / 'prediction.json').read_text())
    if (raw.get('prediction_format') != 'bioalgo_relative_cna_v1' or raw.get('input_sha256') != input_sha256
            or raw.get('signal_units') != 'log2_relative_expression'):
        raise ValueError('Candidate input/output identity mismatch')
    if set(raw['files']) != set(FILES):
        raise ValueError('Unexpected prediction artifact inventory')
    output.mkdir(parents=True, exist_ok=False)
    for name, record in raw['files'].items():
        source = local_file(raw_output, name)
        if source.stat().st_size != record['bytes'] or sha256(source) != record['sha256']:
            raise ValueError('Candidate artifact mismatch')
        os.link(source, output / name)
    with ObservationReader(observation_manifest) as obs:
        metadata = {'schema_version': '1.0', 'prediction_format': 'bioalgo_relative_cna_v1', 'shape': raw['shape'],
            'observation_id': obs.manifest['id'], 'observation_manifest_sha256': sha256(obs.path),
            'genome_build': obs.manifest['genome_build'], 'signal_units': 'log2_relative_expression',
            'interval_convention': '0-based-half-open', 'files': raw['files'], 'origin': origin,
            'input_sha256': input_sha256, 'candidate_sha256': candidate_sha256,
            'candidate_details': raw.get('method', {}),
            'unsupported_fields': ['absolute_copy', 'allele_copy', 'wgd', 'clone_labels', 'tree'],
            'scope': 'Relative RNA CNA signal; biological accuracy requires an appropriate independently labeled comparison'}
        manifest = output / 'manifest.json'
        write_json(manifest, metadata)
        with BlockPredictionReader(manifest, obs) as pred:
            called_rows = called_entries = 0
            for _, _, calls in pred.blocks():
                called_rows += int(calls.any(axis=1).sum())
                called_entries += int(calls.sum())
            validation = {'status': 'completed', 'retention_gate': pred.retention,
                'performance_comparison_eligible': pred.retention['status'] == 'passed' and called_entries > 0,
                'called_observations': called_rows, 'called_entries': called_entries,
                'observation_call_rate': called_rows / obs.shape[0],
                'entry_call_rate': called_entries / (obs.shape[0] * obs.shape[1]),
                'prediction_manifest_sha256': sha256(manifest)}
            write_json(output / 'validation.json', validation)
    return str(manifest), validation


def export_sparse_profile(observation_manifest, prediction_manifest, output, *, patient_id, section_id, minimum_call_fraction=.5):
    import pandas as pd
    if not patient_id or not section_id or not 0 < minimum_call_fraction <= 1:
        raise ValueError('Patient, section and valid call fraction required')
    with ObservationReader(observation_manifest) as obs, BlockPredictionReader(prediction_manifest, obs) as pred:
        if not obs.manifest.get('real_data'):
            raise ValueError('Real observations required')
        if pred.retention['status'] != 'passed':
            raise ValueError('High-resolution run failed the 10% preprocessing retention gate')
        eligible = (obs.axes['section_ids'].astype(str) == section_id) & ~obs.axes['reference_mask']
        if not eligible.any():
            raise ValueError('No eligible non-calibration observations in section')
        sums, counts = np.zeros(obs.shape[1], float), np.zeros(obs.shape[1], np.int64)
        for rows, signal, calls in pred.blocks():
            keep_rows = eligible[rows]
            selected = calls[keep_rows]
            if obs.manifest.get('count_mask_kind') != 'all_assayed':
                selected &= obs.axes['count_mask'][rows[keep_rows]][:, pred.genes]
            sums[pred.genes] += np.where(selected, signal[keep_rows], 0.).sum(axis=0, dtype=np.float64)
            counts[pred.genes] += selected.sum(axis=0)
        keep = counts / eligible.sum() >= minimum_call_fraction
        if not keep.any():
            raise ValueError('No genes pass predeclared coverage threshold')
        means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
        frame = pd.DataFrame({'Chromosome': obs.axes['chromosomes'], 'Start': obs.axes['starts'], 'End': obs.axes['ends'],
                              'ID': obs.axes['gene_ids'], 'CN_Score': means, 'N_Called': counts, 'N_Eligible': int(eligible.sum())}).loc[keep]
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        frame.to_csv(output / 'profile.tsv', sep='\t', index=False)
        metadata = {'dataset_id': obs.manifest['id'], 'patient_id': patient_id, 'section_id': section_id,
            'genome_build': obs.manifest['genome_build'], 'interval_convention': '0-based-half-open',
            'signal_units': 'log2_relative_expression', 'profile': 'profile.tsv', 'sha256': sha256(output / 'profile.tsv'),
            'observation_manifest_sha256': sha256(obs.path), 'prediction_manifest_sha256': sha256(pred.path),
            'aggregation': 'unweighted mean of callable log2 signals in eligible non-calibration observations',
            'retention_gate': pred.retention, 'minimum_call_fraction': minimum_call_fraction,
            'spots_eligible': int(eligible.sum()), 'genes_total': obs.shape[1], 'genes_retained': int(keep.sum()),
            'limitations': ['Patient identity supplied by caller; independent pairing review required before DNA accuracy evaluation.',
                           'Non-calibration spots are not independently established tumor cells.',
                           'Filtered and uncalled observations stay in the original eligible coverage denominator.',
                           'Relative RNA profile alone does not establish absolute copy or historical WGD.']}
        write_json(output / 'profile.json', metadata)
        return metadata
