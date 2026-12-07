import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from bioalgo.observations import ObservationReader, inspect_observations
from bioalgo.reference import load_arrays
from bioalgo.util import sha256


def fixture(tmp_path):
    source = np.array([[1, 2, 3], [100, 100, 100], [4, 5, 6], [0, 0, 0]], dtype=np.uint16)
    ad.AnnData(sparse.csr_matrix(source), obs=pd.DataFrame(index=['a', 'bad', 'c', 'd']),
               var=pd.DataFrame(index=['old0', 'old1', 'old2'])).write_h5ad(tmp_path / 'counts.h5ad')
    np.savez_compressed(tmp_path / 'axes.npz', spot_ids=['a', 'c', 'd'], section_ids=['s'] * 3,
        source_row_indices=np.array([0, 2, 3]), source_gene_indices=np.array([2, 0]),
        gene_ids=['g2', 'g0'], chromosomes=['1', '2'], starts=np.array([0, 10]), ends=np.array([5, 15]),
        coordinates=np.array([[0., 0.], [1., 0.], [2., 0.]]), reference_mask=np.zeros(3, bool))
    manifest = {'id': 'fixture', 'origin': 'engineering_fixture', 'genome_build': 'GRCh38',
        'morphology_kind': 'absent', 'information_tier': 'rna_reference_free', 'coordinate_units': 'micrometers',
        'arrays_file': 'axes.npz', 'arrays_sha256': sha256(tmp_path / 'axes.npz'), 'storage_format': 'h5ad_csr_view',
        'counts_file': 'counts.h5ad', 'counts_sha256': sha256(tmp_path / 'counts.h5ad'), 'count_mask_kind': 'all_assayed',
        'prepared_shape': [3, 2]}
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    return path, manifest


def test_sparse_view_excludes_bad_rows_reorders_genes_and_cli_inspection(tmp_path):
    path, _ = fixture(tmp_path)
    with ObservationReader(path) as reader:
        assert reader.shape == (3, 2)
        assert 'counts' not in reader.axes
        assert 'source_row_indices' not in reader.axes
        blocks = [v for _, _, v in reader.blocks(1)]
        assert all(sparse.isspmatrix_csr(v) and v.dtype == np.int64 for v in blocks)
        np.testing.assert_array_equal(sparse.vstack(blocks).toarray(), [[3, 1], [6, 4], [0, 0]])
        assert reader.read_mask(0, 3).all()  # A zero count is still assayed.
    result = inspect_observations(path, tmp_path / 'verify', block_rows=1)
    assert result['total_counts'] == 14 and result['zero_count_rows'] == 1
    np.testing.assert_array_equal(np.load(tmp_path / 'verify/gene_totals.npy'), [9, 5])
    from bioalgo.cli import parser, dispatch
    args = parser().parse_args(['benchmark', 'inspect-observations', '--observation', str(path), '--output', str(tmp_path / 'cli')])
    assert dispatch(args, tmp_path)['shape'] == [3, 2]
    with pytest.raises(ValueError, match='dense consumer'):
        load_arrays(path)


def test_changed_file_and_escape_rejected(tmp_path):
    path, manifest = fixture(tmp_path)
    manifest['counts_sha256'] = '0' * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='counts hash'):
        ObservationReader(path)
    manifest['counts_file'] = '../outside.h5ad'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='escapes|inside'):
        ObservationReader(path)


def test_bad_source_selection_rejected(tmp_path):
    path, manifest = fixture(tmp_path)
    with np.load(tmp_path / 'axes.npz') as data:
        values = {k: data[k] for k in data.files}
    values['source_gene_indices'] = [0, 0]
    np.savez_compressed(tmp_path / 'axes.npz', **values)
    manifest['arrays_sha256'] = sha256(tmp_path / 'axes.npz')
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='gene selection'):
        ObservationReader(path)


def test_legacy_npz_keeps_explicit_missingness(tmp_path):
    path, manifest = fixture(tmp_path)
    with np.load(tmp_path / 'axes.npz') as data:
        values = {k: data[k] for k in data.files if not k.startswith('source_')}
    values['counts'] = np.array([[3, 1], [6, 4], [0, 0]])
    values['count_mask'] = np.array([[True, False], [True, True], [False, False]])
    np.savez_compressed(tmp_path / 'axes.npz', **values)
    manifest.update(storage_format='npz', count_mask_kind='explicit', arrays_sha256=sha256(tmp_path / 'axes.npz'))
    path.write_text(json.dumps(manifest))
    with ObservationReader(path) as reader:
        np.testing.assert_array_equal(reader.read_mask(0, 2), values['count_mask'][:2])
        np.testing.assert_array_equal(reader.read_counts(0, 2).toarray(), values['counts'][:2])


def test_counts_must_be_integer_before_conversion(tmp_path):
    path, manifest = fixture(tmp_path)
    import h5py
    with h5py.File(tmp_path / 'counts.h5ad', 'r+') as f:
        values = f['X/data'][:].astype(float)
        values[0] = .5
        del f['X/data']
        f['X'].create_dataset('data', data=values)
    manifest['counts_sha256'] = sha256(tmp_path / 'counts.h5ad')
    path.write_text(json.dumps(manifest))
    with ObservationReader(path) as reader, pytest.raises(ValueError, match='integer counts'):
        reader.read_counts(0, 2)


def test_export_whitelist_and_standalone_probe(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    from bioalgo.sparse_inputs import export_sparse_candidate_inputs
    path, _ = fixture(tmp_path)
    target = export_sparse_candidate_inputs(path, tmp_path / 'workspace', block_rows=1)
    meta = json.loads(target.read_text())
    assert meta['input_format'] == 'bioalgo_csr_v1' and meta['shape'] == [3, 2]
    assert not list(target.parent.glob('*.h5ad'))
    with np.load(target.parent / 'axes.npz', allow_pickle=False) as axes:
        assert set(axes.files) == {'chromosomes', 'starts', 'ends', 'spot_ids', 'section_ids', 'gene_ids', 'reference_mask'}
    probe = Path(__file__).resolve().parents[1] / 'scripts/sparse_input_probe.py'
    subprocess.run([sys.executable, str(probe), '--input', str(target), '--output', str(tmp_path / 'probe')], check=True)
    np.testing.assert_array_equal(np.load(tmp_path / 'probe/gene_totals.npy'), [9, 5])


def test_sparse_export_never_turns_missing_counts_into_zero(tmp_path):
    from bioalgo.sparse_inputs import export_sparse_candidate_inputs
    path, manifest = fixture(tmp_path)
    with np.load(tmp_path / 'axes.npz') as data:
        values = {k: data[k] for k in data.files if not k.startswith('source_')}
    values['counts'] = np.array([[3, 1], [6, 4], [0, 0]])
    values['count_mask'] = np.array([[True, False], [True, True], [False, False]])
    np.savez_compressed(tmp_path / 'axes.npz', **values)
    manifest.update(storage_format='npz', count_mask_kind='explicit', arrays_sha256=sha256(tmp_path / 'axes.npz'))
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='missingness cannot become zero'):
        export_sparse_candidate_inputs(path, tmp_path / 'workspace')


def test_data_registry_discovers_verified_manifests_without_claiming_dna(tmp_path):
    from bioalgo.datasets import dataset_registry
    path, _ = fixture(tmp_path)
    result = inspect_observations(path, tmp_path / 'verification')
    folder = tmp_path / 'data/st_cnabench/observations/SPATCH_COAD'
    folder.mkdir(parents=True)
    record = {'id': 'fixture', 'platform': 'Xenium 5K', 'resolution': 'native', 'shape': [3, 2],
              'manifest': 'manifest.json', 'manifest_sha256': sha256(path), 'verification': 'verification/result.json'}
    (folder / 'catalog.json').write_text(json.dumps({'status': 'partial', 'datasets': [record]}))
    local = next(row for row in dataset_registry(tmp_path) if row['id'] == 'high_resolution_panel')['local_inputs']
    assert local['datasets'][0]['manifest'] == 'manifest.json'
    assert local['catalog_status'] == 'partial' and not local['independent_dna_truth_available']
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='receipt mismatch'):
        dataset_registry(tmp_path)


def test_data_registry_keeps_legacy_panel_until_qc100_is_complete(tmp_path):
    from bioalgo.datasets import dataset_registry
    path, _ = fixture(tmp_path)
    inspect_observations(path, tmp_path / 'verification')
    record = {'id': 'fixture', 'platform': 'Xenium 5K', 'resolution': 'native', 'shape': [3, 2],
              'manifest': 'manifest.json', 'manifest_sha256': sha256(path), 'verification': 'verification/result.json'}
    for name, status in [('SPATCH_COAD', 'complete'), ('SPATCH_COAD_QC100', 'partial')]:
        folder = tmp_path / 'data/st_cnabench/observations' / name
        folder.mkdir(parents=True)
        (folder / 'catalog.json').write_text(json.dumps({'status': status, 'datasets': [record]}))
    def selected():
        return next(row for row in dataset_registry(tmp_path) if row['id'] == 'high_resolution_panel')
    assert selected()['local_inputs']['variant'] == 'source_qc'
    qc = tmp_path / 'data/st_cnabench/observations/SPATCH_COAD_QC100/catalog.json'
    qc.write_text(json.dumps({'status': 'complete', 'datasets': [record], 'source_quality_policy': 'test QC100 fixture'}))
    result = selected()
    assert result['local_inputs']['variant'] == 'paper_qc100'
    assert len(result['local_input_variants']) == 2
    assert not result['local_inputs']['independent_dna_truth_available']
