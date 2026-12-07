import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.io import mmwrite

from bioalgo.datasets import BENCH_COMMIT, P6_URL, dataset_registry
from bioalgo.observations import ObservationReader
from bioalgo.p6_observations import align_source_rows, checked_sources, prepare_full_p6, select_genes
from bioalgo.util import read_json, sha256, write_json


def positions():
    return pd.DataFrame({'barcode': ['b', 'a'], 'in_tissue': [1, 1],
        'pxl_col_in_fullres': [20., 10.], 'pxl_row_in_fullres': [2., 1.]})


def labels():
    return pd.DataFrame({'Barcode': ['b', 'a'], 'tumor_normal': ['tumor', 'normal']})


def test_barcode_join_and_pixel_axis_order():
    coords, tissue, refs = align_source_rows(['a', 'b'], positions(), labels())
    np.testing.assert_array_equal(coords, [[10, 1], [20, 2]])
    assert tissue.all() and refs.tolist() == [True, False]


@pytest.mark.parametrize('defect', ['duplicate', 'missing', 'unknown_label', 'nan', 'bad_tissue'])
def test_bad_coordinates_or_calibration_rejected(defect):
    pos, lab = positions(), labels()
    if defect == 'duplicate':
        pos.loc[0, 'barcode'] = 'a'
    elif defect == 'missing':
        lab = lab.iloc[:1]
    elif defect == 'unknown_label':
        lab.loc[0, 'tumor_normal'] = 'possibly_normal'
    elif defect == 'nan':
        pos.loc[0, 'pxl_col_in_fullres'] = np.nan
    else:
        pos.loc[0, 'in_tissue'] = 2
    with pytest.raises(ValueError):
        align_source_rows(['a', 'b'], pos, lab)


def test_gene_selection_no_size_cap_and_no_guessing(tmp_path):
    annotation = tmp_path / 'annotation.tsv'
    annotation.write_text('b\t2\t11\t20\na\t1\t1\t5\namb\t1\t1\t5\namb\t1\t9\t10\nx\tX\t1\t5\nz\t1\t2\t3\n')
    features = [[g, g, 'Gene Expression'] for g in ['b', 'a', 'amb', 'x', 'z', 'missing', 'dup', 'dup']]
    selected, records = select_genes(features, np.array([1, 1, 1, 1, 0, 1, 1, 1]), annotation)
    assert selected.tolist() == [1, 0]  # Low-expression mapped genes are not capped or dropped.
    assert records[1]['start'] == 0
    assert [r['decision'] for r in records[2:]] == ['ambiguous_genomic_mapping', 'non_autosomal',
        'unexpressed_in_retained_tissue', 'unmapped_gene_id', 'duplicate_source_gene_id', 'duplicate_source_gene_id']


def fixture_sources(root):
    base = root / 'data/P6_vis_rep1'
    section = base / 'acquired/P6_vis/P6_vis_rep1'
    section.mkdir(parents=True)
    for name, text in [('features.tsv.gz', 'b\tB\tGene Expression\na\tA\tGene Expression\n'),
                       ('barcodes.tsv.gz', 'a\nb\n')]:
        with gzip.open(section / name, 'wt') as stream:
            stream.write(text)
    with gzip.open(section / 'matrix.mtx.gz', 'wb') as stream:
        mmwrite(stream, sparse.coo_matrix([[1, 2], [3, 4]], dtype=np.int64))
    positions().to_csv(section / 'tissue_positions.csv', index=False)
    labels().to_csv(section / 'metadata_P6_vis_rep1_tumor_normal.tsv', sep='\t', index=False)
    write_json(section / 'scalefactors_json.json', {'tissue_hires_scalef': 1.})
    (section / 'tissue_hires_image.png').write_bytes(b'opaque preverified image fixture, not decoded')
    write_json(base / 'acquisition.json', {'status': 'completed', 'url': P6_URL, 'benchmark_commit': BENCH_COMMIT,
        'files': [{'path': str(p.relative_to(base)).replace('/', '\\'), 'size': p.stat().st_size, 'sha256': sha256(p)} for p in section.iterdir()]})
    annotation = root / f'external/ST-CNABench-{BENCH_COMMIT}/refs/hg38_genome_info/hg38_genes_simple.txt'
    annotation.parent.mkdir(parents=True)
    annotation.write_text('b\t2\t11\t20\na\t1\t1\t5\n')
    write_json(root / 'data/st_cnabench/upstream.json', {'files': [
        {'path': 'refs/hg38_genome_info/hg38_genes_simple.txt', 'sha256': sha256(annotation)}]})
    return section


def test_complete_sparse_preparation_and_discovery(tmp_path):
    fixture_sources(tmp_path)
    output = tmp_path / 'data/st_cnabench/observations/P6_vis_rep1_full'
    result = prepare_full_p6(tmp_path, output)
    assert result['prepared_shape'] == [2, 2] and result['total_counts'] == 10
    assert result['excluded_spots'] == 0 and result['calibration_references'] == 1
    with ObservationReader(output / 'manifest.json') as reader:
        np.testing.assert_array_equal(reader.read_counts(0, 2).toarray(), [[3, 1], [4, 2]])
        assert reader.axes['spot_ids'].tolist() == ['a', 'b']
        assert reader.axes['reference_mask'].tolist() == [True, False]
        assert not {'tumor_label', 'clone_labels'} & reader.axes.keys()
    rows = dataset_registry(tmp_path)
    p6 = next(r for r in rows if r['id'] == 'P6_vis_rep1')
    assert p6['preferred_input'] == 'P6_vis_rep1_full'
    assert not p6['local_inputs'][0]['independent_dna_truth_available']
    with pytest.raises(FileExistsError):
        prepare_full_p6(tmp_path, output)
    write_json(output / 'verification/result.json', {'status': 'completed'})
    with pytest.raises(ValueError, match='receipt mismatch'):
        dataset_registry(tmp_path)


def test_changed_download_rejected(tmp_path):
    section = fixture_sources(tmp_path)
    (section / 'barcodes.tsv.gz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='source changed'):
        checked_sources(tmp_path)
