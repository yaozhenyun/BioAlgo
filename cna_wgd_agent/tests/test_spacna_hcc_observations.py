import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.io import mmwrite

from bioalgo.observations import ObservationReader
from bioalgo.spacna_hcc_observations import internal_reference, gene_annotation, select_genes, prepare_hcc
from bioalgo.util import sha256, write_json


def test_internal_reference_joins_barcodes_then_checks_zero_based_indices(tmp_path):
    labels = tmp_path / 'labels.tsv'
    labels.write_text('b\tunknown\na\tnormal\n')
    indices = tmp_path / 'normal.csv'
    indices.write_text('0\n')
    assert internal_reference(['a', 'b'], labels, indices).tolist() == [True, False]
    indices.write_text('1\n')
    with pytest.raises(ValueError, match='alignment mismatch'):
        internal_reference(['a', 'b'], labels, indices)


def test_gencode_mapping_strips_version_converts_coordinates_and_excludes_ambiguity(tmp_path):
    gtf = tmp_path / 'genes.gtf.gz'
    with gzip.open(gtf, 'wt') as stream:
        stream.write('chr1\tx\tgene\t1\t10\t.\t+\t.\tgene_id "ENSG1.2";\n'
                     'chr2\tx\tgene\t8\t20\t.\t+\t.\tgene_id "ENSG2.3";\n'
                     'chr3\tx\tgene\t9\t20\t.\t+\t.\tgene_id "ENSG2.4";\n')
    mapping = gene_annotation(gtf)
    genes, decisions = select_genes([[g, g, 'Gene Expression'] for g in ['ENSG1', 'ENSG2']], [3, 4], mapping)
    assert genes.tolist() == [0] and decisions[0]['start'] == 0
    assert decisions[1]['decision'] == 'ambiguous_genomic_mapping'


def test_sparse_preparation_keeps_all_counts_and_separates_T_and_N_planes(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    for section, counts in [('HCC-1L', [[1, 2], [3, 4]]), ('HCC-1T', [[5, 6], [7, 8]]), ('HCC-1N', [[9, 10], [11, 12]])]:
        base = source / section
        (base / 'filtered_feature_bc_matrix').mkdir(parents=True)
        (base / 'spatial').mkdir()
        for name, text in [('features.tsv.gz', 'ENSG2\tB\tGene Expression\nENSG1\tA\tGene Expression\n'), ('barcodes.tsv.gz', 'a\nb\n')]:
            with gzip.open(base / 'filtered_feature_bc_matrix' / name, 'wt') as stream:
                stream.write(text)
        with gzip.open(base / 'filtered_feature_bc_matrix/matrix.mtx.gz', 'wb') as stream:
            mmwrite(stream, sparse.coo_matrix(counts, dtype=np.int64))
        (base / 'spatial/tissue_positions_list.csv').write_text('b,1,0,1,20,200\na,1,0,0,10,100\n')
        (base / 'spatial/tissue_hires_image.png').write_bytes(b'fixture retained without image decoding')
        write_json(base / 'spatial/scalefactors_json.json', {'tissue_hires_scalef': .5})
    (source / 'HCC-1L/annotation.txt').write_text('b\tunknown\na\tnormal\n')
    (source / 'HCC-1L/normal.csv').write_text('0\n')
    (source / 'HCC-1T/normal.csv').write_text('2\n3\n')
    write_json(source / 'acquisition.json', {'status': 'verified', 'files': [
        {'path': p.relative_to(source).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha256(p)} for p in sorted(source.rglob('*')) if p.is_file()]})
    gtf = tmp_path / 'genes.gtf.gz'
    with gzip.open(gtf, 'wt') as stream:
        stream.write('chr1\tx\tgene\t1\t10\t.\t+\t.\tgene_id "ENSG1.2";\n'
                     'chr2\tx\tgene\t8\t20\t.\t+\t.\tgene_id "ENSG2.3";\n')
    monkeypatch.setattr('bioalgo.spacna_hcc_observations.GENCODE_SHA', sha256(gtf))
    result = prepare_hcc(tmp_path, source, tmp_path / 'prepared', gtf)
    assert result['status'] == 'verified'
    with ObservationReader(tmp_path / 'prepared/HCC-1L/manifest.json') as obs:
        assert obs.axes['spot_ids'].tolist() == ['a', 'b']
        assert obs.manifest['morphology_kind'] == 'actual_he'
    with ObservationReader(tmp_path / 'prepared/HCC-1T/manifest.json') as obs:
        assert obs.shape == (4, 2)
        assert obs.axes['spot_ids'].tolist() == ['HCC-1T:a', 'HCC-1T:b', 'HCC-1N:a', 'HCC-1N:b']
        assert obs.axes['section_ids'].tolist() == ['HCC-1T', 'HCC-1T', 'HCC-1N', 'HCC-1N']
        assert obs.axes['reference_mask'].tolist() == [False, False, True, True]
        np.testing.assert_array_equal(obs.axes['coordinates'], [[100, 10], [200, 20], [100, 10], [200, 20]])
        np.testing.assert_array_equal(obs.read_counts(0, 4).toarray(), [[7, 5], [8, 6], [11, 9], [12, 10]])
        assert obs.manifest['morphology_kind'] == 'absent'
        assert obs.manifest['genome_build'] == 'GRCh37'
        assert not {'clone_labels', 'tumor_label'} & obs.axes.keys()
    with pytest.raises(FileExistsError):
        prepare_hcc(tmp_path, source, tmp_path / 'prepared', gtf)
