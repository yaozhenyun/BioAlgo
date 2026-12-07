import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location('spatch_genes', Path(__file__).resolve().parents[1] / 'scripts/plan_spatch_gene_mapping.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_authoritative_id_does_not_fall_back_to_symbol_and_controls_excluded():
    a = ('ENSG0001', '1', 10, 20)
    rows, selected = module.map_features(pd.DataFrame(
        {'gene_ids': ['ENSG0999', 'ENSG0001.3', 'NegativeControl'],
         'feature_types': ['Gene Expression', 'Gene Expression', 'Negative Control Probe']},
        index=['A', 'different_symbol', 'A']), {'ENSG0001': {a}}, {'A': {a}})
    assert [r['status'] for r in rows] == ['unmapped_or_non_autosomal', 'included', 'non_gene_expression']
    assert [r['source_index'] for r in selected] == [1]


def test_ambiguous_symbols_and_duplicate_target_genes_excluded():
    a, b = ('ENSG0001', '1', 10, 20), ('ENSG0002', '2', 10, 20)
    rows, selected = module.map_features(pd.DataFrame(index=['A', 'AliasA', 'Ambig', 'B']),
        {}, {'A': {a}, 'AliasA': {a}, 'Ambig': {a, b}, 'B': {b}})
    assert [r['status'] for r in rows] == ['duplicate_target_gene', 'duplicate_target_gene', 'ambiguous_annotation', 'included']
    assert [r['gene_id'] for r in selected] == ['ENSG0002']


def test_annotation_coordinates_autosomes_and_numeric_sort(tmp_path):
    annotation = tmp_path / 'genes.tsv'
    annotation.write_text('10\t4\t6\tTEN\tENSG0010\n2\t1\t5\tTWO\tENSG0002\nX\t1\t5\tSEX\tENSG0023\n')
    ids, symbols = module.annotation_maps(annotation)
    rows, selected = module.map_features(pd.DataFrame(index=['TEN', 'SEX', 'TWO']), ids, symbols)
    assert [r['source_index'] for r in selected] == [2, 0]
    assert [(r['start'], r['end']) for r in selected] == [(0, 5), (3, 6)]
    assert rows[1]['status'] == 'unmapped_or_non_autosomal'
