import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('paper_rna', Path(__file__).resolve().parents[1] / 'scripts/prepare_spatch_rna_consensus.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    raw = pd.DataFrame({'component': ['consensus_gt_z1p0'] * 3, 'bin_id': ['chr1_0', 'chr1_1', 'chr1_2'],
        'chromosome': ['1'] * 3, 'start': [0, 100000, 200000], 'end': [100000, 200000, 300000],
        'consensus_call': [-1, 0, 1], 'consensus_label': ['loss', 'neutral_or_uncertain', 'gain']})
    bins = raw[['bin_id', 'chromosome', 'start', 'end']].rename(columns={
        'bin_id': 'BinID', 'chromosome': 'Chromosome', 'start': 'Start', 'end': 'End'})
    return raw, bins


def test_preserves_uncertain_zero_and_checks_display_subset():
    raw, bins = fixture()
    canonical = module.consensus_table(raw, bins)
    assert canonical['Consensus_Label'].tolist() == ['loss', 'neutral_or_uncertain', 'gain']
    display = raw.iloc[[0, 2]].copy()
    display['component'] = 'consensus_gt'
    display['value'] = [-4, 4]
    assert module.verify_display(canonical, display) == 2
    display['value'] = [4, 4]
    with pytest.raises(ValueError, match='colors disagree'):
        module.verify_display(canonical, display)


@pytest.mark.parametrize('column,value', [('start', 1), ('end', 99999), ('bin_id', 'chr1_999')])
def test_rejects_shifted_or_mismatched_coordinates(column, value):
    raw, bins = fixture()
    raw.loc[0, column] = value
    with pytest.raises(ValueError, match='coordinates'):
        module.consensus_table(raw, bins)


def test_rejects_relabeled_uncertain_and_duplicate_bins():
    raw, bins = fixture()
    raw.loc[1, 'consensus_label'] = 'diploid'
    with pytest.raises(ValueError, match='label disagreement'):
        module.consensus_table(raw, bins)
    raw, bins = fixture()
    with pytest.raises(ValueError, match='Duplicate'):
        module.consensus_table(pd.concat([raw, raw.iloc[[0]]]), bins)
