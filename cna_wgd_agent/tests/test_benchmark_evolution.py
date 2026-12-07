import json
from pathlib import Path

import pytest

from bioalgo.benchmark_evolution import infer_evolution
from bioalgo.real_benchmark import file_hash

ROOT = Path(__file__).resolve().parents[1]


def profile(tmp_path, missing=False):
    table = tmp_path / 'profiles.tsv'
    rows = ['BinID\tClone_ID\tChromosome\tStart\tEnd\tCN_Score\n']
    for c, scores in {'C0': [0, 0, 0, 0], 'C1': [-1, 0, 1, 0], 'C2': [-1, -1, 1, 1]}.items():
        for i, score in enumerate(scores):
            if missing and c == 'C2' and i == 3:
                continue
            rows.append(f'b{i}\t{c}\t1\t{i*100000}\t{(i+1)*100000}\t{score}\n')
    table.write_text(''.join(rows))
    meta = {'clone_profiles': table.name, 'sha256': file_hash(table), 'dataset_id': 'fixture',
            'patient_id': 'fixture', 'clone_definition': 'Engineering fixture', 'binning_provenance': 'Four fixed synthetic bins',
            'genome_build': 'GRCh38', 'interval_convention': '0-based-half-open', 'signal_units': 'log2_relative_expression'}
    path = tmp_path / 'profile.json'
    path.write_text(json.dumps(meta))
    return path


@pytest.mark.parametrize('mode', ['parsimony', 'subset'])
def test_native_inference_retains_clones_without_accuracy_claim(tmp_path, mode):
    result = infer_evolution(ROOT, {'Fixture': profile(tmp_path)}, tmp_path / 'out', mode=mode)
    ids = {node['id'] for node in result['trees']['Fixture']['nodes']}
    assert {'C0', 'C1', 'C2'} <= ids
    assert result['tree_accuracy'] is None
    assert (tmp_path / 'out/result.json').is_file()


def test_missing_clone_bin_never_becomes_neutral(tmp_path):
    with pytest.raises(ValueError, match='neutral imputation'):
        infer_evolution(ROOT, {'Fixture': profile(tmp_path, missing=True)}, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()
