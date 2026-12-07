import json
from pathlib import Path

import pytest

from bioalgo.benchmark_clone_profiles import evaluate_clone_profiles
from bioalgo.real_benchmark import file_hash

ROOT = Path(__file__).resolve().parents[1]


def profile(tmp_path, name, clones, *, truth=False, offset=0):
    table = tmp_path / f'{name}.tsv'
    rows = ['BinID\tClone_ID\tChromosome\tStart\tEnd\tCN_Score\n']
    for clone, values in clones.items():
        for i, value in enumerate(values):
            if value is not None:
                rows.append(f'b{i}\t{clone}\t1\t{offset+i*100000}\t{offset+(i+1)*100000}\t{value}\n')
    table.write_text(''.join(rows))
    meta = {'clone_profiles': table.name, 'sha256': file_hash(table), 'dataset_id': 'fixture',
            'patient_id': 'fixture', 'clone_definition': 'Engineering fixture only',
            'binning_provenance': 'Synthetic fixed bins', 'genome_build': 'GRCh38',
            'interval_convention': '0-based-half-open', 'signal_units': 'log2_relative_expression'}
    if truth:
        meta.update(truth_kind='independent_dna_clone_profiles', pairing_source='Engineering fixture',
                    dna_assay='Synthetic fixture, not biological evidence', signal_units='log2_copy_ratio',
                    copy_ratio_baseline='Diploid 2', normal_clone_ids=[])
    manifest = tmp_path / f'{name}.json'
    manifest.write_text(json.dumps(meta))
    return manifest


def test_native_best_matching_reuses_prediction_and_reports_coverage(tmp_path):
    truth = profile(tmp_path, 'truth', {'DNA1': [-1, 0, 1, 0, 1], 'DNA2': [-1, 0, 1, 0, 1]}, truth=True)
    pred = profile(tmp_path, 'pred', {'RNA7': [-1, 0, 1, 0]})
    result = evaluate_clone_profiles(ROOT, {'Method': pred}, truth, tmp_path / 'out')
    assert result['status'] == 'completed'
    assert result['n_shared_bins'] == 4
    assert result['coverage']['GT']['DNA1']['retained_bin_fraction'] == .8
    scores = result['metrics']['Method']
    assert scores['native_mean_best_pcc'] == pytest.approx(1)
    assert scores['native_mean_best_max_f1'] == pytest.approx(1)
    assert [row['best_pcc_prediction'] for row in scores['per_truth_clone']] == ['RNA7', 'RNA7']
    assert (tmp_path / 'out/Method.pcc.tsv').is_file()


def test_constant_profiles_preserve_undefined_correlations(tmp_path):
    truth = profile(tmp_path, 'truth', {'DNA': [-1, 0, 1, 0]}, truth=True)
    pred = profile(tmp_path, 'pred', {'RNA': [0, 0, 0, 0]})
    result = evaluate_clone_profiles(ROOT, {'Method': pred}, truth, tmp_path / 'out')
    assert result['status'] == 'partial'
    assert result['metrics']['Method']['native_mean_best_pcc'] is None
    assert result['metrics']['Method']['n_truth_clones_with_defined_pcc'] == 0


def test_rna_proxy_cannot_become_dna_truth(tmp_path):
    truth = profile(tmp_path, 'truth', {'Proxy': [-1, 0, 1]})
    with pytest.raises(ValueError, match='Independent DNA'):
        evaluate_clone_profiles(ROOT, {'Method': truth}, truth, tmp_path / 'out')


def test_missing_values_cannot_become_neutral(tmp_path):
    truth = profile(tmp_path, 'truth', {'DNA': [-1, 0, 1]}, truth=True)
    pred = profile(tmp_path, 'pred', {'A': [-1, 0, 1], 'B': [-1, None, 1]})
    with pytest.raises(ValueError, match='neutral imputation'):
        evaluate_clone_profiles(ROOT, {'Method': pred}, truth, tmp_path / 'out')


def test_disjoint_profiles_cannot_get_default_score(tmp_path):
    truth = profile(tmp_path, 'truth', {'DNA': [-1, 0, 1]}, truth=True)
    pred = profile(tmp_path, 'pred', {'RNA': [-1, 0, 1]}, offset=1000000)
    with pytest.raises(ValueError, match='No common bins'):
        evaluate_clone_profiles(ROOT, {'Method': pred}, truth, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_sample_mismatch_rejected(tmp_path):
    truth = profile(tmp_path, 'truth', {'DNA': [-1, 0, 1]}, truth=True)
    pred = profile(tmp_path, 'pred', {'RNA': [-1, 0, 1]})
    meta = json.loads(pred.read_text())
    meta['patient_id'] = 'different'
    pred.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='sample or genome mismatch'):
        evaluate_clone_profiles(ROOT, {'Method': pred}, truth, tmp_path / 'out')


def test_suite_dispatches_genomic_view(tmp_path):
    from bioalgo.benchmark_suite import run_suite
    truth = profile(tmp_path, 'truth', {'DNA': [-1, 0, 1]}, truth=True)
    pred = profile(tmp_path, 'pred', {'RNA': [-1, 0, 1]})
    spec = tmp_path / 'suite.json'
    spec.write_text(json.dumps({'schema_version': '1.0', 'required_tasks': ['subclone_genomic_profile'],
        'evaluations': [{'id': 'genomic', 'task': 'subclone_genomic_profile',
                         'inputs': {'Method': pred.name}, 'truth': truth.name}]}))
    result = run_suite(ROOT, spec, tmp_path / 'out')
    assert result['status'] == 'completed'
    report = tmp_path / 'out' / result['evaluations'][0]['result']
    assert file_hash(report) == result['evaluations'][0]['result_sha256']
