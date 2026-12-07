"""Genome-boundary and missing-evidence fixtures; not biological validation."""
import importlib
from pathlib import Path

import pandas as pd
import pytest

from bioalgo.benchmark_clone_profiles import _read_profile, evaluate_clone_profiles
from bioalgo.benchmark_genomes import reference_bins, align_clones_to_reference
from bioalgo import benchmark_published_mouse as mouse
from bioalgo.real_benchmark import upstream
from bioalgo.util import read_json, write_json, sha256
from test_benchmark_clone_profiles import profile

ROOT = Path(__file__).resolve().parents[1]


def change(path, **values):
    meta = read_json(path)
    meta.update(values)
    write_json(path, meta)


def test_mm10_bounds_are_not_human_and_terminal_bin_is_clipped():
    bins, provenance = reference_bins(ROOT, 'GRCm38')
    assert provenance['reference_sha256'] == '55463d59f400b2c8260d100f4b521800ee773fa9711fe3f6dad9c7887db2574f'
    assert set(bins.Chromosome) == {str(c) for c in range(1, 20)} | {'X', 'Y'}
    assert bins[bins.Chromosome == '1'].End.max() == 195471971
    assert bins[bins.Chromosome == '19'].iloc[-1].End == 61431566
    assert (bins.End - bins.Start).max() == 100000


def test_wrong_reference_hash_cannot_be_relabelled_mm10(tmp_path):
    base = tmp_path / 'data/st_cnabench/references/mm10_ucsc'
    base.mkdir(parents=True)
    (base / 'mm10.chrom.sizes').write_text('chr1\t248956422\n')
    write_json(base / 'receipt.json', {'status': 'verified'})
    with pytest.raises(ValueError, match='Verified pinned UCSC'):
        reference_bins(tmp_path, 'GRCm38')


def test_explicit_mapping_matches_native_human_semantics(tmp_path):
    upstream(ROOT)
    truth = profile(tmp_path, 'truth', {'DNA': [-1, 0, 1, 0]}, truth=True)
    pred = profile(tmp_path, 'pred', {'RNA': [-1, 0, 1]})
    frames = {'GT': _read_profile(truth, truth=True)[1], 'Method': _read_profile(pred)[1]}
    bins, _ = reference_bins(ROOT, 'GRCh38')
    native = importlib.import_module('st_cnabench.evaluate.tasks.subclone_detection_in_slice.mapping').run_clonal_mapping(frames)
    explicit = align_clones_to_reference(frames, bins)
    keys = ['BinID', 'Clone_ID', 'Chromosome', 'Start', 'End', 'CN_Score']
    for method in frames:
        pd.testing.assert_frame_equal(native[method][keys].sort_values(keys[:2]).reset_index(drop=True),
            explicit[method][keys].sort_values(keys[:2]).reset_index(drop=True), check_dtype=False)


def test_true_log2_mm10_uses_native_pcc_and_f1(tmp_path):
    truth = profile(tmp_path, 'truth', {'DNA1': [-1, 0, 1], 'DNA2': [-1, 0, 1]}, truth=True)
    pred = profile(tmp_path, 'pred', {'RNA': [-1, 0, 1]})
    for path in (truth, pred):
        change(path, genome_build='GRCm38')
    result = evaluate_clone_profiles(ROOT, {'Method': pred}, truth, tmp_path / 'out')
    assert result['genome_reference']['assembly_alias'] == 'mm10'
    assert result['metrics']['Method']['native_mean_best_pcc'] == pytest.approx(1)
    assert result['metrics']['Method']['native_mean_best_max_f1'] == pytest.approx(1)


def test_human_mouse_mix_and_mouse_chr20_are_rejected(tmp_path):
    truth = profile(tmp_path, 'truth', {'DNA': [-1, 0, 1]}, truth=True)
    pred = profile(tmp_path, 'pred', {'RNA': [-1, 0, 1]})
    change(truth, genome_build='GRCm38')
    with pytest.raises(ValueError, match='sample or genome mismatch'):
        evaluate_clone_profiles(ROOT, {'Method': pred}, truth, tmp_path / 'out')
    change(pred, genome_build='GRCm38')
    meta = read_json(pred)
    path = pred.parent / meta['clone_profiles']
    table = pd.read_csv(path, sep='\t')
    table.Chromosome = '20'
    table.to_csv(path, sep='\t', index=False)
    change(pred, sha256=sha256(path))
    with pytest.raises(ValueError, match='Unsupported chromosome'):
        _read_profile(pred)


def fixture_mouse(tmp_path, monkeypatch):
    truth = profile(tmp_path, 'truth', {'DNA': [-1, 0, 1]}, truth=True)
    pred = profile(tmp_path, 'pred', {'RNA': [-1, 0, 1]})
    common = {'dataset_id': mouse.DATASET, 'patient_id': mouse.SUBJECT, 'genome_build': 'GRCm38',
        'signal_units': 'zscore_of_clone_cna_signal'}
    for path in (truth, pred):
        change(path, **common)
    change(truth, truth_kind='published_spatial_dna_clone_zscore', source_archive_sha256=mouse.ARCHIVE_SHA,
        source_tables=mouse.TABLES)
    original = _read_profile(truth, correlation_only=True)[1]
    monkeypatch.setattr(mouse, 'mouse_source_profiles', lambda *args: ({'GT': original}, {}))
    return truth, pred


def test_standardized_truth_cannot_enter_raw_log2_f1(tmp_path, monkeypatch):
    truth, pred = fixture_mouse(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='Independent DNA'):
        evaluate_clone_profiles(ROOT, {'Method': pred}, truth, tmp_path / 'wrong')
    result = mouse.evaluate_mouse_correlations(ROOT, {'Method': pred}, truth, tmp_path / 'right')
    assert result['metrics']['Method']['mean_best_pcc'] == pytest.approx(1)
    assert result['common_reference_coverage'] == 1
    assert 'f1' not in str(result['metrics']).lower()


def test_mouse_missing_bins_do_not_become_zero(tmp_path, monkeypatch):
    truth, pred = fixture_mouse(tmp_path, monkeypatch)
    path = tmp_path / 'pred.tsv'
    table = pd.read_csv(path, sep='\t').iloc[:2]
    table.to_csv(path, sep='\t', index=False)
    change(pred, sha256=sha256(path))
    with pytest.raises(ValueError, match='shared mouse reference coverage'):
        mouse.evaluate_mouse_correlations(ROOT, {'Method': pred}, truth, tmp_path / 'strict', minimum_coverage=1)
    result = mouse.evaluate_mouse_correlations(ROOT, {'Method': pred}, truth, tmp_path / 'permitted', minimum_coverage=.5)
    assert result['common_bins'] == 2 and result['common_reference_coverage'] == pytest.approx(2/3)


def test_mouse_truth_tamper_rejected_even_if_local_hash_updated(tmp_path, monkeypatch):
    truth, pred = fixture_mouse(tmp_path, monkeypatch)
    path = tmp_path / 'truth.tsv'
    frame = pd.read_csv(path, sep='\t')
    frame.loc[0, 'CN_Score'] = 1
    frame.to_csv(path, sep='\t', index=False)
    change(truth, sha256=sha256(path))
    with pytest.raises(AssertionError):
        mouse.evaluate_mouse_correlations(ROOT, {'Method': pred}, truth, tmp_path / 'out')


def test_constant_clone_keeps_missing_correlations(tmp_path, monkeypatch):
    truth, pred = fixture_mouse(tmp_path, monkeypatch)
    path = tmp_path / 'pred.tsv'
    frame = pd.read_csv(path, sep='\t')
    frame.CN_Score = 0
    frame.to_csv(path, sep='\t', index=False)
    change(pred, sha256=sha256(path))
    result = mouse.evaluate_mouse_correlations(ROOT, {'Method': pred}, truth, tmp_path / 'out')
    assert result['status'] == 'partial'
    assert result['metrics']['Method']['mean_best_pcc'] is None


def test_mouse_suite_and_ranking_dispatch(tmp_path, monkeypatch):
    from bioalgo.benchmark_suite import run_suite
    from bioalgo.benchmark_ranking import _values
    truth, pred = fixture_mouse(tmp_path, monkeypatch)
    spec = write_json(tmp_path / 'spec.json', {'schema_version': '1.0', 'required_tasks': ['published_mouse_clone_correlation'],
        'evaluations': [{'id': 'mouse', 'task': 'published_mouse_clone_correlation', 'truth': str(truth), 'inputs': {'Method': str(pred)}}]})
    suite = run_suite(ROOT, spec, tmp_path / 'suite')
    assert suite['status'] == 'completed'
    report = read_json(tmp_path / 'suite/mouse/result.json')
    assert _values(report, 'published_mouse_clone_correlation', 'mean_best_pcc', ['Method'], mouse.DATASET)['Method'] == pytest.approx(1)
