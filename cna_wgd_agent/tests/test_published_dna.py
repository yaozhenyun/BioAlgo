"""Engineering fixtures for published-reference interfaces, not real-data scores."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bioalgo import benchmark_published_dna as dna
from bioalgo.util import sha256

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path, normal=False):
    dataset = 'HCC-3N' if normal else 'HCC-2T'
    source_name, patient, _ = dna.CASES[dataset]
    frame = pd.DataFrame({'BinID': ['chr1_0', 'chr1_1', 'chr1_2'], 'Chromosome': ['1'] * 3,
        'Start': [0, 100000, 200000], 'End': [100000, 200000, 300000], 'Signal': [0, 0, 0] if normal else [-1, 0, 1]})
    frame.to_csv(tmp_path / 'reference.tsv', sep='\t', index=False)
    source = frame.rename(columns={'BinID': 'bin_id', 'Chromosome': 'chromosome', 'Start': 'start', 'End': 'end', 'Signal': 'value'})
    source['method'] = 'GT'
    source['track'] = 'CNA'
    base = tmp_path / 'data/st_cnabench/paper_assets/source_tables'
    base.mkdir(parents=True)
    source.to_csv(base / source_name, sep='\t', index=False)
    write(base / 'catalog.json', {'status': 'verified', 'archive_sha256': dna.ARCHIVE_SHA,
        'files': [{'file': source_name, 'sha256': sha256(base / source_name)}]})
    meta = {'dataset_id': dataset, 'patient_id': patient, 'genome_build': 'GRCh38', 'bin_size': 100000,
        'interval_convention': '0-based-half-open', 'reference': 'reference.tsv', 'sha256': sha256(tmp_path / 'reference.tsv'),
        'kind': 'published_normal_tissue_reference' if normal else 'published_bulk_dna_zscore',
        'source_table': source_name, 'source_table_sha256': sha256(base / source_name),
        'source_archive_sha256': dna.ARCHIVE_SHA, 'expected_log2_baseline': 0.0}
    write(tmp_path / 'reference.json', meta)
    pred = frame.rename(columns={'Signal': 'CN_Score'})
    pred['CN_Score'] = [1, 1, 1] if normal else [-2, 2, 6]
    pred.to_csv(tmp_path / 'profile.tsv', sep='\t', index=False)
    pm = {'dataset_id': dataset, 'patient_id': patient, 'genome_build': 'GRCh38',
        'interval_convention': '0-based-half-open', 'profile': 'profile.tsv', 'sha256': sha256(tmp_path / 'profile.tsv'),
        'signal_units': 'log2_relative_expression', 'prediction_origin': 'engineering_fixture'}
    write(tmp_path / 'profile.json', pm)
    return tmp_path / 'reference.json', tmp_path / 'profile.json'


def pinned_upstream(monkeypatch):
    original = dna.upstream
    monkeypatch.setattr(dna, 'upstream', lambda root: original(ROOT))


def test_correlation_invariant_to_positive_scaling_and_shift(tmp_path, monkeypatch):
    ref, profile = fixture(tmp_path)
    pinned_upstream(monkeypatch)
    result = dna.evaluate_published_dna(tmp_path, {'Fixture': profile}, ref, tmp_path / 'result')
    assert result['common_reference_coverage'] == 1
    assert {r['Metric'] for r in result['metrics']} == {'PCC', 'Spearman_CC'}
    assert all(r['Value'] == pytest.approx(1) for r in result['metrics'])
    assert result['overall_accuracy_score'] is None


def test_normal_rmse_preserves_constant_offset_and_zero(tmp_path, monkeypatch):
    ref, profile = fixture(tmp_path, normal=True)
    pinned_upstream(monkeypatch)
    from bioalgo.cli import parser, dispatch
    args = parser().parse_args(['benchmark', 'normal-rmse', '--profile', 'Fixture=' + str(profile),
        '--truth', str(ref), '--output', str(tmp_path / 'result')])
    result = dispatch(args, tmp_path)
    assert result['metrics'][0]['Value'] == pytest.approx(1)
    common = pd.DataFrame({'GT_Score': [0, 0], 'Zero_CN_Score': [0, 0]})
    assert dna.score_aligned(common, ['Zero'], normal=True)[0]['Value'] == 0


def test_normal_rmse_rejects_figure_zscore_even_if_units_relabeled(tmp_path, monkeypatch):
    ref, profile = fixture(tmp_path, normal=True)
    pinned_upstream(monkeypatch)
    meta = json.loads(profile.read_text())
    meta['prediction_origin'] = 'published_figure_zscore'
    write(profile, meta)
    with pytest.raises(ValueError, match='cannot recover amplitude'):
        dna.evaluate_published_dna(tmp_path, {'Fixture': profile}, ref, tmp_path / 'result', normal=True)
    assert not (tmp_path / 'result').exists()


def test_missing_bins_do_not_become_zero_rmse(tmp_path, monkeypatch):
    ref, profile = fixture(tmp_path, normal=True)
    pinned_upstream(monkeypatch)
    data = pd.read_csv(tmp_path / 'profile.tsv', sep='\t').iloc[:1]
    data['CN_Score'] = 0
    data.to_csv(tmp_path / 'profile.tsv', sep='\t', index=False)
    meta = json.loads(profile.read_text())
    meta['sha256'] = sha256(tmp_path / 'profile.tsv')
    write(profile, meta)
    with pytest.raises(ValueError, match='coverage'):
        dna.evaluate_published_dna(tmp_path, {'Fixture': profile}, ref, tmp_path / 'result', normal=True)


def test_sample_mismatch_and_modified_source_rejected(tmp_path, monkeypatch):
    ref, profile = fixture(tmp_path)
    pinned_upstream(monkeypatch)
    meta = json.loads(profile.read_text())
    meta['patient_id'] = 'other-patient'
    write(profile, meta)
    with pytest.raises(ValueError, match='sample/build mismatch'):
        dna.evaluate_published_dna(tmp_path, {'Fixture': profile}, ref, tmp_path / 'result')
    source = tmp_path / 'data/st_cnabench/paper_assets/source_tables' / dna.CASES['HCC-2T'][0]
    source.write_text(source.read_text() + '\n')
    with pytest.raises(ValueError, match='publisher source'):
        dna.evaluate_published_dna(tmp_path, {'Fixture': profile}, ref, tmp_path / 'result')


def test_constant_signal_correlation_is_undefined():
    common = pd.DataFrame({'GT_Score': [-1, 0, 1], 'Fixture_CN_Score': [0, 0, 0]})
    assert all(r['Value'] is None for r in dna.score_aligned(common, ['Fixture'], normal=False))


def test_shifted_bins_are_rejected():
    bins = pd.DataFrame({'BinID': ['chr1_0'], 'Chromosome': ['1'], 'Start': [0], 'End': [100000]})
    frame = bins.assign(Signal=0)
    frame.loc[0, 'Start'] = 1
    with pytest.raises(ValueError, match='coordinates'):
        dna.validate_bins(frame, bins, 'Signal')
