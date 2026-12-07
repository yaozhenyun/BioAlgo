"""Small engineering fixtures for evidence gates; real source audits are separate."""
import json
from pathlib import Path

import pandas as pd
import pytest

from bioalgo import benchmark_published_loh as loh
from bioalgo.util import sha256

ROOT = Path(__file__).resolve().parents[1]


def fixture(tmp_path, monkeypatch):
    frame = pd.DataFrame({'BinID': ['chr1_' + str(i) for i in range(4)], 'Chromosome': ['1'] * 4,
        'Start': [0, 100000, 200000, 300000], 'End': [100000, 200000, 300000, 400000],
        'LOH_Status': [0, 1, 0, 1]})
    frame.to_csv(tmp_path / 'truth.tsv', sep='\t', index=False)
    frame.to_csv(tmp_path / 'pred.tsv', sep='\t', index=False)
    base = {'dataset_id': 'cHC-1L', 'patient_id': 'cHC-1', 'genome_build': 'GRCh38',
        'interval_convention': '0-based-half-open', 'bin_size': 100000, 'event_definition': 'TCN=2 and LCN=0'}
    truth = dict(base, truth_kind='published_dna_cn_loh_bins', source_table=loh.TABLE,
        source_table_sha256=loh.TABLE_SHA, source_archive_sha256=loh.ARCHIVE_SHA,
        loh_profile='truth.tsv', sha256=sha256(tmp_path / 'truth.tsv'))
    pred = dict(base, loh_profile='pred.tsv', sha256=sha256(tmp_path / 'pred.tsv'),
        signal_units='cn_loh_probability_or_fraction', allele_evidence='Engineering fixture only')
    for name, meta in [('truth', truth), ('pred', pred)]:
        (tmp_path / (name + '.json')).write_text(json.dumps(meta))
    original = loh.upstream
    monkeypatch.setattr(loh, 'upstream', lambda root: original(ROOT))
    monkeypatch.setattr(loh, 'published_loh_profiles', lambda *args: {'GT': frame})
    return tmp_path / 'truth.json', tmp_path / 'pred.json'


def change(path, **values):
    meta = json.loads(path.read_text())
    meta.update(values)
    path.write_text(json.dumps(meta))


def test_native_metrics_cli_and_separate_task(tmp_path, monkeypatch):
    truth, pred = fixture(tmp_path, monkeypatch)
    from bioalgo.cli import parser, dispatch
    args = parser().parse_args(['benchmark', 'published-cn-loh', '--profile', 'Fixture=' + str(pred),
        '--truth', str(truth), '--output', str(tmp_path / 'out')])
    result = dispatch(args, tmp_path)
    assert result['task'] == 'published_cn_loh'
    assert result['common_reference_coverage'] == 1
    assert len(result['metrics']) == 5
    assert all(r['Value'] == pytest.approx(1) for r in result['metrics'])


@pytest.mark.parametrize('changes,match', [({'patient_id': 'different'}, 'sample/build/event'),
    ({'genome_build': 'GRCh37'}, 'sample/build/event'),
    ({'event_definition': 'all LOH'}, 'sample/build/event'),
    ({'allele_evidence': ''}, 'allele evidence'),
    ({'signal_units': 'log2_relative_expression'}, 'allele evidence')])
def test_prediction_evidence_rejected(tmp_path, monkeypatch, changes, match):
    truth, pred = fixture(tmp_path, monkeypatch)
    change(pred, **changes)
    with pytest.raises(ValueError, match=match):
        loh.evaluate_published_loh(ROOT, {'Fixture': pred}, truth, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_truth_cannot_be_changed_even_with_updated_artifact_hash(tmp_path, monkeypatch):
    truth, pred = fixture(tmp_path, monkeypatch)
    table = tmp_path / 'truth.tsv'
    frame = pd.read_csv(table, sep='\t')
    frame.loc[0, 'LOH_Status'] = 1
    frame.to_csv(table, sep='\t', index=False)
    change(truth, sha256=sha256(table))
    with pytest.raises(AssertionError):
        loh.evaluate_published_loh(ROOT, {'Fixture': pred}, truth, tmp_path / 'out')


def test_missing_bins_preserve_coverage_and_suite_dispatch(tmp_path, monkeypatch):
    truth, pred = fixture(tmp_path, monkeypatch)
    table = tmp_path / 'pred.tsv'
    frame = pd.read_csv(table, sep='\t').iloc[:2]
    frame.to_csv(table, sep='\t', index=False)
    change(pred, sha256=sha256(table))
    from bioalgo.benchmark_suite import run_suite
    spec = tmp_path / 'spec.json'
    spec.write_text(json.dumps({'schema_version': '1.0', 'required_tasks': ['published_cn_loh'],
        'evaluations': [{'id': 'loh', 'task': 'published_cn_loh', 'truth': str(truth), 'inputs': {'Fixture': str(pred)}}]}))
    result = run_suite(ROOT, spec, tmp_path / 'out')
    assert result['status'] == 'completed'
    report = json.loads((tmp_path / 'out/loh/result.json').read_text())
    assert report['common_bins'] == 2
    assert report['common_reference_coverage'] == .5
    with pytest.raises(ValueError, match='Insufficient shared coverage'):
        loh.evaluate_published_loh(ROOT, {'Fixture': pred}, truth, tmp_path / 'stricter', minimum_coverage=.6)


def test_constant_prediction_keeps_undefined_correlations(tmp_path, monkeypatch):
    truth, pred = fixture(tmp_path, monkeypatch)
    table = tmp_path / 'pred.tsv'
    frame = pd.read_csv(table, sep='\t')
    frame.LOH_Status = 0
    frame.to_csv(table, sep='\t', index=False)
    change(pred, sha256=sha256(table))
    result = loh.evaluate_published_loh(ROOT, {'Fixture': pred}, truth, tmp_path / 'out')
    assert result['status'] == 'partial'
    assert result['unscored_methods'] == ['Fixture']
    assert {r['Metric'] for r in result['metrics'] if r['Value'] is None} == {'LOH_PCC', 'LOH_Spearman_CC'}


def test_published_crc_reference_tamper_rejected_before_scoring(tmp_path):
    from bioalgo.benchmark_clone_profiles import evaluate_clone_profiles
    base = ROOT / 'data/st_cnabench/references/published_clone_loh_figures_v2/SlideRNAseq_human_colon'
    if not base.exists():
        pytest.skip('Optional published data not prepared')
    meta = json.loads((base / 'GT/profile.json').read_text())
    table = pd.read_csv(base / 'GT/profile.tsv', sep='\t')
    table.loc[0, 'CN_Score'] += .01
    table.to_csv(tmp_path / 'truth.tsv', sep='\t', index=False)
    meta.update(clone_profiles='truth.tsv', sha256=sha256(tmp_path / 'truth.tsv'))
    truth = tmp_path / 'truth.json'
    truth.write_text(json.dumps(meta))
    with pytest.raises(AssertionError):
        evaluate_clone_profiles(ROOT, {'Method': base / 'Clonalscope-WGS/profile.json'}, truth, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_imported_loh_prediction_cannot_be_relabelled_or_modified(tmp_path, monkeypatch):
    truth, pred = fixture(tmp_path, monkeypatch)
    original = loh.published_loh_profiles(ROOT, 'cHC-1L', None)['GT']
    monkeypatch.setattr(loh, 'published_loh_profiles', lambda *args: {'GT': original, 'Fixture': original})
    change(pred, prediction_origin='published_figure_cn_loh', source_method_display='Fixture',
        source_table=loh.TABLE, source_table_sha256=loh.TABLE_SHA, source_archive_sha256=loh.ARCHIVE_SHA)
    table = tmp_path / 'pred.tsv'
    frame = pd.read_csv(table, sep='\t')
    frame['LOH_Status'] = frame['LOH_Status'].astype(float)
    frame.loc[0, 'LOH_Status'] = .25
    frame.to_csv(table, sep='\t', index=False)
    change(pred, sha256=sha256(table))
    with pytest.raises(AssertionError):
        loh.evaluate_published_loh(ROOT, {'Fixture': pred}, truth, tmp_path / 'out')


def test_registry_discovers_small_reference_without_claiming_counts(tmp_path):
    from bioalgo.datasets import dataset_registry
    folder = tmp_path / 'data/st_cnabench/references/published_clone_loh_figures_v2'
    folder.mkdir(parents=True)
    (folder / 'truth.json').write_text('{}')
    case = {'dataset_id': 'cHC-1L', 'reference': str(folder / 'truth.json'),
        'reference_sha256': sha256(folder / 'truth.json'), 'task': 'published_cn_loh', 'n_bins': 4}
    (folder / 'catalog.json').write_text(json.dumps({'status': 'verified', 'cases': [case]}))
    rows = dataset_registry(tmp_path)
    discovered = next(r for r in rows if r['id'] == 'hcc')['local_published_references'][0]
    assert discovered['task'] == 'published_cn_loh'
    assert discovered['raw_observations_available_from_this_reference'] is False
    (folder / 'truth.json').write_text('{"changed":true}')
    with pytest.raises(ValueError, match='manifest changed'):
        dataset_registry(tmp_path)
