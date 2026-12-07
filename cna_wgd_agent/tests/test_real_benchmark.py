"""Engineering fixtures only: these tests do not constitute real-data validation."""
import json
from pathlib import Path

import numpy as np
import pytest

from bioalgo.real_benchmark import checked_artifact, evaluate_cna_profile, export_profile, file_hash

ROOT = Path(__file__).resolve().parents[1]


def fixture_files(tmp_path):
    # Three known states in three non-boundary 100 kb bins; exact matching scores.
    vcf = tmp_path / 'fixture.vcf'
    vcf.write_text('##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n' +
                   ''.join(f'1\t{s}\t.\tN\t<CNV>\t.\tPASS\tEND={s+1000};TCN_EM={cn};LCN_EM=1\n'
                           for s, cn in [(100, 1), (100100, 2), (200100, 3)]))
    truth = {'kind': 'matched_bulk_dna', 'dataset_id': 'fixture', 'patient_id': 'test-patient',
             'pairing_source': 'engineering fixture; not a patient result', 'genome_build': 'GRCh38',
             'interval_convention': '1-based-inclusive', 'facets_vcf': vcf.name, 'sha256': file_hash(vcf)}
    tm = tmp_path / 'truth.json'
    tm.write_text(json.dumps(truth))
    profile = tmp_path / 'profile.tsv'
    profile.write_text('Chromosome\tStart\tEnd\tID\tCN_Score\n' +
                       ''.join(f'1\t{s}\t{s+1000}\tg{i}\t{np.log2(cn/2)}\n'
                               for i, (s, cn) in enumerate([(100, 1), (100100, 2), (200100, 3)])))
    meta = {'dataset_id': 'fixture', 'patient_id': 'test-patient', 'genome_build': 'GRCh38',
            'interval_convention': '0-based-half-open', 'signal_units': 'log2_relative_expression',
            'profile': profile.name, 'sha256': file_hash(profile)}
    pm = tmp_path / 'profile.json'
    pm.write_text(json.dumps(meta))
    return tm, pm


def test_official_profile_scores_perfect_fixture(tmp_path):
    truth, profile = fixture_files(tmp_path)
    result = evaluate_cna_profile(ROOT, {'Fixture': profile}, truth, tmp_path / 'eval')
    assert result['common_bins'] == 3
    assert result['common_truth_coverage'] == 1
    values = {row['Metric']: row['Value'] for row in result['metrics']}
    assert values['PCC'] == pytest.approx(1)
    assert values['Gain_AUC'] == pytest.approx(1)
    assert values['Loss_AUC'] == pytest.approx(1)
    assert 'oracle' in result['threshold_policy']


def test_pairing_mismatch_rejected(tmp_path):
    truth, profile = fixture_files(tmp_path)
    meta = json.loads(profile.read_text())
    meta['patient_id'] = 'different-patient'
    profile.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='sample/build mismatch'):
        evaluate_cna_profile(ROOT, {'Fixture': profile}, truth, tmp_path / 'eval')
    assert not (tmp_path / 'eval').exists()


def test_missing_copy_state_not_imputed(tmp_path):
    truth, profile = fixture_files(tmp_path)
    vcf = tmp_path / 'fixture.vcf'
    vcf.write_text(vcf.read_text().replace('TCN_EM=1', 'TCN_EM=.'))
    meta = json.loads(truth.read_text())
    meta['sha256'] = file_hash(vcf)
    truth.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='impute'):
        evaluate_cna_profile(ROOT, {'Fixture': profile}, truth, tmp_path / 'eval')


def test_total_copy_track_accepts_unknown_minor_without_emitting_loh(tmp_path):
    import pandas as pd
    from bioalgo.real_benchmark import checked_facets_truth
    truth, profile = fixture_files(tmp_path)
    vcf = tmp_path / 'fixture.vcf'
    vcf.write_text(vcf.read_text().replace('LCN_EM=1', 'LCN_EM=.'))
    meta = json.loads(truth.read_text())
    meta['sha256'] = file_hash(vcf)
    truth.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='impute'):
        checked_facets_truth(truth)  # Strict allele-aware default is unchanged.
    result = evaluate_cna_profile(ROOT, {'Fixture': profile}, truth, tmp_path / 'total')
    assert result['common_bins'] == 3
    assert {r['Metric']: r['Value'] for r in result['metrics']}['PCC'] == pytest.approx(1)
    assert 'LOH_Status' not in pd.read_csv(tmp_path / 'total/GT_cna_profile_GT.tsv', sep='\t').columns


def test_changed_profile_rejected(tmp_path):
    _, profile = fixture_files(tmp_path)
    (tmp_path / 'profile.tsv').write_text('changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        checked_artifact(profile, 'profile')


def test_multiple_methods_use_shared_bin_intersection(tmp_path):
    truth, profile = fixture_files(tmp_path)
    meta = json.loads(profile.read_text())
    reduced = tmp_path / 'reduced.tsv'
    reduced.write_text('\n'.join((tmp_path / 'profile.tsv').read_text().splitlines()[:3]) + '\n')
    meta.update(profile=reduced.name, sha256=file_hash(reduced))
    second = tmp_path / 'second.json'
    second.write_text(json.dumps(meta))
    result = evaluate_cna_profile(ROOT, {'Full': profile, 'Reduced': second}, truth, tmp_path / 'eval')
    assert result['method_bins'] == {'Full': 3, 'Reduced': 2}
    assert result['common_bins'] == 2
    assert result['common_truth_coverage'] == pytest.approx(2/3)


def test_export_excludes_calibration_and_uncalled_values(tmp_path):
    import pandas as pd
    common = dict(spot_ids=np.array(['ref', 'a', 'b']), section_ids=np.array(['s'] * 3),
                  gene_ids=np.array(['g1', 'g2', 'g3']), chromosomes=np.array(['1'] * 3),
                  starts=np.array([0, 100, 200]), ends=np.array([50, 150, 250]))
    np.savez(tmp_path / 'obs.npz', **common, counts=np.ones((3, 3), int),
             reference_mask=np.array([True, False, False]), count_mask=np.ones((3, 3), bool))
    np.savez(tmp_path / 'pred.npz', **common,
             relative_cna=np.array([[999, 999, 999], [1, 999, 999], [3, 6, 999]], float),
             callable_mask=np.array([[True]*3, [True, False, False], [True, True, False]]))
    om = tmp_path / 'observation.json'
    pm = tmp_path / 'prediction.json'
    om.write_text(json.dumps({'id': 'fixture', 'arrays_file': 'obs.npz', 'real_data': True,
                             'genome_build': 'GRCh38'}))
    pm.write_text(json.dumps({'observation_id': 'fixture', 'arrays_file': 'pred.npz',
                             'genome_build': 'GRCh38', 'signal_units': 'log2_relative_expression',
                             'interval_convention': '0-based-half-open'}))
    result = export_profile(om, pm, tmp_path / 'export', patient_id='test', section_id='s')
    frame = pd.read_csv(tmp_path / 'export/profile.tsv', sep='\t')
    assert frame['CN_Score'].tolist() == [2, 6]
    assert frame['N_Called'].tolist() == [2, 1]
    assert result['genes_total'] == 3 and result['genes_retained'] == 2
    assert result['spots_eligible'] == 2
    with pytest.raises(ValueError, match='No non-calibration'):
        export_profile(om, pm, tmp_path / 'wrong-section', patient_id='test', section_id='missing')
