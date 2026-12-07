import json
from pathlib import Path

import pytest

from bioalgo.benchmark_loh import evaluate_cn_loh
from bioalgo.real_benchmark import file_hash

ROOT = Path(__file__).resolve().parents[1]


def fixtures(tmp_path):
    vcf = tmp_path / 'truth.vcf'
    states = [(2, 0), (2, 1), (1, 0)]
    vcf.write_text('##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n' +
        ''.join(f'1\t{i*100000+100}\t.\tN\t<CNV>\t.\tPASS\tEND={i*100000+1100};TCN_EM={t};LCN_EM={m}\n' for i, (t, m) in enumerate(states)))
    meta = {'kind': 'matched_bulk_dna', 'dataset_id': 'fixture', 'patient_id': 'fixture',
        'pairing_source': 'Engineering fixture only', 'genome_build': 'GRCh38',
        'interval_convention': '1-based-inclusive', 'facets_vcf': vcf.name, 'sha256': file_hash(vcf)}
    truth = tmp_path / 'truth.json'
    truth.write_text(json.dumps(meta))
    table = tmp_path / 'loh.tsv'
    table.write_text('Chromosome\tStart\tEnd\tLOH_Status\n' +
        ''.join(f'1\t{i*100000+100}\t{i*100000+1100}\t{v}\n' for i, v in enumerate([.9, .1, .1])))
    prediction = tmp_path / 'prediction.json'
    prediction.write_text(json.dumps({'dataset_id': 'fixture', 'patient_id': 'fixture',
        'genome_build': 'GRCh38', 'interval_convention': '0-based-half-open',
        'event_definition': 'TCN=2 and LCN=0', 'signal_units': 'cn_loh_probability_or_fraction',
        'allele_evidence': 'Synthetic allele fixture; not biological evidence',
        'loh_profile': table.name, 'sha256': file_hash(table)}))
    return truth, prediction


def test_native_cn_loh_distinguishes_copy_neutral_from_deletion(tmp_path):
    truth, prediction = fixtures(tmp_path)
    result = evaluate_cn_loh(ROOT, {'Fixture': prediction}, truth, tmp_path / 'out')
    assert result['common_bins'] == 3 and result['common_truth_coverage'] == 1
    scores = {row['Metric']: row['Value'] for row in result['metrics']}
    assert scores['LOH_ROC_AUC'] == pytest.approx(1)
    assert scores['LOH_Max_F1'] == pytest.approx(1)
    import pandas as pd
    aligned = pd.read_csv(tmp_path / 'out/aligned_loh.tsv', sep='\t')
    assert aligned.GT_LOH_Status.tolist() == [1, 0, 0]


def test_rna_signal_cannot_be_claimed_as_loh(tmp_path):
    truth, prediction = fixtures(tmp_path)
    meta = json.loads(prediction.read_text())
    meta['signal_units'] = 'log2_relative_expression'
    prediction.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='allele evidence'):
        evaluate_cn_loh(ROOT, {'Fixture': prediction}, truth, tmp_path / 'out')


def test_loh_missing_truth_not_diploid_imputed(tmp_path):
    truth, prediction = fixtures(tmp_path)
    vcf = tmp_path / 'truth.vcf'
    vcf.write_text(vcf.read_text().replace('LCN_EM=0', 'LCN_EM=.'))
    meta = json.loads(truth.read_text())
    meta['sha256'] = file_hash(vcf)
    truth.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='impute'):
        evaluate_cn_loh(ROOT, {'Fixture': prediction}, truth, tmp_path / 'out')


def test_no_common_loh_bins_emits_no_default_score(tmp_path):
    truth, prediction = fixtures(tmp_path)
    table = tmp_path / 'loh.tsv'
    table.write_text('Chromosome\tStart\tEnd\tLOH_Status\n2\t100\t1100\t0.5\n')
    meta = json.loads(prediction.read_text())
    meta['sha256'] = file_hash(table)
    prediction.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='No common'):
        evaluate_cn_loh(ROOT, {'Fixture': prediction}, truth, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()
