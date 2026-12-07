import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bioalgo.benchmark_grch37 import chromosome_info, reference_bins, reference_evidence
from bioalgo.real_benchmark import checked_facets_truth, evaluate_cna_profile, file_hash
from bioalgo.benchmark_segmentation import evaluate_segmentation

ROOT = Path(__file__).resolve().parents[1]


def fixture(tmp_path):
    vcf = tmp_path / 'truth.vcf'
    vcf.write_text('##fileformat=VCFv4.2\n##reference=hg19\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n' +
        ''.join(f'1\t{s}\t.\tN\t<CNV>\t.\tPASS\tEND={e};TCN_EM={cn};LCN_EM=.\n'
            for s, e, cn in [(1, 100000, 1), (100001, 200000, 2), (200001, 300000, 3)]))
    truth = tmp_path / 'truth.json'
    truth.write_text(json.dumps({'kind': 'matched_bulk_dna', 'dataset_id': 'fixture', 'patient_id': 'fixture',
        'pairing_source': 'engineering fixture only', 'genome_build': 'GRCh37', 'interval_convention': '1-based-inclusive',
        'facets_vcf': vcf.name, 'sha256': file_hash(vcf)}))
    profile = tmp_path / 'profile.tsv'
    pd.DataFrame([('1', s, s + 100000, f'g{i}', np.log2(cn / 2)) for i, (s, cn) in enumerate([(0, 1), (100000, 2), (200000, 3)])],
        columns=['Chromosome', 'Start', 'End', 'ID', 'CN_Score']).to_csv(profile, sep='\t', index=False)
    manifest = tmp_path / 'profile.json'
    manifest.write_text(json.dumps({'dataset_id': 'fixture', 'patient_id': 'fixture', 'genome_build': 'GRCh37',
        'interval_convention': '0-based-half-open', 'signal_units': 'log2_relative_expression', 'profile': profile.name, 'sha256': file_hash(profile)}))
    return truth, manifest


def test_reference_is_hg19_clips_final_bin_and_rejects_tampered_receipt(tmp_path):
    info, provenance = chromosome_info(ROOT)
    assert info['1'] == {'len': 249250621, 'cen': 125000000}
    bins, _ = reference_bins(ROOT, 100000)
    assert bins[bins.Chromosome == '1'].iloc[-1].End == 249250621
    assert provenance['genome_build'] == 'GRCh37'
    destination = tmp_path / 'data/st_cnabench/references/hg19_ucsc'
    shutil.copytree(ROOT / 'data/st_cnabench/references/hg19_ucsc', destination)
    (destination / 'hg19.chrom.sizes').write_text('chr1\t248956422\n')
    with pytest.raises(ValueError, match='hash'):
        reference_evidence(tmp_path)


def test_grch37_native_metrics_and_boundary_semantics(tmp_path):
    truth, profile = fixture(tmp_path)
    result = evaluate_cna_profile(ROOT, {'Fixture': profile}, truth, tmp_path / 'result')
    assert result['common_bins'] == 3 and result['common_truth_coverage'] == 1
    assert {row['Metric']: row['Value'] for row in result['metrics']}['PCC'] == pytest.approx(1)
    gt = pd.read_csv(tmp_path / 'result/GT_cna_profile_GT.tsv', sep='\t')
    assert gt.Start.tolist() == [0, 100000, 200000]
    assert 'LOH_Status' not in gt.columns
    assert result['reference']['genome_build'] == 'GRCh37'
    # Legacy callers must explicitly opt in before using a newly supported build.
    with pytest.raises(ValueError, match='supported genome'):
        checked_facets_truth(truth, require_minor=False)


def test_hg38_header_cannot_be_relabelled_grch37(tmp_path):
    truth, profile = fixture(tmp_path)
    vcf = tmp_path / 'truth.vcf'
    vcf.write_text(vcf.read_text().replace('reference=hg19', 'reference=hg38'))
    meta = json.loads(truth.read_text())
    meta['sha256'] = file_hash(vcf)
    truth.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='matching VCF reference'):
        evaluate_cna_profile(ROOT, {'Fixture': profile}, truth, tmp_path / 'result')


def test_explicit_truth_section_must_match_profile_section(tmp_path):
    truth, profile = fixture(tmp_path)
    tm, pm = json.loads(truth.read_text()), json.loads(profile.read_text())
    tm['section_id'], pm['section_id'] = 'HCC-1L', 'HCC-1T'
    truth.write_text(json.dumps(tm))
    profile.write_text(json.dumps(pm))
    with pytest.raises(ValueError, match='section mismatch'):
        evaluate_cna_profile(ROOT, {'Fixture': profile}, truth, tmp_path / 'result')


def test_grch37_segmentation_uses_correct_build_and_inclusive_conversion(tmp_path):
    truth, _ = fixture(tmp_path)
    table = tmp_path / 'segments.tsv'
    table.write_text('Unit\tChromosome\tStart\tEnd\nfixture\t1\t0\t100000\nfixture\t1\t200000\t300000\n')
    manifest = tmp_path / 'segments.json'
    manifest.write_text(json.dumps({'segments': table.name, 'sha256': file_hash(table), 'dataset_id': 'fixture',
        'patient_id': 'fixture', 'genome_build': 'GRCh37', 'interval_convention': '0-based-half-open',
        'segment_kind': 'called_cna_events', 'event_definition': 'fixture only', 'analysis_unit': 'section', 'eligible_units': ['fixture']}))
    result = evaluate_segmentation(ROOT, {'Fixture': manifest}, truth, tmp_path / 'result')
    assert result['metrics']['Fixture']['matching_rate'] == 1
    assert result['metrics']['Fixture']['mean_boundary_error'] == 0
    assert result['reference']['genome_build'] == 'GRCh37'
