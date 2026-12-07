import gzip
from pathlib import Path

import pytest

from bioalgo.spacna_hcc_truth import CASES, NORMAL, WES_ROOT, inspect_facets, validate_rerun, vcf_header
from bioalgo.util import sha256


LENGTHS = {'1': 249250621, '2': 243199373}


def vcf(*, minor='.', total='3', start=10, end=20):
    return ('##fileformat=VCFv4.2\n##reference=hg19\n##purity=0.6\n##ploidy=2.4\n'
            '##contig=<ID=chr1,length=249250621>\n'
            '##cnv_facets.RCommand=Rscript cnv_facets.R --gbuild hg19\n'
            '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
            f'chr1\t{start}\t1\tN\t<CNV>\t.\tPASS\tEND={end};TCN_EM={total};LCN_EM={minor};NUM_MARK=30;NHET=20\n')


def test_missing_minor_remains_unknown_and_inclusive_length_is_explicit():
    qc, segments = inspect_facets(vcf(), LENGTHS)
    assert qc['covered_interval_bases'] == 11
    assert qc['missing_minor_copy_records'] == 1
    assert segments[0]['minor_copy'] is None
    assert segments[0]['start'] == 10
    assert any('POS=FACETS start+1' in value for value in qc['warnings'])


def test_true_zero_copy_is_retained_and_quantified():
    qc, segments = inspect_facets(vcf(total='0', minor='0'), LENGTHS)
    assert qc['zero_total_copy_records'] == 1
    assert qc['zero_total_copy_interval_bases'] == 11
    assert qc['zero_total_copy_fraction_of_covered_intervals'] == 1
    assert segments[0]['total_copy'] == 0


@pytest.mark.parametrize('defect', ['wrong_build', 'wrong_length', 'past_end', 'overlap', 'missing_total', 'nonfinite_purity', 'invalid_minor', 'marker_count'])
def test_invalid_scientific_or_coordinate_inputs_cannot_be_registered(defect):
    text = vcf()
    if defect == 'wrong_build':
        text = text.replace('##reference=hg19', '##reference=hg38')
    elif defect == 'wrong_length':
        text = text.replace('length=249250621', 'length=248956422')
    elif defect == 'past_end':
        text = vcf(end=249250622)
    elif defect == 'overlap':
        text += vcf(start=20, end=25).splitlines()[-1] + '\n'
    elif defect == 'missing_total':
        text = vcf(total='.')
    elif defect == 'nonfinite_purity':
        text = text.replace('##purity=0.6', '##purity=nan')
    elif defect == 'invalid_minor':
        text = vcf(minor='4')
    elif defect == 'marker_count':
        text = text.replace('NHET=20', 'NHET=31')
    with pytest.raises(ValueError):
        inspect_facets(text, LENGTHS)


def rerun_fixture(tmp_path):
    dataset = 'HCC-1L'
    directory, tumor = CASES[dataset]
    normal_path = f'{WES_ROOT}/{NORMAL}/{NORMAL}.bam'
    tumor_path = f'{WES_ROOT}/{tumor}/{tumor}.bam'
    pileup = tmp_path / 'facets' / directory / 'historical.csv.gz'
    log = tmp_path / 'facets/hg19_rerun' / (dataset + '.log')
    output = log.with_suffix('.vcf.gz')
    producer = tmp_path / 'metadata/cnv_facets.R'
    for path in (pileup, log, producer):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('test')
    log.write_text('Preprocessing sample\nProcessing sample\nFitting model\nWriting output\nR version 4.3.3\n')
    with gzip.open(output, 'wt') as handle:
        handle.write(vcf())
    run = {'dataset_id': dataset, 'exit_code': 0, 'started_at': '2026-10-12T00:00:00Z', 'finished_at': '2026-10-12T00:01:00Z',
           'argv': ['Rscript', 'cnv_facets.R', '--gbuild', 'hg19', '--nbhd-snp', '229', '--rnd-seed', normal_path + ' ' + tumor_path,
                    '--depth', '25', '4000', '--cval', '25', '150', '--pileup', '/wes/result_hg19/result_1l/.csv.gz']}
    for key, path in {'pileup': pileup, 'vcf': output, 'log': log, 'producer': producer}.items():
        run[key + '_sha256'] = sha256(path)
    header = {'reference': 'hg38', 'est_insert_size': '229.19',
              'cnv_facets.RCommand': f'R -t {tumor_path} -n {normal_path} -vcf /wes/vcf19/common_all_20180423_chr.vcf.gz -o old'}
    return dataset, run, header


def test_actual_computation_receipt_binds_old_pileup_and_original_seed(tmp_path):
    dataset, run, header = rerun_fixture(tmp_path)
    evidence = validate_rerun(run, dataset, tmp_path, header)
    assert evidence['nbhd_snp'] == 229
    assert evidence['random_seed'] == sum(map(ord, run['argv'][run['argv'].index('--rnd-seed') + 1]))


@pytest.mark.parametrize('defect', ['changed_seed', 'changed_build', 'changed_neighborhood', 'failed_execution', 'changed_source', 'changed_pairing', 'truncated_log'])
def test_reheader_or_unreproducible_rerun_is_rejected(tmp_path, defect):
    dataset, run, header = rerun_fixture(tmp_path)
    if defect in {'changed_seed', 'changed_build', 'changed_neighborhood'}:
        option = {'changed_seed': '--rnd-seed', 'changed_build': '--gbuild', 'changed_neighborhood': '--nbhd-snp'}[defect]
        run['argv'][run['argv'].index(option) + 1] = 'unapproved'
    elif defect == 'failed_execution':
        run['exit_code'] = 1
    elif defect == 'changed_source':
        (tmp_path / 'facets/result_1l/historical.csv.gz').write_text('altered')
    elif defect == 'changed_pairing':
        header['cnv_facets.RCommand'] = header['cnv_facets.RCommand'].replace('HRR172364', 'HRR172365')
    elif defect == 'truncated_log':
        log = tmp_path / 'facets/hg19_rerun/HCC-1L.log'
        log.write_text('Preprocessing sample\n')
        run['log_sha256'] = sha256(log)
    with pytest.raises(ValueError):
        validate_rerun(run, dataset, tmp_path, header)
