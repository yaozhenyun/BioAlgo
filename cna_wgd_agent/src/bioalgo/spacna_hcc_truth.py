"""Bind verified HCC-1 region-matched WES reruns to spatial observations.

FACETS is a bulk DNA estimate. These references support section-level CNA
concordance, never spot labels, clone assignment, or historical WGD truth.
"""
from __future__ import annotations

from collections import Counter
import gzip
import math
from pathlib import Path
import re

from .real_benchmark import checked_facets_truth
from .util import read_json, sha256, write_json


CASES = {'HCC-1L': ('result_1l', 'HRR172364'), 'HCC-1T': ('result_1t', 'HRR172365')}
NORMAL = 'HRR172362'
WES_ROOT = '/srv/input-provider/spatial_cnv/data/hcc/HCC-1/wes/human.big.ac.cn/HRA000437'


def read_vcf(path):
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as handle:
            return handle.read()
    return path.read_text()


def vcf_header(text):
    result = {}
    for line in text.splitlines():
        if line.startswith('##') and '=' in line:
            key, value = line[2:].split('=', 1)
            if key not in {'contig', 'INFO', 'FILTER', 'ALT'} and key in result:
                raise ValueError('Duplicate FACETS scalar header: ' + key)
            result[key] = value
    return result


def inspect_facets(text, chromosome_lengths):
    """Validate emitted VCF coordinates and report estimation qualifications."""
    header = vcf_header(text)
    if header.get('fileformat') != 'VCFv4.2' or header.get('reference') != 'hg19':
        raise ValueError('A newly computed, explicit hg19 FACETS VCF is required')
    try:
        purity, ploidy = float(header['purity']), float(header['ploidy'])
    except (KeyError, ValueError) as exc:
        raise ValueError('FACETS purity and ploidy estimates required') from exc
    if not (math.isfinite(purity) and 0 < purity <= 1 and math.isfinite(ploidy) and ploidy > 0):
        raise ValueError('Invalid FACETS purity or ploidy estimate')
    declared = {}
    for line in text.splitlines():
        match = re.fullmatch(r'##contig=<ID=([^,]+),length=(\d+)>', line)
        if match:
            chrom = match[1].removeprefix('chr')
            if chrom in declared:
                raise ValueError('Duplicate FACETS contig declaration')
            declared[chrom] = int(match[2])
    segments, previous, states = [], {}, Counter()
    minor_missing = bases = markers = heterozygotes = few_heterozygotes = 0
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        fields = line.split('\t')
        if len(fields) != 8:
            raise ValueError('Malformed FACETS VCF record')
        info = dict(item.split('=', 1) for item in fields[7].split(';') if '=' in item)
        chrom = fields[0].removeprefix('chr')
        if chrom not in chromosome_lengths or declared.get(chrom) != chromosome_lengths[chrom]:
            raise ValueError('FACETS chromosome dictionary differs from verified GRCh37')
        try:
            start, end, total = int(fields[1]), int(info['END']), int(info['TCN_EM'])
            minor = None if info.get('LCN_EM') in {None, '.'} else int(info['LCN_EM'])
            nmark, nhet = int(info['NUM_MARK']), int(info['NHET'])
        except (KeyError, ValueError) as exc:
            raise ValueError('FACETS total copy, coordinates and marker counts must be known integers') from exc
        if not 1 <= start <= end <= chromosome_lengths[chrom] or start <= previous.get(chrom, 0):
            raise ValueError('Invalid, unsorted or overlapping FACETS intervals')
        if total < 0 or (minor is not None and not 0 <= minor <= total):
            raise ValueError('Invalid FACETS copy state')
        if nmark <= 0 or nhet < 0 or nhet > nmark:
            raise ValueError('Invalid FACETS marker counts')
        previous[chrom] = end
        length = end - start + 1
        bases += length
        markers += nmark
        heterozygotes += nhet
        minor_missing += minor is None
        few_heterozygotes += nhet < 15
        states[str(total)] += 1
        segments.append({'chromosome': chrom, 'start': start, 'end': end,
                         'total_copy': total, 'minor_copy': minor, 'num_mark': nmark, 'nhet': nhet})
    if not segments:
        raise ValueError('Empty FACETS segmentation')
    flags = header.get('emflags')
    warnings = [
        'Bulk FACETS copy states and purity/ploidy are model estimates, not independent per-spot labels.',
        'Region-matched adjacent tissue is not the same cells as the spatial assay.',
        'The producer emits POS=FACETS start+1; original VCF intervals are preserved without an undocumented shift.',
        'No historical WGD or clone-resolved truth is supplied.',
        'HCC-1L and HCC-1T are regions from one patient and must share the same data split.',
    ]
    if minor_missing:
        warnings.append(f'{minor_missing} segments lack minor-copy estimates; they remain unknown and are usable only for total-copy scoring.')
    if few_heterozygotes:
        warnings.append(f'{few_heterozygotes} segments have fewer than 15 heterozygous markers; retain the explicit marker counts for review.')
    if flags not in (None, '', '.', 'NA', '0'):
        warnings.append('FACETS reported emflags=' + flags)
    autosome_bases = sum(row['end'] - row['start'] + 1 for row in segments if row['chromosome'].isdigit())
    zero_copy = [row for row in segments if row['total_copy'] == 0]
    zero_bases = sum(row['end'] - row['start'] + 1 for row in zero_copy)
    zero_autosomal = [row for row in zero_copy if row['chromosome'].isdigit()]
    zero_autosomal_bases = sum(row['end'] - row['start'] + 1 for row in zero_autosomal)
    if zero_copy:
        warnings.append(f'{len(zero_copy)} segments ({zero_bases} interval bases) have total copy zero; the native score uses log2(max(TCN,0.1)/2), so review their influence on correlation.')
    if any(row['chromosome'] in {'X', 'Y'} for row in zero_copy):
        warnings.append('Sex-chromosome zero-copy calls require review of sex-specific baseline and heterozygosity; this does not establish complete chromosome loss.')
    return {'status': 'usable_for_matched_bulk_total_copy_concordance',
            'genome_build': 'GRCh37', 'purity': purity, 'ploidy': ploidy,
            'emflags': flags, 'emflags_absence_is_not_independent_quality_validation': True,
            'total_copy_records': len(segments), 'total_copy_states': dict(sorted(states.items())),
            'missing_minor_copy_records': minor_missing, 'segments_with_nhet_below_15': few_heterozygotes,
            'marker_count_sum': markers, 'heterozygous_marker_count_sum': heterozygotes,
            'covered_interval_bases': bases, 'autosomal_covered_interval_bases': autosome_bases,
            'zero_total_copy_records': len(zero_copy), 'zero_total_copy_interval_bases': zero_bases,
            'zero_total_copy_fraction_of_covered_intervals': zero_bases / bases,
            'zero_total_copy_autosomal_records': len(zero_autosomal),
            'zero_total_copy_autosomal_interval_bases': zero_autosomal_bases,
            'zero_total_copy_fraction_of_autosomal_covered_intervals': zero_autosomal_bases / autosome_bases if autosome_bases else None,
            'total_copy_scoring_policy': 'Preserve zero-copy calls; native ST-CNABench log2(max(TCN,0.1)/2) and total-copy event labels',
            'autosomal_covered_interval_fraction': autosome_bases / sum(v for k, v in chromosome_lengths.items() if k.isdigit()),
            'chromosomes_with_segments': sorted(previous, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x)),
            'warnings': warnings}, segments


def _argument(argv, name, count=1):
    if not isinstance(argv, list) or not all(isinstance(v, str) for v in argv) or argv.count(name) != 1:
        raise ValueError('Exactly one explicit rerun argument required: ' + name)
    index = argv.index(name)
    values = argv[index + 1:index + count + 1]
    if len(values) != count:
        raise ValueError('Missing rerun argument values: ' + name)
    return values[0] if count == 1 else values


def validate_rerun(run, dataset, source, historical_header):
    """Prove the new output came from a recorded computation on matching inputs."""
    source = Path(source)
    directory, tumor = CASES[dataset]
    raw = source / 'facets' / directory
    rerun = source / 'facets' / 'hg19_rerun'
    paths = {'pileup': raw / 'historical.csv.gz', 'vcf': rerun / (dataset + '.vcf.gz'),
             'log': rerun / (dataset + '.log'), 'producer': source / 'metadata/cnv_facets.R'}
    if run.get('dataset_id') != dataset or run.get('exit_code') != 0 or not run.get('started_at') or not run.get('finished_at'):
        raise ValueError('Successful dated FACETS execution receipt required')
    for key, path in paths.items():
        if sha256(path) != run.get(key + '_sha256'):
            raise ValueError('FACETS rerun input/output hash mismatch: ' + key)
    argv = run.get('argv')
    normal_path = f'{WES_ROOT}/{NORMAL}/{NORMAL}.bam'
    tumor_path = f'{WES_ROOT}/{tumor}/{tumor}.bam'
    expected_seed = normal_path + ' ' + tumor_path
    if (_argument(argv, '--gbuild') != 'hg19' or _argument(argv, '--nbhd-snp') != '229'
            or _argument(argv, '--rnd-seed') != expected_seed
            or _argument(argv, '--depth', 2) != ['25', '4000']
            or _argument(argv, '--cval', 2) != ['25', '150'] or '--unmatched' in argv or '-u' in argv):
        raise ValueError('Rerun changed unapproved FACETS model settings')
    if 'result_hg19/' + directory + '/.csv.gz' not in _argument(argv, '--pileup'):
        raise ValueError('Rerun does not use the historical GRCh37 SNP pileup')
    command = historical_header.get('cnv_facets.RCommand', '')
    if (f'-t {tumor_path} ' not in command or f'-n {normal_path} ' not in command
            or '/vcf19/common_all_20180423_chr.vcf.gz' not in command
            or int(float(historical_header.get('est_insert_size', 'nan'))) != 229):
        raise ValueError('Historical BAM pairing, GRCh37 SNP source, or insert size differs')
    log = paths['log'].read_text()
    if any(token not in log for token in ('Preprocessing sample', 'Processing sample', 'Fitting model', 'Writing output', 'R version')):
        raise ValueError('FACETS rerun log is missing computation or completed session information')
    new_header = vcf_header(read_vcf(paths['vcf']))
    if '--gbuild hg19' not in new_header.get('cnv_facets.RCommand', ''):
        raise ValueError('Output VCF does not record explicit hg19 computation')
    if historical_header.get('reference') == 'hg19':
        raise ValueError('Expected archived historical build-mismatched result')
    return {'files': {key: {'path': str(path.resolve()), 'sha256': sha256(path)} for key, path in paths.items()},
            'argv': argv, 'started_at': run['started_at'], 'finished_at': run['finished_at'],
            'exit_code': 0, 'random_seed': sum(map(ord, expected_seed)), 'nbhd_snp': 229,
            'normal_bam': normal_path, 'tumor_bam': tumor_path,
            'historical_header': {k: historical_header.get(k) for k in ('reference', 'purity', 'ploidy', 'est_insert_size', 'cnv_facets.RCommand')},
            'new_command': new_header.get('cnv_facets.RCommand')}


def prepare_hcc_truth(root, source, observations, pairing_path, output):
    root, source, observations, pairing_path, output = map(Path, (root, source, observations, pairing_path, output))
    if output.exists():
        raise FileExistsError('Fresh HCC truth destination required')
    pairing = read_json(pairing_path)
    if pairing.get('status') != 'verified':
        raise ValueError('Verified official region/patient pairing required')
    metadata_sources = pairing.get('metadata_sources', [])
    if not metadata_sources:
        raise ValueError('Official sample-pairing source files required')
    for evidence in metadata_sources:
        evidence_path = (root / evidence['path']).resolve()
        if not evidence_path.is_relative_to(root.resolve()) or sha256(evidence_path) != evidence.get('sha256'):
            raise ValueError('Official sample-pairing source hash mismatch')
    from .benchmark_grch37 import chromosome_info
    info, build_provenance = chromosome_info(root)
    lengths = {k: v['len'] for k, v in info.items()}
    receipt_path = source / 'facets/hg19_rerun/run.json'
    receipt = read_json(receipt_path)
    if receipt.get('genome_build') != 'GRCh37' or receipt.get('status') != 'completed':
        raise ValueError('Explicit GRCh37 execution receipt required')
    runs = receipt.get('runs', [])
    acquisition_path = source / 'acquisition.json'
    acquisition = read_json(acquisition_path)
    if acquisition.get('status') != 'verified':
        raise ValueError('Verified source acquisition required')
    acquired = {row['path']: row for row in acquisition.get('files', [])}
    prepared = []
    for dataset, (directory, tumor) in CASES.items():
        matches = [row for row in pairing.get('cases', []) if row.get('dataset_id') == dataset]
        matching_runs = [row for row in runs if row.get('dataset_id') == dataset]
        if len(matches) != 1 or len(matching_runs) != 1:
            raise ValueError('Unique official pairing and FACETS execution required: ' + dataset)
        match = matches[0]
        if (match.get('wes_tumor_accession') != tumor or match.get('wes_normal_accession') != NORMAL
                or match.get('patient_id') != 'HCC-1' or match.get('individual_accession') != 'HRI077812'
                or not match.get('source_url')):
            raise ValueError('HCC-1 region-matched WES accession differs')
        for relative in [f'facets/{directory}/historical.vcf.gz', f'facets/{directory}/historical.csv.gz', 'metadata/cnv_facets.R']:
            if relative not in acquired or sha256(source / relative) != acquired[relative].get('sha256'):
                raise ValueError('Archived FACETS source not verified: ' + relative)
        historical_header = vcf_header(read_vcf(source / 'facets' / directory / 'historical.vcf.gz'))
        execution = validate_rerun(matching_runs[0], dataset, source, historical_header)
        text = read_vcf(source / 'facets/hg19_rerun' / (dataset + '.vcf.gz'))
        qc, segments = inspect_facets(text, lengths)
        observation = observations / dataset / 'manifest.json'
        om = read_json(observation)
        if om.get('id') != dataset or om.get('genome_build') != 'GRCh37' or not om.get('real_data'):
            raise ValueError('HCC observation identity/build differs')
        from .observations import ObservationReader
        with ObservationReader(observation) as observed:
            if set(map(str, observed.axes['chromosomes'])) - {str(c) for c in range(1, 23)}:
                raise ValueError('HCC primary benchmark must retain only autosomal genes')
            if dataset not in set(map(str, observed.axes['section_ids'])):
                raise ValueError('HCC target section missing from observation axes')
        old_purity, old_ploidy = float(historical_header['purity']), float(historical_header['ploidy'])
        qc['historical_build_mismatched_comparison'] = {'historical_purity': old_purity, 'historical_ploidy': old_ploidy,
            'purity_difference': qc['purity'] - old_purity, 'ploidy_difference': qc['ploidy'] - old_ploidy,
            'historical_result_used_as_truth': False}
        prepared.append((dataset, match, text, execution, qc, segments, observation))
    output.mkdir(parents=True)
    cases = []
    for dataset, match, text, execution, qc, segments, observation in prepared:
        vcf_path = output / (dataset + '.facets.hg19.vcf')
        vcf_path.write_text(text)
        qc_path = write_json(output / (dataset + '.qc.json'), {**qc, 'segments': segments})
        truth = {'kind': 'matched_bulk_dna', 'dataset_id': dataset, 'patient_id': 'HCC-1', 'section_id': dataset,
            'genome_build': 'GRCh37', 'interval_convention': '1-based-inclusive', 'facets_vcf': vcf_path.name,
            'sha256': sha256(vcf_path), 'pairing_source': match['source_url'],
            'pairing': match, 'pairing_configuration': str(pairing_path.resolve()), 'pairing_configuration_sha256': sha256(pairing_path),
            'source_acquisition': str(acquisition_path.resolve()), 'source_acquisition_sha256': sha256(acquisition_path),
            'execution_receipt': str(receipt_path.resolve()), 'execution_receipt_sha256': sha256(receipt_path),
            'observation_manifest': str(observation.resolve()), 'observation_manifest_sha256': sha256(observation),
            'reference_scope': 'Patient- and region-matched adjacent-tissue bulk WES FACETS total-copy estimates',
            'primary_scoring_chromosomes': [str(c) for c in range(1, 23)],
            'sex_chromosome_policy': 'Preserved in source VCF but excluded from autosomal RNA/DNA primary comparison',
            'reference_provenance': build_provenance, 'execution': execution,
            'missing_minor_copy_records': qc['missing_minor_copy_records'], 'total_copy_records': qc['total_copy_records'],
            'qc_file': qc_path.name, 'qc_sha256': sha256(qc_path), 'qc_status': qc['status'],
            'per_spot_truth_available': False, 'clone_truth_available': False, 'wgd_truth_available': False,
            'limitations': qc['warnings']}
        path = write_json(output / (dataset + '.truth.json'), truth)
        checked_facets_truth(path, require_minor=False, supported_builds=('GRCh38', 'GRCh37'))
        cases.append({'dataset_id': dataset, 'patient_id': 'HCC-1', 'truth': str(path.resolve()),
            'truth_sha256': sha256(path), 'observation_manifest_sha256': sha256(observation),
            'purity': qc['purity'], 'ploidy': qc['ploidy'], 'segments': qc['total_copy_records'],
            'missing_minor_copy_records': qc['missing_minor_copy_records'], 'qc_status': qc['status']})
    catalog = {'status': 'verified', 'scope': 'Two regions from one patient, matched bulk DNA CNA concordance only',
        'independent_patient_count': 1, 'matched_tumor_section_count': 2, 'normal_reference_section': 'HCC-1N',
        'cases': cases, 'genome_build': 'GRCh37', 'wgd_truth_available': False, 'per_spot_truth_available': False,
        'genotype_identity_fingerprint_performed': False,
        'limitations': ['Official metadata verifies patient/region pairing; no genotype concordance test between assays was performed.',
                       'BAM alignment is GRCh37; a spatial GRCh37 annotation is used, without liftOver of DNA segments.',
                       'FACETS was recomputed using explicit hg19, retaining original SNP pileup, neighborhood, random seed and model settings.']}
    write_json(output / 'catalog.json', catalog)
    return catalog
