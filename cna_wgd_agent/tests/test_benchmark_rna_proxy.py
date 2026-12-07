"""Engineering fixtures only; none of these scores are real biological evidence."""
import json
from pathlib import Path

import pandas as pd
import pytest

from bioalgo import benchmark_rna_proxy as rna
from bioalgo.util import sha256

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    reference = pd.DataFrame({'Chromosome': ['1'] * 3, 'Start': [0, 100000, 200000],
        'End': [100000, 200000, 300000], 'BinID': ['chr1_0', 'chr1_1', 'chr1_2'],
        'Consensus_Call': [-1, 0, 1], 'Consensus_Label': ['loss', 'neutral_or_uncertain', 'gain']})
    reference.to_csv(tmp_path / 'reference.tsv', sep='\t', index=False)
    source = reference.rename(columns={'Chromosome': 'chromosome', 'Start': 'start', 'End': 'end',
        'BinID': 'bin_id', 'Consensus_Call': 'consensus_call', 'Consensus_Label': 'consensus_label'})
    source['component'] = 'consensus_gt_z1p0'
    source_dir = tmp_path / 'data/st_cnabench/paper_assets/source_tables'
    source_dir.mkdir(parents=True)
    name = 'Supplementary_Figure_11e_scRNA_consensus_gt_components.tsv'
    source.to_csv(source_dir / name, sep='\t', index=False)
    write(source_dir / 'catalog.json', {'status': 'verified', 'archive_sha256': 'fixture-archive',
          'files': [{'file': name, 'sha256': sha256(source_dir / name)}]})
    rm = {'kind': 'published_scrna_consensus', 'source_case': 'SPATCH_COAD', 'independent_dna_truth': False,
        'neutral_or_uncertain_is_confirmed_diploid': False, 'genome_build': 'GRCh38', 'bin_size': 100000,
        'interval_convention': '0-based-half-open', 'reference': 'reference.tsv', 'sha256': sha256(tmp_path / 'reference.tsv'),
        'source_archive_sha256': 'fixture-archive', 'source_tables': {name: sha256(source_dir / name)},
        'limitations': ['Engineering fixture; not a real reference']}
    write(tmp_path / 'reference.json', rm)
    source_mapping = tmp_path / 'mapping.txt'
    source_mapping.write_text('engineering source mapping')
    mapping = {'share_id': 'Pdrp2CtWvxT', 'mapping_sha256': sha256(source_mapping), 'source_sha256': 'fixture-source'}
    write(tmp_path / 'data/st_cnabench/aggregated/SPATCH_COAD/gene_mapping/catalog.json',
          {'status': 'mapping_verified', 'datasets': [mapping]})
    observation = {'origin': 'real', 'genome_build': 'GRCh38', 'fixture_only': True,
        'source_files': {'feature_mapping': {'path': 'mapping.txt', 'sha256': sha256(source_mapping)}}}
    write(tmp_path / 'observation.json', observation)
    digest = sha256(tmp_path / 'observation.json')
    write(tmp_path / 'verification.json', {'status': 'completed', 'manifest_sha256': digest})
    write(tmp_path / 'data/st_cnabench/observations/SPATCH_COAD/catalog.json', {'datasets': [
        {'id': 'fixture', 'platform': 'Xenium 5K', 'resolution': '32um', 'manifest': 'observation.json',
         'manifest_sha256': digest, 'verification': 'verification.json'}]})
    prediction = reference[['Chromosome', 'Start', 'End']].copy()
    prediction['CN_Score'] = [-1, 0, 1]
    prediction.to_csv(tmp_path / 'profile.tsv', sep='\t', index=False)
    pm = {'dataset_id': 'fixture', 'section_id': 'Pdrp2CtWvxT', 'genome_build': 'GRCh38',
        'interval_convention': '0-based-half-open', 'signal_units': 'log2_relative_expression',
        'observation_manifest_sha256': digest, 'profile': 'profile.tsv', 'sha256': sha256(tmp_path / 'profile.tsv')}
    write(tmp_path / 'profile.json', pm)
    return tmp_path / 'reference.json', tmp_path / 'profile.json'


def test_official_metrics_and_cli_preserve_proxy_scope(tmp_path, monkeypatch):
    ref, profile = fixture(tmp_path)
    original = rna.upstream
    monkeypatch.setattr(rna, 'upstream', lambda root: original(ROOT))
    from bioalgo.cli import parser, dispatch
    args = parser().parse_args(['benchmark', 'rna-proxy', '--profile', 'Fixture=' + str(profile),
                               '--reference', str(ref), '--output', str(tmp_path / 'result')])
    result = dispatch(args, tmp_path)
    assert result['common_bins'] == 3 and result['common_reference_coverage'] == 1
    assert next(x['Value'] for x in result['metrics'] if x['Metric'] == 'PCC') == pytest.approx(1)
    assert result['task'] == 'rna_proxy_profile' and result['independent_dna_truth'] is False
    assert result['overall_accuracy_score'] is None and 'uncertain' in result['zero_policy']


@pytest.mark.parametrize('field', ['independent_dna_truth', 'neutral_or_uncertain_is_confirmed_diploid'])
def test_refuses_reclassification_as_dna_or_confirmed_neutral(tmp_path, field):
    ref, _ = fixture(tmp_path)
    meta = json.loads(ref.read_text())
    meta[field] = True
    write(ref, meta)
    with pytest.raises(ValueError, match='uncertain zero semantics'):
        rna.checked_reference(ref)


def test_changed_reference_with_new_hash_still_rejected_against_publisher(tmp_path):
    ref, _ = fixture(tmp_path)
    meta, frame = rna.checked_reference(ref)
    frame.loc[0, ['Consensus_Call', 'Consensus_Label']] = [1, 'gain']
    with pytest.raises(ValueError, match='differs from published'):
        rna.verify_published_source(tmp_path, meta, frame)


def test_profile_cannot_change_input_or_source_case(tmp_path):
    _, profile = fixture(tmp_path)
    meta = json.loads(profile.read_text())
    meta['observation_manifest_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='provenance mismatch'):
        rna.checked_spatch_pairing(tmp_path, meta)
    meta['section_id'] = 'unrelated-patient'
    with pytest.raises(ValueError, match='registered SPATCH'):
        rna.checked_spatch_pairing(tmp_path, meta)


def test_suite_keeps_rna_proxy_separate_from_missing_dna(tmp_path, monkeypatch):
    ref, profile = fixture(tmp_path)
    original = rna.upstream
    monkeypatch.setattr(rna, 'upstream', lambda root: original(ROOT))
    write(tmp_path / 'suite.json', {'schema_version': '1.0', 'required_tasks': ['rna_proxy_profile', 'cna_profile'],
        'evaluations': [{'id': 'rna', 'task': 'rna_proxy_profile', 'inputs': {'Fixture': str(profile)}, 'truth': str(ref)},
                        {'id': 'dna', 'task': 'cna_profile', 'unavailable_reason': 'No DNA in fixture'}]})
    from bioalgo.benchmark_suite import run_suite
    result = run_suite(tmp_path, tmp_path / 'suite.json', tmp_path / 'suite-output')
    assert result['counts'] == {'blocked': 1, 'completed': 1}
    assert result['status'] == 'partial' and result['overall_accuracy_score'] is None
