import json
from pathlib import Path

import numpy as np
import pytest

from bioalgo.autonomous import check_candidate_code, real_domain_evidence
from bioalgo.autonomous_runtime import Journal, exclusive_run
from bioalgo.autonomous_inputs import prepare_dense_protocol
from bioalgo.observations import ObservationReader
from bioalgo.simulation import generate_world
from bioalgo.util import write_json


def test_journal_reuses_stage_and_detects_tampered_evidence(tmp_path):
    journal = Journal(tmp_path)
    def work(out):
        (out / 'evidence.txt').write_text('measured')
        return {'passed': False}
    assert journal.stage('check', {'candidate': 'a'}, work) == {'passed': False}
    assert journal.stage('check', {'candidate': 'a'}, lambda out: pytest.fail('reran')) == {'passed': False}
    with pytest.raises(ValueError, match='inputs changed'):
        journal.stage('check', {'candidate': 'b'}, work)
    (tmp_path / 'check/attempt-000/evidence.txt').write_text('invented')
    with pytest.raises(ValueError, match='artifact changed'):
        journal.stage('check', {'candidate': 'a'}, work)


def test_interrupted_jobs_cannot_be_implicitly_rerun(tmp_path):
    journal = Journal(tmp_path)
    def interrupted(out):
        write_json(out / 'jobs/job.json', {'status': 'running'})
        raise RuntimeError('interrupted')
    with pytest.raises(RuntimeError, match='interrupted'):
        journal.stage('check', {}, interrupted)
    with pytest.raises(RuntimeError, match='Unresolved candidate job'):
        journal.stage('check', {}, lambda out: pytest.fail('duplicate job'))


def test_exclusive_supervisor(tmp_path):
    with exclusive_run(tmp_path):
        with pytest.raises(RuntimeError, match='live supervisor'):
            with exclusive_run(tmp_path):
                pytest.fail('second supervisor entered')


def test_input_conversion_preserves_counts_masks_axes_and_is_readable(tmp_path):
    world = generate_world(tmp_path / 'source', 901, 'cna', n_spots=48, n_genes=120)
    protocol = {'datasets': [{'id': 'one', 'observation': world['observation_manifest']}]}
    write_json(tmp_path / 'protocol.json', protocol)
    result = prepare_dense_protocol(tmp_path, 'protocol.json', tmp_path / 'converted')
    converted = json.loads(Path(result['protocol']).read_text())['datasets'][0]['observation']
    with ObservationReader(converted) as new, ObservationReader(world['observation_manifest']) as old:
        assert new.shape == old.shape
        assert np.array_equal(new.read_counts(0, new.shape[0]).toarray(), old.read_counts(0, old.shape[0]).toarray())
        assert np.array_equal(new.axes['coordinates'], old.axes['coordinates'])
        assert np.array_equal(new.axes['reference_mask'], old.axes['reference_mask'])
    assert json.loads(Path(result['receipt']).read_text())['views'][0]['exact_counts_axes_masks_verified']
    with pytest.raises(ValueError, match='entry limit'):
        prepare_dense_protocol(tmp_path, 'protocol.json', tmp_path / 'too-large', maximum_entries=100)


@pytest.mark.parametrize('source,passed', [('x = 1\n', True), ('x =\n', False), ('import bioalgo\n', False), ('import subprocess\n', False)])
def test_candidate_screen_never_repairs_bytes(tmp_path, source, passed):
    path = tmp_path / 'candidate.py'
    path.write_text(source)
    assert check_candidate_code(path)['passed'] == passed
    assert path.read_text() == source


def test_real_domain_detects_same_size_replacement_of_difficult_bins(tmp_path):
    import pandas as pd
    base, comparison = tmp_path / 'base', tmp_path / 'comparison'
    base.mkdir(); comparison.mkdir()
    pd.DataFrame({'Chromosome': [1,1], 'Start': [0,100], 'End': [100,200]}).to_csv(base / 'aligned_cn.tsv', sep='\t', index=False)
    pd.DataFrame({'Chromosome': [1,1], 'Start': [0,200], 'End': [100,300]}).to_csv(comparison / 'aligned_cn.tsv', sep='\t', index=False)
    profiles = {}
    for name in ('baseline', 'candidate'):
        p = tmp_path / name
        p.mkdir()
        pd.DataFrame({'ID': ['g1','g2'], 'N_Called': [9,10], 'N_Eligible': [10,10]}).to_csv(p / 'profile.tsv',sep='\t',index=False)
        profiles[name] = {'profile': 'profile.tsv', 'genes_total': 3, 'spots_eligible': 10, '_profile_manifest': str(p / 'profile.json')}
    write_json(comparison / 'result.json', {'profiles': profiles})
    result = real_domain_evidence(base, comparison, 'baseline', 'candidate')
    assert not result['candidate_covers_baseline_domain']
    assert result['baseline_bin_count'] == result['shared_bin_count'] == 2
    assert result['baseline_bins_sha256'] != result['shared_bins_sha256']
    assert result['baseline_profile_call_coverage'] == .95
