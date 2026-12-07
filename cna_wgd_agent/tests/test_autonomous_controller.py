"""Controller integration with explicit API/execution fixtures and REAL gates.

The fixtures below are not scientific evidence. They replace expensive model
and Docker operations, but do not mock qualification decisions, syntax checks,
the durable journal, real-domain construction, source hashes, or release logic.
"""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bioalgo import autonomous
from bioalgo.autonomous_gates import DEFAULT_SCENARIOS
from bioalgo.evaluators.e1 import paper_profile_metrics
from bioalgo.provider import ProviderError
from bioalgo.util import read_json, sha256, write_json


@dataclass
class WorkerFixtureResult:
    workspace: str
    artifacts: list
    backend: str = 'explicit-fixture'
    session_id: str = 'explicit-fixture'
    text: str = 'No live model used'
    audit: dict | None = None


class ControllerHarness:
    def __init__(self, tmp_path, monkeypatch, modes, *, real_export_failure=False, review_modes=None):
        from bioalgo import autonomous_inputs, autonomous_semantics, real_execution, real_benchmark, workers
        self.root, self.modes = tmp_path, list(modes)
        self.model_calls, self.applications, self.batches = [], [], []
        self.release_applications = []
        self.capability_calls = 0
        self.generated_sources = []
        self.real_export_failure = real_export_failure
        self.review_modes = list(review_modes or [])
        baseline = tmp_path / 'baseline.py'
        baseline.write_text('# Explicit test baseline; never a scientific candidate\nfixture_mode = "baseline"\n')
        self.config = {'execution_backend': 'container', 'max_rounds': len(modes),
            'real_benchmark_protocol': 'source-protocol.json', 'candidate_io_contract': 'npz_v1',
            'baseline': {'id': 'pooled-v4-1', 'origin': 'external_baseline',
                'code_artifact': str(baseline), 'code_sha256': sha256(baseline), 'io_contract': 'npz_v1'},
            'execution_limits': {'memory_limit': '8g', 'cpu_limit': 1}}
        self.protocol = {'image': 'sha256:' + 'a' * 64, 'timeout_seconds': 60,
            'datasets': [{'id': 'P6', 'patient_id': 'P6', 'section_id': 'rep1',
                'observation': str(tmp_path / 'observations.json'),
                'evaluations': [{'task': 'cna_profile', 'truth': str(tmp_path / 'truth.json')}]}]}

        class ProviderFixture:
            configured = True
            model = 'explicit-fixture'
            base_url = 'https://example.invalid'

            def summary(inner):
                return {'fixture_only': True, 'request_count': len(self.model_calls)}

            def capability_check(inner):
                self.capability_calls += 1
                return {'supported': True, 'backend': 'explicit-fixture'}

        class WorkerFixture:
            def __init__(inner, *args, **kwargs):
                pass

            def run(inner, role, prompt, workspace, *, required_artifacts, initial_files=None, evidence=None):
                self.model_calls.append({'role': role, 'prompt': prompt, 'initial_files': initial_files})
                out = Path(workspace) / 'session'
                out.mkdir(parents=True)
                for name, text in (initial_files or {}).items():
                    (out / name).write_text(text)
                if role == 'developer':
                    mode = self.modes[len([c for c in self.model_calls if c['role'] == 'developer']) - 1]
                    if mode == 'timeout':
                        raise ProviderError('timeout', 'Explicit simulated generation timeout')
                    source = 'def broken(:\n' if mode == 'syntax' else (
                        '# Explicit API fixture source; not an algorithm\nfixture_mode = ' + repr(mode) + '\n')
                    (out / 'candidate.py').write_text(source)
                    self.generated_sources.append((str(out / 'candidate.py'), source))
                    (out / 'design.md').write_text('Explicit fixture design, not research evidence.')
                elif role == 'code_reviewer':
                    review_index = len([c for c in self.model_calls if c['role'] == 'code_reviewer']) - 1
                    review_mode = self.review_modes[review_index] if review_index < len(self.review_modes) else 'valid'
                    if review_mode in ('timeout', 'authentication'):
                        raise ProviderError(review_mode, 'Explicit simulated reviewer ' + review_mode)
                    if review_mode == 'invalid_json':
                        (out / 'review.json').write_text('{"blockers":')
                    elif review_mode == 'invalid_schema':
                        write_json(out / 'review.json', {'blockers': 'wrong type', 'recommendations': []})
                    else:
                        write_json(out / 'review.json', {'blockers': [], 'recommendations': [], 'rationale': 'Fixture only'})
                elif role == 'researcher':
                    (out / 'evidence.md').write_text('Explicit test fixture; no source or scientific claims.')
                else:
                    (out / 'analysis.md').write_text('Explicit development failure analysis fixture.')
                artifacts = [{'path': str(out / name), 'sha256': sha256(out / name)} for name in required_artifacts]
                if role == 'developer' and mode == 'source_digest_mismatch':
                    artifacts[0]['sha256'] = '0' * 64
                return WorkerFixtureResult(str(out), artifacts)

        def snapshot(root, out):
            path = write_json(out / 'snapshot.json', {'test_fixture': True})
            return {'manifest': str(path)}, [path]

        def prepare(root, source, out, **kwargs):
            out.mkdir(parents=True)
            path = write_json(out / 'protocol.json', self.protocol)
            return {'protocol': str(path)}

        def frozen(root, path):
            return {'protocol': read_json(path), 'files': {str(path): sha256(path)}}

        def verify(frozen):
            for path, digest in frozen['files'].items():
                if sha256(path) != digest:
                    raise ValueError('Frozen test protocol changed')

        def apply(observation, candidate, out, **kwargs):
            if any(p.name.endswith('-release-verification') for p in out.parents):
                from test_autonomous_release_verification import application
                self.release_applications.append(candidate['id'])
                return application(observation, candidate, out, **kwargs)
            self.applications.append(candidate['id'])
            out.mkdir(parents=True)
            calls = np.ones((100, 6), dtype=bool)
            mode = self.mode(candidate)
            if mode == 'baseline':
                calls[0, 0] = False
            elif mode == 'swap_call_domain':
                calls[1, 0] = False
            np.savez_compressed(out / 'predictions.npz', callable_mask=calls,
                                relative_cna=np.tile(self.signal(mode), (100, 1)))
            pred = write_json(out / 'prediction.json', {'candidate': candidate, 'arrays_file': 'predictions.npz'})
            assert sha256(candidate['code_artifact']) == candidate['code_sha256']
            return {'status': 'completed', 'prediction': str(pred), 'candidate_sha256': candidate['code_sha256']}

        def profile(observation, prediction, out, **kwargs):
            candidate = read_json(prediction)['candidate']
            mode = self.mode(candidate)
            if self.real_export_failure and mode == 'real_export_failure':
                raise ValueError('No genes pass predeclared call coverage')
            out.mkdir(parents=True)
            values = self.signal(mode)
            with np.load(Path(prediction).parent / 'predictions.npz', allow_pickle=False) as raw:
                called = raw['callable_mask'].sum(axis=0)
            pd.DataFrame({'ID': ['g' + str(i) for i in range(6)], 'Chromosome': ['1'] * 6, 'Start': np.arange(6) * 100, 'End': np.arange(1, 7) * 100,
                          'CN_Score': values, 'N_Called': called, 'N_Eligible': [100] * 6}).to_csv(out / 'profile.tsv', sep='\t', index=False)
            data = {'dataset_id': 'P6', 'patient_id': 'P6', 'section_id': 'rep1', 'genome_build': 'GRCh38',
                'observation_manifest_sha256': 'o' * 64, 'minimum_call_fraction': .5,
                'spots_eligible': 100, 'genes_total': 6, 'genes_retained': 6,
                'profile': 'profile.tsv', 'sha256': sha256(out / 'profile.tsv')}
            write_json(out / 'profile.json', data)
            return data

        def score(root, profiles, truth, out, **kwargs):
            out.mkdir(parents=True)
            target = np.array([-1., -1., 0., 0., 1., 1.])
            data = {'Chromosome': ['1'] * 6, 'Start': np.arange(6) * 100, 'End': np.arange(1, 7) * 100}
            metrics, metadata = [], {}
            for name, path in profiles.items():
                metadata[name] = read_json(path)
                values = pd.read_csv(Path(path).parent / 'profile.tsv', sep='\t')['CN_Score'].to_numpy()
                data[name + '_CN_Score'] = values
                scored = paper_profile_metrics(target, target, values)
                for metric in ('PCC', 'Gain_AUC', 'Loss_AUC', 'Max_Macro_F1'):
                    metrics.append({'Method': name, 'Metric': metric, 'Value': scored[metric], 'Level': 'CN_Profile'})
            pd.DataFrame(data).to_csv(out / 'aligned_cn.tsv', sep='\t', index=False)
            report = {'status': 'completed', 'task': 'cna_profile', 'truth': {'kind': 'matched_bulk_dna'},
                'truth_bins': 6, 'common_bins': 6, 'common_truth_coverage': 1.,
                'profiles': metadata, 'method_bins': {name: 6 for name in profiles}, 'metrics': metrics}
            write_json(out / 'result.json', report)
            return report

        def simulation(root, candidates, out, *, seeds, scenarios, split, **kwargs):
            self.batches.append({'candidate': candidates[1]['id'], 'split': split, 'seeds': list(seeds)})
            out.mkdir(exist_ok=True)
            rows = []
            mode = self.mode(candidates[1])
            for method in ['rna-reference', *[c['id'] for c in candidates]]:
                for seed in seeds:
                    for scenario in scenarios:
                        altered = scenario not in ('no_cna', 'transcriptional')
                        rmse = .4 if method == 'rna-reference' else .25 if method == 'pooled-v4-1' else .24
                        f1 = .4 if method == 'rna-reference' else .6 if method == 'pooled-v4-1' else .61
                        low_coverage = method == candidates[1]['id'] and mode == 'coverage'
                        rmse_fail = method == candidates[1]['id'] and mode == 'validation_failure' and split == 'evaluation'
                        rows.append({'candidate': method, 'seed': seed, 'scenario': scenario, 'failure': None,
                            'observation_manifest': str(out / 'fixture-observation.json'),
                            'E1': {'rmse': .35 if rmse_fail else rmse, 'coverage': .2 if low_coverage else .99,
                                'n_eligible': 1000, 'n_callable': 200 if low_coverage else 990,
                                'gain_f1': f1 if altered else None, 'loss_f1': f1 if altered else None}})
            if split == 'evaluation':
                # A real-array / persisted-job fixture supplies the fixed release
                # replay case. No model-generated candidate is executed in tests.
                from test_autonomous_release_verification import observation, application
                obs = observation(out / 'release-fixture-world')
                app = application(obs, candidates[1], out / 'release-fixture-original',
                    image=kwargs['image'], timeout=kwargs['timeout'], execution_limits=kwargs['execution_limits'])
                row = next(r for r in rows if r['candidate'] == candidates[1]['id']
                           and r['seed'] == seeds[0] and r['scenario'] == 'cna')
                row.update(observation_manifest=str(obs), prediction=app['prediction'], application=app)
            write_json(out / 'rows.json', rows)
            return {'rows': rows, 'seeds': list(seeds), 'scenarios': list(scenarios), 'split': split}

        monkeypatch.setattr(autonomous, 'provider_for', lambda *args: ProviderFixture())
        monkeypatch.setattr(autonomous, 'code_digest', lambda: 'fixture-code-digest')
        monkeypatch.setattr(autonomous, 'snapshot_code', snapshot)
        monkeypatch.setattr(autonomous, 'freeze_evidence', lambda root, out: ({'fixture_only': True}, []))
        monkeypatch.setattr(autonomous, 'run_simulation_batch', simulation)
        monkeypatch.setattr(autonomous_inputs, 'prepare_dense_protocol', prepare)
        monkeypatch.setattr(real_execution, 'freeze_protocol', frozen)
        monkeypatch.setattr(real_execution, 'verify_frozen', verify)
        monkeypatch.setattr(real_execution, 'apply_candidate', apply)
        monkeypatch.setattr(real_benchmark, 'export_profile', profile)
        monkeypatch.setattr(real_benchmark, 'evaluate_cna_profile', score)
        monkeypatch.setattr(autonomous_semantics, 'audit_semantics', lambda *args, **kwargs:
            {'status': 'passed', 'checks': {'fixture_semantics_only': {'status': 'passed'}}})
        monkeypatch.setattr(workers, 'DeepAgentsWorker', WorkerFixture)

    @staticmethod
    def mode(candidate):
        if candidate['id'] == 'pooled-v4-1':
            return 'baseline'
        source = Path(candidate['code_artifact']).read_text()
        return next(line.split('=', 1)[1].strip().strip('\"\'') for line in source.splitlines() if line.startswith('fixture_mode'))

    @staticmethod
    def signal(mode):
        if mode in ('baseline', 'real_equal'):
            return [-.5, .4, -.2, .3, .2, .5]
        return [-.9, -.8, -.01, .01, .8, .9]

    def run(self):
        return autonomous.run_autonomous(self.root, deepcopy(self.config), 'fixture-controller')


def test_autonomous_performs_revisions_then_releases_exact_model_bytes(tmp_path, monkeypatch):
    harness = ControllerHarness(tmp_path, monkeypatch, ['syntax', 'coverage', 'real_equal', 'good'])
    result = harness.run()
    assert result['status'] == 'qualified', result
    assert result['rounds'] == 4
    assert len([c for c in harness.model_calls if c['role'] == 'developer']) == 4
    assert harness.applications == ['pooled-v4-1', 'api-r003', 'api-r004']
    assert [(b['candidate'], b['split']) for b in harness.batches] == [
        ('api-r002', 'development'), ('api-r003', 'development'), ('api-r003', 'evaluation'),
        ('api-r004', 'development'), ('api-r004', 'evaluation')]
    evaluation = [b for b in harness.batches if b['split'] == 'evaluation']
    assert all(len(b['seeds']) == 10 for b in evaluation)
    assert set(evaluation[0]['seeds']).isdisjoint(evaluation[1]['seeds'])
    release_path = Path(result['release'])
    release = read_json(release_path)
    assert release['manual_candidate_postprocessing'] is False
    source, text = harness.generated_sources[-1]
    assert (release_path.parent / 'candidate.py').read_text() == text
    assert sha256(source) == sha256(release_path.parent / 'candidate.py') == release['candidate_sha256']
    qualification = read_json(release_path.parent / 'qualification.json')
    assert qualification['simulation']['qualified'] and qualification['real']['qualified']
    assert qualification['simulation']['planned_worlds_per_method'] == 70
    calls, jobs = len(harness.model_calls), len(harness.applications)
    again = harness.run()
    assert again['status'] == 'qualified'
    assert len(harness.model_calls) == calls and len(harness.applications) == jobs
    assert harness.capability_calls == 1


@pytest.mark.parametrize('mode', ['syntax', 'coverage', 'validation_failure', 'real_equal', 'swap_call_domain'])
def test_failure_never_creates_release_and_resume_reuses_completed_work(tmp_path, monkeypatch, mode):
    harness = ControllerHarness(tmp_path, monkeypatch, [mode])
    result = harness.run()
    assert result['status'] == 'not_qualified', result
    assert not (tmp_path / 'runs/fixture-controller/release').exists()
    calls, batches = len(harness.model_calls), len(harness.batches)
    again = harness.run()
    assert again['status'] == 'not_qualified', again
    assert len(harness.model_calls) == calls and len(harness.batches) == batches


def test_released_file_change_is_rejected_without_new_model_request(tmp_path, monkeypatch):
    harness = ControllerHarness(tmp_path, monkeypatch, ['good'])
    result = harness.run()
    assert result['status'] == 'qualified'
    release_path = Path(result['release']).parent / 'candidate.py'
    release_path.write_text('# Modified after release\n')
    calls = len(harness.model_calls)
    with pytest.raises(ValueError, match='Released artifact changed'):
        harness.run()
    assert len(harness.model_calls) == calls


def test_worker_recorded_source_digest_must_bind_released_bytes(tmp_path, monkeypatch):
    harness = ControllerHarness(tmp_path, monkeypatch, ['source_digest_mismatch'])
    result = harness.run()
    assert result['status'] != 'qualified', result
    assert not (tmp_path / 'runs/fixture-controller/release/release.json').exists()


def test_consumed_generation_timeout_is_not_reissued_on_resume(tmp_path, monkeypatch):
    harness = ControllerHarness(tmp_path, monkeypatch, ['timeout', 'syntax', 'good'])
    harness.config['max_rounds'] = 2
    result = harness.run()
    assert result['status'] == 'not_qualified', result
    calls = len(harness.model_calls)
    again = harness.run()
    assert again['status'] == 'not_qualified', again
    assert len(harness.model_calls) == calls


def test_real_callability_export_failure_causes_next_model_revision(tmp_path, monkeypatch):
    harness = ControllerHarness(tmp_path, monkeypatch, ['real_export_failure', 'good'], real_export_failure=True)
    result = harness.run()
    assert result['status'] == 'qualified' and result['rounds'] == 2, result
    assert harness.applications == ['pooled-v4-1', 'api-r001', 'api-r002']


def test_domain_evidence_detects_equal_size_but_different_intervals(tmp_path):
    baseline, shared = tmp_path / 'base', tmp_path / 'joint'
    baseline.mkdir()
    shared.mkdir()
    frame = pd.DataFrame({'Chromosome': ['1', '1'], 'Start': [0, 100], 'End': [100, 200]})
    frame.to_csv(baseline / 'aligned_cn.tsv', sep='\t', index=False)
    frame['Start'] += 100
    frame['End'] += 100
    frame.to_csv(shared / 'aligned_cn.tsv', sep='\t', index=False)
    profiles = {}
    for name in ('candidate', 'baseline'):
        directory = tmp_path / name
        directory.mkdir()
        pd.DataFrame({'ID': ['g0', 'g1'], 'N_Called': [100, 100]}).to_csv(directory / 'profile.tsv', sep='\t', index=False)
        manifest = write_json(directory / 'profile.json', {})
        profiles[name] = {'_profile_manifest': str(manifest), 'profile': 'profile.tsv', 'genes_total': 2, 'spots_eligible': 100}
    write_json(shared / 'result.json', {'profiles': profiles})
    domain = autonomous.real_domain_evidence(baseline, shared, 'baseline', 'candidate')
    assert domain['baseline_bin_count'] == domain['shared_bin_count'] == 2
    assert not domain['candidate_covers_baseline_domain']
    assert domain['baseline_bins_sha256'] != domain['shared_bins_sha256']


def test_autonomous_worker_roles_are_registered():
    from bioalgo.workers import ROLE_PROMPTS
    assert {'code_reviewer', 'performance_analyst'} <= set(ROLE_PROMPTS)


@pytest.mark.parametrize('review_modes', [
    ['invalid_json', 'valid'], ['invalid_schema', 'valid'], ['timeout', 'valid'],
    ['timeout', 'invalid_json', 'valid'],
])
def test_reviewer_retries_transport_and_document_errors_without_regenerating_candidate(tmp_path, monkeypatch, review_modes):
    harness = ControllerHarness(tmp_path, monkeypatch, ['good'], review_modes=review_modes)
    result = harness.run()
    assert result['status'] == 'qualified', result
    assert len([c for c in harness.model_calls if c['role'] == 'developer']) == 1
    assert len([c for c in harness.model_calls if c['role'] == 'code_reviewer']) == len(review_modes)
    review = tmp_path / 'runs/fixture-controller/stages/round-001-review'
    attempts = sorted(review.glob('attempt-*'))
    assert len(attempts) == len(review_modes)
    assert all((path / 'failure.json').is_file() for path in attempts[:-1])
    assert (review / 'complete.json').is_file()
    calls = len(harness.model_calls)
    assert harness.run()['status'] == 'qualified'
    assert len(harness.model_calls) == calls


@pytest.mark.parametrize('mode,expected_attempts', [('timeout', 3), ('invalid_json', 3), ('authentication', 1)])
def test_reviewer_exhaustion_or_authentication_never_releases(tmp_path, monkeypatch, mode, expected_attempts):
    harness = ControllerHarness(tmp_path, monkeypatch, ['good'], review_modes=[mode] * 3)
    result = harness.run()
    assert result['status'] == 'blocked', result
    assert len([c for c in harness.model_calls if c['role'] == 'code_reviewer']) == expected_attempts
    assert not harness.batches and harness.applications == ['pooled-v4-1']
    assert not (tmp_path / 'runs/fixture-controller/release').exists()


@pytest.mark.parametrize('interrupt_at', ['qualification_write', 'atomic_rename'])
def test_interrupted_release_resumes_atomically_with_no_repeated_model_or_jobs(tmp_path, monkeypatch, interrupt_at):
    harness = ControllerHarness(tmp_path, monkeypatch, ['good'])
    interrupted = False
    original_write, original_rename = autonomous.write_json, Path.rename

    def injected_write(path, value):
        nonlocal interrupted
        path = Path(path)
        if (interrupt_at == 'qualification_write' and not interrupted and path.name == 'qualification.json'
                and path.parent.name.startswith('release-pending-')):
            interrupted = True
            raise OSError('Explicit interrupted release write fixture')
        return original_write(path, value)

    def injected_rename(path, target):
        nonlocal interrupted
        if (interrupt_at == 'atomic_rename' and not interrupted and path.name.startswith('release-pending-')
                and Path(target).name == 'release'):
            interrupted = True
            raise OSError('Explicit interrupted publication fixture')
        return original_rename(path, target)

    monkeypatch.setattr(autonomous, 'write_json', injected_write)
    monkeypatch.setattr(Path, 'rename', injected_rename)
    first = harness.run()
    assert first['status'] == 'blocked' and interrupted, first
    folder = tmp_path / 'runs/fixture-controller'
    assert not (folder / 'release').exists()
    pending, = folder.glob('release-pending-*')
    pending_hashes = {p.name: sha256(p) for p in pending.iterdir() if p.is_file()}
    calls, applications, batches = len(harness.model_calls), len(harness.applications), len(harness.batches)
    resumed = harness.run()
    assert resumed['status'] == 'qualified', resumed
    assert (len(harness.model_calls), len(harness.applications), len(harness.batches)) == (calls, applications, batches)
    assert all(sha256(pending / name) == digest for name, digest in pending_hashes.items())
    published = read_json(Path(resumed['release']))
    assert published['files']['candidate.py'] == pending_hashes['candidate.py']
    assert published['candidate_sha256'] == sha256(folder / 'release/candidate.py')
    assert read_json(folder / 'release/candidate.json')['code_artifact'] == str(folder / 'release/candidate.py')


def test_legacy_partial_release_is_preserved_without_bypassing_qualification(tmp_path, monkeypatch):
    harness = ControllerHarness(tmp_path, monkeypatch, ['good'])
    partial = tmp_path / 'runs/fixture-controller/release'
    partial.mkdir(parents=True)
    (partial / 'candidate.py').write_text('# Old interrupted artifact; not qualified\n')
    old_hash = sha256(partial / 'candidate.py')
    result = harness.run()
    assert result['status'] == 'qualified', result
    preserved, = partial.parent.glob('release-incomplete-*')
    assert sha256(preserved / 'candidate.py') == old_hash
    assert sha256(partial / 'candidate.py') != old_hash
    assert len(harness.batches) == 2 and len(harness.applications) == 2
