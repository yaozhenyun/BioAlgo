"""Recompute sealed correctness evidence with real arrays; execute no code."""
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import shutil

import numpy as np
import pytest

from bioalgo import autonomous_semantics as semantics, copykat_ambiguity as ambiguity
from bioalgo import copykat_release_semantics as verification
from bioalgo.autonomous_runtime import Journal
from bioalgo.autonomy_seal import CampaignSeal, verify_events
from bioalgo.simulation import generate_world
from bioalgo.util import read_json, write_json, sha256, stable_hash
from test_autonomous_release_verification import application, observation


IMAGE = 'sha256:' + 'a' * 64
LIMITS = {'memory_limit': '6g', 'cpu_limit': 2}


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    from bioalgo import util, copykat_release_scope
    from bioalgo.paths import resolve_artifact
    resolver = partial(resolve_artifact, root=tmp_path)
    monkeypatch.setattr(util, 'resolve_artifact', resolver)
    monkeypatch.setattr(copykat_release_scope, 'resolve_artifact', resolver)
    monkeypatch.setattr(verification, 'resolve_artifact', resolver)
    source = tmp_path / 'candidate.py'
    source.write_text('raise RuntimeError("Fixture must never execute")\n')
    candidate = {'id': 'round-001', 'code_artifact': str(source), 'code_sha256': sha256(source),
                 'origin': 'runtime_api_generated', 'io_contract': 'npz_v1', 'arguments': []}
    folder = tmp_path / 'run'
    seal = CampaignSeal(folder)
    seal.create({}, [source])
    journal = Journal(folder / 'stages')
    def stage(name, operation):
        seal.append('stage_started', {'name': name})
        result = journal.stage(name, {}, operation)
        seal.append('stage_completed', {'name': name, 'receipt_sha256': sha256(folder / 'stages' / name / 'complete.json')})
        return result
    source_observation = stage('semantic-input', lambda out: generate_world(
        out / 'view', 7, 'cna', n_spots=24, n_genes=30)['observation_manifest'])
    options = {'defect': None, 'alter_semantics': None, 'alter_ambiguity': None}

    class Runner:
        def __init__(self, output, registry):
            self.output, self.registry = output, registry
        def submit_job(self, environment, workspace, script, *, args, expected_artifacts, job_id, timeout):
            output = self.output / job_id / 'output'
            output.mkdir(parents=True)
            with np.load(workspace / 'input.npz', allow_pickle=False) as arrays:
                effective = np.where(arrays['count_mask'], arrays['counts'], 0)
                signal = np.log2(effective + 1).astype(np.float32)
                calls = (effective.sum(axis=1) > 0)[:, None] & arrays['count_mask']
                if options['defect'] == 'position':
                    signal += np.arange(signal.shape[1], dtype=np.float32)
                if options['defect'] == 'mask':
                    signal += np.log2(arrays['counts'].sum(axis=1) + 1)[:, None]
                if options['defect'] == 'zero' and workspace.parent.name == 'all-zero':
                    calls[:] = True
                if options['defect'] == 'reference' and workspace.parent.name == 'no-reference':
                    calls[:] = True
                    signal[:] = np.nan
                if options['defect'] == 'edge_abstain' and workspace.parent.name in {'no-reference', 'single-reference'}:
                    calls[:] = False
                    signal[:] = np.nan
            np.savez(output / 'predictions.npz', relative_cna=signal, callable_mask=calls)
            spec = {'environment': asdict(self.registry.resolve(environment)), 'workspace': str(workspace),
                    'script': script, 'args': args, 'expected_artifacts': expected_artifacts, 'timeout': timeout,
                    'source_files': [{'path': p.name, 'sha256': sha256(p)} for p in sorted(workspace.iterdir())]}
            self.job = {'id': job_id, 'spec': spec, 'status': 'completed', 'exit_code': 0,
                'fingerprint': hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
                'output_dir': str(output), 'command': ['docker', 'run', '--pull=never', '--network', 'none', '--read-only',
                    '--memory', '1g', '--cpus', '1', '--pids-limit', '64', '--cap-drop', 'ALL',
                    '--security-opt', 'no-new-privileges', '--user', '1000:1000', '--mount',
                    f'type=bind,source={workspace},target=/work,readonly', '--mount',
                    f'type=bind,source={output},target=/output', IMAGE],
                'artifacts': [{'path': str(output / 'predictions.npz'), 'sha256': sha256(output / 'predictions.npz')}]}
            write_json(output.parent / 'job.json', self.job)
            return self.job
        def wait_until_terminal(self, job_id, observation_seconds):
            return self.job
    monkeypatch.setattr(semantics, 'JobRunner', Runner)

    def coupled_worlds(out, profile, *, family, seed, **kwargs):
        worlds = []
        for index, name in enumerate(('a', 'b')):
            root = out / name
            obs = observation(root / 'observations')
            if index:
                shutil.copyfile(Path(worlds[0]['observation_manifest']), obs)
                shutil.copyfile(Path(worlds[0]['observation_manifest']).parent / 'arrays.npz', obs.parent / 'arrays.npz')
            truth = root / 'truth'
            truth.mkdir()
            np.savez(truth / 'truth.npz', wgd_section=np.array([bool(index)]))
            manifest = write_json(truth / 'manifest.json', {'arrays_file': 'truth.npz'})
            world = {'observation_manifest': str(obs), 'truth_manifest': str(manifest),
                     'family': family, 'scenario': 'nonidentifiable', 'seed': seed, 'split': 'evaluation'}
            write_json(root / 'generation.json', world)
            worlds.append(world)
        return worlds
    monkeypatch.setattr(ambiguity, 'generate_human_nonidentifiable_pair', coupled_worlds)
    monkeypatch.setattr(ambiguity, 'apply_candidate', lambda obs, c, out, **kw: application(
        obs, c, out, image=kw['image'], timeout=kw['timeout'], execution_limits=kw['execution_limits']))
    profile = tmp_path / 'profile'
    write_json(profile / 'manifest.json', {})

    def build():
        def semantic_operation(out):
            result = semantics.audit_semantics(tmp_path, candidate, source_observation, out / 'audit', IMAGE, timeout=60)
            if options['alter_semantics']:
                options['alter_semantics'](result, out / 'audit')
                write_json(out / 'audit/result.json', result)
            return result
        semantic = stage('round-001-semantics', semantic_operation)
        def ambiguity_operation(out):
            result = ambiguity.audit_ambiguity(tmp_path, profile, candidate, out / 'audit', image=IMAGE, limits=LIMITS, timeout=60)
            if options['alter_ambiguity']:
                options['alter_ambiguity'](result, out / 'audit')
                write_json(out / 'audit/result.json', result)
            return result
        ambiguous = stage('round-001-ambiguity', ambiguity_operation)
        return semantic, ambiguous
    def verify():
        return verification.verify_correctness_evidence(folder, 'round-001', candidate,
            image=IMAGE, limits=LIMITS, timeout=60, events=verify_events(folder))
    return SimpleNamespace(folder=folder, candidate=candidate, options=options, build=build, verify=verify)


def test_recomputes_all_saved_probes_without_running_candidate(evidence, monkeypatch):
    semantic, ambiguous = evidence.build()
    assert semantic['status'] == ambiguous['status'] == 'passed'
    monkeypatch.setattr(semantics, 'JobRunner', lambda *a, **k: pytest.fail('Verifier must not execute'))
    monkeypatch.setattr(ambiguity, 'apply_candidate', lambda *a, **k: pytest.fail('Verifier must not execute'))
    result = evidence.verify()
    assert result['status'] == 'verified'
    assert result['semantics']['cases_recomputed'] == 12
    assert result['semantics']['checks'] == semantic['checks']
    assert set(result['ambiguity']['checks']) == {'empirical_nb', 'empirical_resample'}
    assert all(r['applications_verified'] == 2 for r in result['ambiguity']['checks'].values())


def test_reference_scarcity_still_accepts_explicit_abstention(evidence):
    evidence.options['defect'] = 'edge_abstain'
    evidence.build()
    result = evidence.verify()
    assert result['status'] == 'verified'
    for key in ('no_reference_valid_output', 'single_reference_valid_output'):
        assert result['semantics']['checks'][key]['behaviour'] == 'explicit_abstention'


def test_multimodal_semantics_recomputed_with_coordinates_and_absent_image(evidence, monkeypatch):
    evidence.candidate['io_contract'] = 'npz_multimodal_v2'
    semantic, _ = evidence.build()
    assert semantic['status'] == 'passed'
    monkeypatch.setattr(semantics, 'JobRunner', lambda *a, **k: pytest.fail('Verifier must not execute'))
    result = verification.recompute_semantics(evidence.folder, 'round-001', evidence.candidate,
        IMAGE, 60, verify_events(evidence.folder))
    assert result['checks'] == semantic['checks']
    assert result['cases_recomputed'] == 12


def test_passing_flag_cannot_hide_false_comparison_numbers(evidence):
    def alter(result, _):
        result['checks']['gene_permutation_equivariance']['common_called_entries'] += 1
        result['evidence_sha256'] = stable_hash({'checks': result['checks'], 'cases': result['cases'], 'source_files': result['source_files']})
    evidence.options['alter_semantics'] = alter
    evidence.build()
    with pytest.raises(ValueError, match='semantic verdict differs'):
        evidence.verify()


@pytest.mark.parametrize('defect', ['position', 'mask', 'zero', 'reference'])
def test_false_pass_status_cannot_hide_failed_saved_array_comparisons(evidence, defect):
    evidence.options['defect'] = defect
    def lie(result, _):
        result['status'] = 'passed'
        for check in result['checks'].values():
            check['status'] = 'passed'
    evidence.options['alter_semantics'] = lie
    evidence.build()
    with pytest.raises(ValueError, match='Semantic case|semantic verdict'):
        evidence.verify()


@pytest.mark.parametrize('field', ['image', 'candidate_sha256', 'arguments'])
def test_wrong_semantic_candidate_or_image_is_rejected(evidence, field):
    def alter(result, _):
        if field == 'arguments':
            result['candidate']['arguments'] = ['--other']
        else:
            result[field] = 'wrong'
    evidence.options['alter_semantics'] = alter
    evidence.build()
    with pytest.raises(ValueError, match='candidate, image or contract differs'):
        evidence.verify()


@pytest.mark.parametrize('defect', ['missing_case', 'zeroed_rows', 'permutation'])
def test_missing_or_changed_probe_definition_is_rejected(evidence, defect):
    def alter(result, directory):
        if defect == 'missing_case':
            result['cases'].pop('single-reference')
        elif defect == 'zeroed_rows':
            result['zeroed_rows'] = []
        else:
            path = directory / 'gene_permutation.npy'
            np.save(path, np.arange(result['shape'][1]))
            result['gene_permutation_sha256'] = sha256(path)
    evidence.options['alter_semantics'] = alter
    evidence.build()
    with pytest.raises(ValueError, match='inventory or transform|permutation differs'):
        evidence.verify()


def rewrite_semantic_case(result, directory, name, alter):
    record = deepcopy(result['cases'][name])
    record.pop('case_sha256')
    alter(record)
    path = write_json(directory / name / 'case.json', record)
    result['cases'][name] = {**record, 'case_sha256': sha256(path)}
    result['evidence_sha256'] = stable_hash({'checks': result['checks'], 'cases': result['cases'], 'source_files': result['source_files']})


def test_semantic_job_image_is_checked_independently_of_top_level_claim(evidence):
    def alter(result, directory):
        def change(record):
            job = record['job']
            job['spec']['environment']['image'] = 'sha256:' + 'b' * 64
            job['fingerprint'] = hashlib.sha256(json.dumps(job['spec'], sort_keys=True).encode()).hexdigest()
            write_json(Path(job['output_dir']).parent / 'job.json', job)
        rewrite_semantic_case(result, directory, 'original', change)
    evidence.options['alter_semantics'] = alter
    evidence.build()
    with pytest.raises(ValueError, match='frozen Docker job'):
        evidence.verify()


def test_semantic_input_transformation_is_checked_beyond_its_hash(evidence):
    def alter(result, directory):
        def change(record):
            workspace = directory / 'permuted/workspace'
            path = workspace / 'input.npz'
            shutil.copyfile(directory / 'original/workspace/input.npz', path)
            record['input_sha256'] = sha256(path)
            record['input_files']['input.npz'] = sha256(path)
        rewrite_semantic_case(result, directory, 'permuted', change)
    evidence.options['alter_semantics'] = alter
    evidence.build()
    with pytest.raises(ValueError, match='reconstructed transform'):
        evidence.verify()


def rewrite_ambiguity_family(result, audit, family, alter):
    path = audit / 'families' / family / 'complete.json'
    receipt = read_json(path)
    record = deepcopy(result['checks'][family])
    alter(record, path.parent / 'attempt-000')
    result['checks'][family] = record
    archived = path.parent / 'attempt-000/result.json'
    write_json(archived, record)
    receipt['result'] = record
    receipt['files'] = {str(p.relative_to(path.parent)): sha256(p) for p in (path.parent / 'attempt-000').rglob('*') if p.is_file()}
    write_json(path, receipt)


def test_equal_rna_with_identical_histories_is_rejected(evidence):
    def alter(result, directory):
        def change(record, attempt):
            root = attempt / 'worlds'
            shutil.copyfile(root / 'a/truth/truth.npz', root / 'b/truth/truth.npz')
        rewrite_ambiguity_family(result, directory, 'empirical_nb', change)
    evidence.options['alter_ambiguity'] = alter
    evidence.build()
    with pytest.raises(ValueError, match='do not differ in historical WGD'):
        evidence.verify()


def test_ambiguity_recomputes_public_input_equality(evidence):
    def alter(result, directory):
        def change(record, attempt):
            path = attempt / 'worlds/b/observations/arrays.npz'
            with np.load(path, allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
            arrays['counts'][0, 0] += 1
            np.savez(path, **arrays)
        rewrite_ambiguity_family(result, directory, 'empirical_nb', change)
    evidence.options['alter_ambiguity'] = alter
    evidence.build()
    with pytest.raises(ValueError, match='Coupled public observations differ'):
        evidence.verify()


@pytest.mark.parametrize('defect', ['candidate', 'image', 'unequal_predictions'])
def test_ambiguity_rechecks_jobs_and_arrays_instead_of_pass_flags(evidence, defect):
    def alter(result, directory):
        def change(record, attempt):
            app = record['applications'][1]
            if defect in {'candidate', 'image'}:
                app['candidate_sha256' if defect == 'candidate' else 'image'] = 'wrong'
            else:
                raw = Path(app['job']['output_dir']) / 'predictions.npz'
                with np.load(raw, allow_pickle=False) as data:
                    arrays = {k: data[k] for k in data.files}
                arrays['relative_cna'][arrays['callable_mask']] += 1
                np.savez(raw, **arrays)
                shutil.copyfile(raw, Path(app['prediction']).parent / 'predictions.npz')
                app['job']['artifacts'][0]['sha256'] = sha256(raw)
                write_json(raw.parent.parent / 'job.json', app['job'])
            write_json(attempt / 'application-1/application.json', app)
        rewrite_ambiguity_family(result, directory, 'empirical_nb', change)
    evidence.options['alter_ambiguity'] = alter
    evidence.build()
    with pytest.raises(ValueError, match='application identity|array mismatch'):
        evidence.verify()


def test_missing_ambiguity_family_cannot_pass(evidence):
    evidence.options['alter_ambiguity'] = lambda result, _: result['checks'].pop('empirical_nb')
    evidence.build()
    with pytest.raises(ValueError, match='both frozen simulation families'):
        evidence.verify()
