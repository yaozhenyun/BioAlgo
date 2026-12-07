"""Release gate tests with real arrays/receipts and explicit nonexecuting job fixtures."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pytest

from bioalgo import autonomous_release as release
from bioalgo.autonomous_runtime import Journal
from bioalgo.execution import UnresolvedJobError
from bioalgo.util import read_json, write_json, sha256, stable_hash


def observation(out, *, zero=False):
    out.mkdir(parents=True)
    arrays = dict(counts=np.full((2, 3), 0 if zero else 5, dtype=np.int64),
        count_mask=np.ones((2, 3), bool), reference_mask=np.array([True, False]),
        chromosomes=np.array(['1', '1', '2']), starts=np.array([1, 2, 3]), ends=np.array([2, 3, 4]),
        spot_ids=np.array(['a', 'b']), section_ids=np.array(['s', 's']), gene_ids=np.array(['x', 'y', 'z']))
    np.savez_compressed(out / 'arrays.npz', **arrays)
    return write_json(out / 'manifest.json', {'arrays_file': 'arrays.npz'})


def application(observation, candidate, out, *, image, timeout, execution_limits):
    """Persist exact JobRunner/NPZ-shaped evidence without launching anything."""
    workspace, output = out / 'workspace', out / 'jobs/candidate/output'
    workspace.mkdir(parents=True)
    output.mkdir(parents=True)
    shutil.copyfile(candidate['code_artifact'], workspace / 'candidate.py')
    binned = candidate.get('output_resolution', 'gene') == 'bin'
    if binned:
        from bioalgo.binning import build_gene_bins
        from bioalgo.live import assemble_prediction
        # Old controller fixtures omitted metadata/coordinates because gene release
        # validation did not need ObservationReader. Add it only for compact fixtures.
        obs_path = release.arrays_path(observation)
        with np.load(obs_path) as saved: obs_arrays = {key:saved[key] for key in saved.files}
        if 'coordinates' not in obs_arrays:
            obs_arrays['coordinates'] = np.zeros((len(obs_arrays['spot_ids']), 2))
            np.savez_compressed(obs_path, **obs_arrays)
        meta = read_json(observation)
        for key,value in {'id':'release-fixture','origin':'engineering_fixture','genome_build':'GRCh38',
            'coordinate_units':'pixel','morphology_kind':'absent','information_tier':'rna_supplied_reference'}.items():
            meta.setdefault(key,value)
        if 'arrays_sha256' in meta: meta['arrays_sha256'] = sha256(obs_path)
        write_json(observation,meta)
    with np.load(release.arrays_path(observation)) as inp:
        fields = {k:inp[k] for k in release.INPUT_KEYS}
        if binned: fields.update(build_gene_bins(inp,candidate.get('genes_per_bin',25)))
        np.savez(workspace / 'input.npz', **fields)
        n = inp['counts'].shape[0]
    if binned:
        values = np.tile(np.linspace(-.3,.5,len(fields['bin_ids'])),(n,1))
        calls = np.ones(values.shape,bool)
        labels = np.arange(n)+1
    else:
        values = np.array([[.2, np.nan, -.3], [.5, 0., -.5]])
        calls = np.array([[True, False, True], [True, True, True]])
        labels = np.array([1,2])
    np.savez_compressed(output / 'predictions.npz', relative_cna=values, callable_mask=calls,
        clone_labels=labels)
    prediction = out / 'prediction'
    if binned:
        manifest = assemble_prediction(observation,output/'predictions.npz',prediction,candidate['id'],
            output_resolution='bin',genes_per_bin=candidate.get('genes_per_bin',25))
    else:
        prediction.mkdir()
        shutil.copyfile(output / 'predictions.npz', prediction / 'predictions.npz')
        manifest = write_json(prediction / 'manifest.json', {'arrays_file': 'predictions.npz'})
    job = {'id': 'candidate', 'status': 'completed', 'exit_code': 0,
        'spec': {'environment': {'kind': 'docker', 'image': image, **execution_limits},
            'workspace': str(workspace), 'script': 'candidate.py', 'timeout': timeout,
            'args': ['--input', '{workspace}/input.npz', '--output', '{output}/predictions.npz', *candidate['arguments']],
            'source_files': [{'path': n, 'sha256': sha256(workspace / n)} for n in ['candidate.py', 'input.npz']]},
        'output_dir': str(output), 'command': ['docker', 'run', '--network', 'none', '--read-only',
            '--memory', execution_limits['memory_limit'], '--cpus', str(execution_limits['cpu_limit']),
            '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '--user', '1000:1000',
            '--pids-limit', '64', '--pull=never', '--mount', f'type=bind,source={workspace},target=/work,readonly',
            '--mount', f'type=bind,source={output},target=/output', image],
        'artifacts': [{'path': str(output / 'predictions.npz'), 'sha256': sha256(output / 'predictions.npz')}]}
    job['fingerprint'] = hashlib.sha256(json.dumps(job['spec'], sort_keys=True).encode()).hexdigest()
    write_json(output.parent / 'job.json', job)
    app = {'status': 'completed', 'candidate_sha256': candidate['code_sha256'], 'image': image,
        'execution_limits': execution_limits, 'api_calls': 0, 'candidate_origin': candidate['origin'],
        'io_contract': 'npz_v1', 'candidate_arguments': candidate['arguments'],
        'observation_manifest_sha256': sha256(observation), 'input_sha256': sha256(workspace / 'input.npz'),
        'prediction': str(manifest), 'job': job}
    if binned:
        app.update(output_resolution='bin',genes_per_bin=candidate.get('genes_per_bin',25))
    write_json(out / 'application.json', app)
    return app


@pytest.mark.parametrize('defect',[None,'changed_value','changed_dtype','changed_shape'])
def test_release_checks_exact_exported_spatial_validity(tmp_path,defect):
    from bioalgo.copykat_capabilities import multimodal_arrays
    obs=observation(tmp_path/'observation')
    array_path=release.arrays_path(obs)
    with np.load(array_path) as saved: arrays={key:saved[key] for key in saved.files}
    arrays.update(coordinates=np.array([[1.,2.],[0.,0.]]),spatial_valid_mask=np.array([True,False]))
    np.savez_compressed(array_path,**arrays)
    meta=read_json(obs); meta.update(morphology_kind='absent',source_quality_policy='rna_only_spatial_unverified')
    write_json(obs,meta)
    code=tmp_path/'candidate.py'; code.write_text('# nonexecuting synthetic fixture\n')
    candidate={'id':'fixture','code_artifact':str(code),'code_sha256':sha256(code),
               'origin':'runtime_api_generated','arguments':[],'io_contract':'npz_multimodal_v2'}
    limits={'memory_limit':'16g','cpu_limit':2}; image='sha256:'+'a'*64
    app=application(obs,candidate,tmp_path/'app',image=image,timeout=180,execution_limits=limits)
    values={key:arrays[key] for key in release.INPUT_KEYS}
    values.update(multimodal_arrays(obs,arrays))
    if defect=='changed_value': values['spatial_valid_mask']=np.array([True,True])
    if defect=='changed_dtype': values['spatial_valid_mask']=values['spatial_valid_mask'].astype(np.int8)
    if defect=='changed_shape': values['spatial_valid_mask']=values['spatial_valid_mask'].reshape((2,1))
    workspace=Path(app['job']['spec']['workspace'])
    np.savez_compressed(workspace/'input.npz',**values)
    app.update(io_contract='npz_multimodal_v2',input_sha256=sha256(workspace/'input.npz'))
    app['job']['spec']['source_files']=[{'path':name,'sha256':sha256(workspace/name)} for name in ('candidate.py','input.npz')]
    app['job']['fingerprint']=hashlib.sha256(json.dumps(app['job']['spec'],sort_keys=True).encode()).hexdigest()
    write_json(Path(app['job']['output_dir']).parent/'job.json',app['job'])
    inputs={'candidate':candidate,'image':image,'execution_limits':limits,'timeout_seconds':180,
            'observation_manifest':release.bound_file(obs)}
    if defect:
        with pytest.raises(ValueError,match='spatial mask differ'):
            release.check_application(app,inputs)
    else:
        assert release.check_application(app,inputs).is_file()


@pytest.fixture
def case(tmp_path, monkeypatch, request):
    from bioalgo import real_execution
    candidate = tmp_path / 'model/candidate.py'
    candidate.parent.mkdir()
    candidate.write_text('# Explicit fixture: never executed\n')
    registry = {'id': 'api-r001', 'code_artifact': str(candidate), 'code_sha256': sha256(candidate),
        'origin': 'runtime_api_generated', 'arguments': [], 'io_contract': 'npz_v1'}
    image, limits, timeout = 'sha256:' + 'a' * 64, {'cpu_limit': 1, 'memory_limit': '8g'}, 180
    journal = Journal(tmp_path / 'stages')
    variant = getattr(request, 'param', None)
    def original(out):
        obs = observation(out / 'world', zero=variant == 'zero_counts')
        app = application(obs, registry, out / 'original', image=image, timeout=timeout, execution_limits=limits)
        if variant in {'empty_calls', 'nonfinite_called', 'disjoint_domain'}:
            raw = Path(app['job']['output_dir']) / 'predictions.npz'
            with np.load(raw) as data: arrays = {k: data[k] for k in data.files}
            if variant == 'empty_calls': arrays['callable_mask'][:] = False
            elif variant == 'nonfinite_called': arrays['relative_cna'][0, 0] = np.inf
            else:
                arrays['callable_mask'][:] = False
                arrays['callable_mask'][0, 0] = True
                obs_file = release.arrays_path(obs)
                with np.load(obs_file) as data: obs_arrays = {k: data[k] for k in data.files}
                obs_arrays['counts'][0, 0] = 0
                np.savez(obs_file, **obs_arrays)
                workspace = Path(app['job']['spec']['workspace'])
                np.savez(workspace / 'input.npz', **{k: obs_arrays[k] for k in release.INPUT_KEYS})
                app['input_sha256'] = sha256(workspace / 'input.npz')
                app['job']['spec']['source_files'] = [{'path': n, 'sha256': sha256(workspace / n)} for n in ['candidate.py', 'input.npz']]
                app['job']['fingerprint'] = hashlib.sha256(json.dumps(app['job']['spec'], sort_keys=True).encode()).hexdigest()
            np.savez(raw, **arrays)
            shutil.copyfile(raw, release.arrays_path(app['prediction']))
            app['job']['artifacts'][0]['sha256'] = sha256(raw)
            write_json(raw.parent.parent / 'job.json', app['job'])
            write_json(out / 'original/application.json', app)
        return {'seeds': [10001, 10002], 'rows': [{'candidate': registry['id'], 'seed': 10001,
            'scenario': 'cna', 'failure': None, 'observation_manifest': str(obs), 'prediction': app['prediction'], 'application': app}]}
    validation = journal.stage('round-001-validation', {'fixture': 'validation'}, original)
    pending = tmp_path / 'release-pending-000'
    pending.mkdir()
    shutil.copy(candidate, pending / 'candidate.py')
    inputs = release.prepare_release_inputs(registry, registry['code_sha256'], validation,
        tmp_path / 'stages/round-001-validation/complete.json', tmp_path / 'release',
        image=image, execution_limits=limits, timeout_seconds=timeout)
    calls = []
    def apply(*args, **kwargs):
        calls.append(args)
        return application(*args, **kwargs)
    monkeypatch.setattr(real_execution, 'apply_candidate', apply)
    return {'inputs': inputs, 'pending': pending, 'journal': journal, 'calls': calls, 'validation': validation}


def verify(case):
    return case['journal'].stage('round-001-release-verification', case['inputs'],
        lambda out: release.verify_staged_release(case['inputs'], case['pending'], out), resume_incomplete=True)


def test_exact_array_replay_and_completed_receipt_reused(case):
    result = verify(case)
    assert result['comparison']['called_entries'] == 5
    assert result['comparison']['observed_positive_entries'] == 6
    assert result['comparison']['equality'] == 'same_arrays_with_numeric_tolerance'
    assert result['comparison']['absolute_tolerance'] == 1e-6
    assert result['comparison']['relative_tolerance'] == 0
    assert len(case['calls']) == 1
    # Compression metadata is irrelevant; execution source must be staging bytes.
    assert case['calls'][0][1]['code_artifact'] == str(case['pending'] / 'candidate.py')
    assert verify(case) == result and len(case['calls']) == 1
    path = case['journal'].folder / 'round-001-release-verification/complete.json'
    assert release.verify_release_receipt(path, case['inputs'], package=case['pending']) == result


@pytest.mark.parametrize('mutation', ['signal', 'callmask', 'dtype', 'shape', 'extra_output'])
def test_changed_replay_output_cannot_complete(case, monkeypatch, mutation):
    from bioalgo import real_execution
    original = real_execution.apply_candidate
    def mutate(*args, **kwargs):
        app = original(*args, **kwargs)
        raw = Path(app['job']['output_dir']) / 'predictions.npz'
        with np.load(raw) as data:
            arrays = {k: data[k] for k in data.files}
        if mutation == 'signal': arrays['relative_cna'][0, 0] += .01
        if mutation == 'callmask': arrays['callable_mask'][0, 0] = False
        if mutation == 'dtype': arrays['relative_cna'] = arrays['relative_cna'].astype(np.float32)
        if mutation == 'shape': arrays['relative_cna'] = arrays['relative_cna'][:, :2]
        if mutation == 'extra_output': arrays['extra'] = np.array([1])
        np.savez(raw, **arrays)
        shutil.copyfile(raw, release.arrays_path(app['prediction']))
        app['job']['artifacts'][0]['sha256'] = sha256(raw)
        write_json(raw.parent.parent / 'job.json', app['job'])
        write_json(args[2] / 'application.json', app)
        return app
    monkeypatch.setattr(real_execution, 'apply_candidate', mutate)
    with pytest.raises(ValueError, match='mismatch'):
        verify(case)
    assert not (case['journal'].folder / 'round-001-release-verification/complete.json').exists()
    with pytest.raises(ValueError): verify(case)
    assert len(case['calls']) == 1


@pytest.mark.parametrize('status', ['queued', 'running', 'unknown_after_restart'])
def test_unresolved_job_is_not_relaunched(case, monkeypatch, status):
    from bioalgo import real_execution
    original = real_execution.apply_candidate
    def unresolved(*args, **kwargs):
        app = original(*args, **kwargs)
        app['status'] = app['job']['status'] = status
        write_json(Path(app['job']['output_dir']).parent / 'job.json', app['job'])
        write_json(args[2] / 'application.json', app)
        raise UnresolvedJobError(app['job'], 'Explicit unresolved fixture')
    monkeypatch.setattr(real_execution, 'apply_candidate', unresolved)
    for _ in range(2):
        with pytest.raises(UnresolvedJobError): verify(case)
    assert len(case['calls']) == 1


def test_completed_application_survives_interruption_before_receipt(case, monkeypatch):
    original = release.validate_verification
    monkeypatch.setattr(release, 'validate_verification', lambda *a, **k: (_ for _ in ()).throw(OSError('interrupt')))
    with pytest.raises(OSError): verify(case)
    monkeypatch.setattr(release, 'validate_verification', original)
    assert verify(case)['status'] == 'verified'
    assert len(case['calls']) == 1


@pytest.mark.parametrize('target', ['model', 'package', 'original_job', 'observation', 'receipt'])
def test_bound_evidence_tamper_fails_closed(case, target):
    verify(case)
    paths = {'model': Path(case['inputs']['candidate']['code_artifact']), 'package': case['pending'] / 'candidate.py',
        'original_job': Path(case['validation']['rows'][0]['application']['job']['output_dir']).parent / 'job.json',
        'observation': Path(case['inputs']['observation_manifest']['path']),
        'receipt': Path(case['inputs']['validation_receipt']['path'])}
    paths[target].write_text('tampered')
    receipt = case['journal'].folder / 'round-001-release-verification/complete.json'
    with pytest.raises((ValueError, KeyError)):
        release.verify_release_receipt(receipt, case['inputs'], package=case['pending'])
    assert len(case['calls']) == 1


def test_published_release_requires_verification(case):
    final = case['pending'].parent / 'release'
    final.mkdir()
    manifest = write_json(final / 'release.json', {'rounds': 1})
    with pytest.raises(ValueError, match='lacks mandatory'):
        release.validate_published_release(manifest)


@pytest.mark.parametrize('case', ['empty_calls', 'zero_counts', 'nonfinite_called', 'disjoint_domain'], indirect=True)
def test_nonvacuous_domain_required_before_new_execution(case):
    with pytest.raises(ValueError, match='nonempty valid prediction'):
        verify(case)
    assert not case['calls']


def test_frozen_numeric_tolerance_leaves_masks_and_inputs_exact(tmp_path):
    original = tmp_path / 'a.npz'
    replay = tmp_path / 'b.npz'
    np.savez(original, relative_cna=np.array([1., np.nan]), callable_mask=np.array([True, False]))
    np.savez(replay, relative_cna=np.array([1. + 5e-7, np.nan]), callable_mask=np.array([True, False]))
    release.compare_archives(original, replay, atol=1e-6)
    with pytest.raises(ValueError): release.compare_archives(original, replay)
    np.savez(replay, relative_cna=np.array([1. + 2e-6, np.nan]), callable_mask=np.array([True, False]))
    with pytest.raises(ValueError): release.compare_archives(original, replay, atol=1e-6)
    np.savez(replay, relative_cna=np.array([1., np.nan]), callable_mask=np.array([False, False]))
    with pytest.raises(ValueError): release.compare_archives(original, replay, atol=1e-6)
    np.savez(original, clone_labels=np.array([1.0]))
    np.savez(replay, clone_labels=np.array([1.0 + 5e-7]))
    with pytest.raises(ValueError): release.compare_archives(original, replay, atol=1e-6)
