"""Independently read saved correctness probes; never execute candidate code."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np

from . import autonomous_semantics as semantics
from .autonomous_release import arrays_path, bound_file, check_stage_receipt, compare_archives, equal_array
from .copykat_ambiguity import verify_pair
from .copykat_protocol import FAMILIES
from .copykat_release_scope import sealed_stage_receipt
from .observations import local_file
from .paths import resolve_artifact
from .util import read_json, sha256, stable_hash


def _bound(path, stage, receipt):
    path, stage = Path(path).resolve(), Path(stage).resolve()
    if not path.is_relative_to(stage) or receipt['files'].get(str(path.relative_to(stage))) != sha256(path):
        raise ValueError('Correctness evidence is outside its sealed receipt: ' + str(path))
    return path


def _audit_directory(folder, name, receipt):
    stage = Path(folder) / 'stages' / name
    candidates = [stage / p for p in receipt['files'] if len(Path(p).parts) == 3
                  and Path(p).parts[1:] == ('audit', 'result.json')]
    if len(candidates) != 1 or stable_hash(read_json(candidates[0])) != stable_hash(receipt['result']):
        raise ValueError('Correctness stage must bind its unique audit result')
    return stage, candidates[0].parent


def _expected_probes(original):
    """Rebuild the frozen NPZ audit transforms; no predictions or truth used."""
    permutation = np.random.default_rng(1729).permutation(original['counts'].shape[1])
    if np.array_equal(permutation, np.arange(len(permutation))):
        permutation = np.roll(permutation, 1)
    positive = np.flatnonzero(((original['counts'] > 0) & original['count_mask']).any(axis=1))
    zero_rows = [int(positive[0])]
    for reference in (True, False):
        eligible = positive[original['reference_mask'][positive] == reference]
        if len(eligible) and int(eligible[0]) not in zero_rows:
            zero_rows.append(int(eligible[0]))
    copy = lambda: {k: v.copy() for k, v in original.items()}
    cases = {'original': original, 'zero-depth': copy(), 'permuted': copy()}
    cases['zero-depth']['counts'][zero_rows] = 0
    for key in ('counts', 'count_mask'):
        cases['permuted'][key] = cases['permuted'][key][:, permutation]
    for key in semantics.GENE_AXES:
        cases['permuted'][key] = cases['permuted'][key][permutation]
    tied, tied_order, tied_metadata = semantics.tied_coordinate_probes(original)
    cases.update(tied)
    for name, value in [('masked-zero', 0), ('masked-large', 1_000_000)]:
        cases[name] = copy()
        cases[name]['count_mask'][:, ::7] = False
        cases[name]['counts'][~cases[name]['count_mask']] = value
    cases['all-zero'] = copy()
    cases['all-zero']['counts'][:] = 0
    reference_cases, reference_metadata = semantics.reference_edge_probes(original)
    cases.update(reference_cases)
    return cases, permutation, tied_order, zero_rows, tied_metadata, reference_metadata


def _semantic_job(case, directory, expected, candidate, image, timeout, stage, receipt):
    """Validate the actual saved semantic job, without making adapter files."""
    case_path = _bound(directory / 'case.json', stage, receipt)
    saved = {k: v for k, v in case.items() if k != 'case_sha256'}
    if case.get('case_sha256') != sha256(case_path) or stable_hash(read_json(case_path)) != stable_hash(saved):
        raise ValueError('Semantic case differs from its saved record')
    positive = ((expected['counts'] > 0) & expected['count_mask']).any(axis=1)
    if (case.get('status') != 'completed' or case.get('candidate_sha256') != candidate['code_sha256']
            or case.get('truth_used') is not False or case.get('api_calls') != 0
            or case.get('shape') != list(expected['counts'].shape)
            or case.get('reference_spots') != int(expected['reference_mask'].sum())
            or case.get('positive_depth_reference_spots') != int((expected['reference_mask'] & positive).sum())):
        raise ValueError('Semantic case candidate, status or input metadata differs')
    workspace = directory / 'workspace'
    input_path = _bound(workspace / 'input.npz', stage, receipt)
    source = _bound(workspace / 'candidate.py', stage, receipt)
    if (set(p.name for p in workspace.iterdir()) != {'input.npz', 'candidate.py'}
            or sha256(source) != candidate['code_sha256'] or case['input_sha256'] != sha256(input_path)
            or case['input_files'] != {'input.npz': sha256(input_path)}):
        raise ValueError('Semantic case executed different source or input files')
    semantics._bounded_npz(input_path, counts=True)
    if candidate['io_contract'] == 'npz_multimodal_v2':
        from .copykat_capabilities import absent_image_arrays
        expected = dict(expected, **absent_image_arrays(len(expected['spot_ids']), expected.get('coordinates')))
    if candidate.get('output_resolution', 'gene') == 'bin':
        from .binning import build_gene_bins
        expected = dict(expected, **build_gene_bins(expected, candidate.get('genes_per_bin', 25)))
    with np.load(input_path, allow_pickle=False) as data:
        if set(data.files) != set(expected) or any(not equal_array(data[k], expected[k]) for k in expected):
            raise ValueError('Semantic probe input differs from the reconstructed transform: ' + directory.name)
    job = case['job']; spec = job['spec']; environment = spec['environment']
    actual_timeout = spec.get('timeout')
    if (type(actual_timeout) not in (int, float) or not math.isfinite(actual_timeout)
            or not 0 < actual_timeout <= timeout or job.get('status') != 'completed' or job.get('exit_code') != 0
            or environment.get('kind') != 'docker' or environment.get('image') != image
            or environment.get('memory_limit') != '1g' or environment.get('cpu_limit') != 1
            or Path(spec['workspace']).resolve() != workspace.resolve() or spec['script'] != 'candidate.py'
            or spec['args'] != ['--input', '{workspace}/input.npz', '--output', '{output}/predictions.npz', *candidate['arguments']]
            or spec.get('expected_artifacts') != ['predictions.npz']):
        raise ValueError('Semantic probe requires its successful frozen Docker job')
    if job.get('fingerprint') != hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest():
        raise ValueError('Semantic job fingerprint differs')
    inventory = spec['source_files']
    if len(inventory) != 2 or {r['path']: r['sha256'] for r in inventory} != {
            'candidate.py': sha256(source), 'input.npz': sha256(input_path)}:
        raise ValueError('Semantic job source inventory differs')
    output = directory / 'jobs' / 'candidate' / 'output'
    if Path(job['output_dir']).resolve() != output.resolve():
        raise ValueError('Semantic job output is outside its probe directory')
    if stable_hash(read_json(_bound(output.parent / 'job.json', stage, receipt))) != stable_hash(job):
        raise ValueError('Semantic saved job differs from the case')
    command = job['command']
    for flag, value in [('--network', 'none'), ('--memory', '1g'), ('--cpus', '1'), ('--pids-limit', '64'),
                        ('--cap-drop', 'ALL'), ('--security-opt', 'no-new-privileges')]:
        if command.count(flag) != 1 or command[command.index(flag) + 1] != value:
            raise ValueError('Semantic Docker boundary differs: ' + flag)
    if ('--read-only' not in command or '--pull=never' not in command or image not in command
            or command.count('--user') != 1 or command[command.index('--user') + 1].split(':')[0] == '0'
            or [command[i + 1] for i, v in enumerate(command) if v == '--mount'] != [
                f'type=bind,source={workspace},target=/work,readonly', f'type=bind,source={output},target=/output']):
        raise ValueError('Semantic Docker source, user or mount boundary differs')
    raw = _bound(output / 'predictions.npz', stage, receipt)
    artifacts = [a for a in job['artifacts'] if resolve_artifact(a['path']).resolve() == raw]
    if len(artifacts) != 1 or artifacts[0]['sha256'] != sha256(raw):
        raise ValueError('Semantic raw output differs from saved Docker artifact')
    resolution = ({'output_resolution': 'bin', 'genes_per_bin': candidate.get('genes_per_bin', 25)}
                  if candidate.get('output_resolution', 'gene') == 'bin' else {})
    signal, calls, hashes = semantics._read_prediction(output, input_path, candidate['io_contract'], expected['counts'].shape, {}, directory, **resolution)
    if case['output_files'] != hashes or case['called_entries'] != int(calls.sum()):
        raise ValueError('Semantic output record differs from saved arrays')
    return signal, calls


def recompute_semantics(folder, tag, candidate, image, timeout, events):
    receipt = sealed_stage_receipt(folder, tag + '-semantics', events)
    stage, audit = _audit_directory(folder, tag + '-semantics', receipt)
    result = receipt['result']; original_candidate = result['candidate']
    if (candidate.get('io_contract') not in {'npz_v1', 'npz_multimodal_v2'} or result.get('schema_version') != '1.2'
            or result.get('candidate_sha256') != candidate['code_sha256'] or result.get('image') != image
            or result.get('timeout_seconds') != timeout or result.get('truth_used') is not False or result.get('api_calls') != 0
            or any(original_candidate.get(k) != candidate.get(k) for k in ('id', 'code_sha256', 'origin', 'io_contract', 'arguments'))
            or original_candidate.get('output_resolution', 'gene') != candidate.get('output_resolution', 'gene')
            or original_candidate.get('genes_per_bin', 25) != candidate.get('genes_per_bin', 25)
            or sha256(original_candidate['code_artifact']) != candidate['code_sha256']):
        raise ValueError('Semantic audit candidate, image or contract differs from delivery')
    source_receipt = sealed_stage_receipt(folder, 'semantic-input', events)
    source = _bound(source_receipt['result'], Path(folder) / 'stages/semantic-input', source_receipt)
    source_meta, original, hashes = semantics._load_simulation(source)
    if candidate['io_contract'] == 'npz_multimodal_v2':
        with np.load(local_file(source.parent, source_meta['arrays_file']), allow_pickle=False) as arrays:
            original['coordinates'] = arrays['coordinates'].copy()
    for path in hashes:
        _bound(path, Path(folder) / 'stages/semantic-input', source_receipt)
    if hashes != result['source_files'] or list(original['counts'].shape) != result['shape']:
        raise ValueError('Semantic source files or shape differ from sealed input')
    cases, permutation, tied_order, zero_rows, tied_metadata, reference_metadata = _expected_probes(original)
    if (set(result['cases']) != set(cases) or result['zeroed_rows'] != zero_rows
            or result['tied_coordinate_probes'] != tied_metadata or result['reference_edge_probes'] != reference_metadata):
        raise ValueError('Semantic probe inventory or transform metadata differs')
    for name, expected, digest in [('gene_permutation.npy', permutation, 'gene_permutation_sha256'),
                                    ('tied_gene_permutation.npy', tied_order, 'tied_gene_permutation_sha256')]:
        path = _bound(audit / name, stage, receipt)
        if sha256(path) != result[digest] or not equal_array(np.load(path, allow_pickle=False), expected):
            raise ValueError('Semantic permutation differs from frozen transform')
    predictions = {name: _semantic_job(result['cases'][name], audit / name, arrays, candidate, image, timeout, stage, receipt)
                   for name, arrays in cases.items()}
    checks = {'execution': {'status': 'passed', 'failed_cases': []}}
    for name, check in [('no-reference', 'no_reference_valid_output'), ('single-reference', 'single_reference_valid_output')]:
        checks[check] = semantics._reference_output_check(cases[name], predictions[name])
    for check, name, rows in [('zero_depth_abstention', 'zero-depth', zero_rows),
                              ('all_zero_input_abstention', 'all-zero', slice(None))]:
        called = int(predictions[name][1][rows].sum())
        checks[check] = {'status': 'passed' if called == 0 else 'failed', 'called_entries_in_zero_rows': called}
    for left, right, order, check in [('original', 'permuted', permutation, 'gene_permutation_equivariance'),
            ('tied-starts', 'tied-starts-permuted', tied_order, 'tied_start_permutation_equivariance'),
            ('tied-intervals', 'tied-intervals-permuted', tied_order, 'tied_interval_permutation_equivariance')]:
        inverse = np.argsort(order)
        restored = tuple(array[:, inverse] for array in predictions[right])
        checks[check] = semantics._comparison(predictions[left], restored)
    checks['masked_count_invariance'] = semantics._comparison(predictions['masked-zero'], predictions['masked-large'])
    counts = [int(predictions[name][1][~cases['masked-zero']['count_mask']].sum()) for name in ('masked-zero', 'masked-large')]
    checks['masked_entries_uncallable'] = {'status': 'passed' if counts == [0, 0] else 'failed', 'called_unassayed_entries': counts}
    checks['frozen_inputs'] = {'status': 'passed'}
    status = 'passed' if all(c['status'] == 'passed' for c in checks.values()) else 'failed'
    if (stable_hash(checks) != stable_hash(result['checks']) or status != result['status']
            or result.get('execution_failures') != 0 or result['evidence_sha256'] != stable_hash({
                'checks': checks, 'cases': result['cases'], 'source_files': hashes})):
        raise ValueError('Saved semantic verdict differs from recomputed array comparisons')
    return {'status': status, 'checks': checks, 'cases_recomputed': len(cases), 'candidate_sha256': candidate['code_sha256'], 'image': image}


def recompute_ambiguity(folder, tag, candidate, image, limits, timeout, events):
    from .copykat_release import check_bounded_application
    receipt = sealed_stage_receipt(folder, tag + '-ambiguity', events)
    stage, audit = _audit_directory(folder, tag + '-ambiguity', receipt)
    result = receipt['result']
    if set(result['checks']) != set(FAMILIES):
        raise ValueError('Ambiguity audit must contain both frozen simulation families')
    checks = {}
    for family in FAMILIES:
        family_dir = audit / 'families' / family
        nested = check_stage_receipt(_bound(family_dir / 'complete.json', stage, receipt))
        saved = result['checks'][family]
        if stable_hash(nested['result']) != stable_hash(saved):
            raise ValueError('Ambiguity family differs from its nested receipt')
        results = [family_dir / p for p in nested['files'] if len(Path(p).parts) == 2 and Path(p).name == 'result.json']
        if len(results) != 1 or stable_hash(read_json(_bound(results[0], stage, receipt))) != stable_hash(saved):
            raise ValueError('Ambiguity family differs from archived result')
        attempt = results[0].parent
        worlds = []
        for name in ('a', 'b'):
            world = read_json(_bound(attempt / 'worlds' / name / 'generation.json', stage, receipt))
            for key in ('observation_manifest', 'truth_manifest'):
                manifest = _bound(world[key], stage, receipt)
                _bound(local_file(manifest.parent, read_json(manifest)['arrays_file']), stage, receipt)
            if world.get('family') != family or world.get('scenario') != 'nonidentifiable':
                raise ValueError('Ambiguity worlds differ from frozen family or scenario')
            worlds.append(world)
        pair = verify_pair(worlds)
        if len(saved['applications']) != 2:
            raise ValueError('Ambiguity family needs exactly two saved applications')
        for index, (world, app) in enumerate(zip(worlds, saved['applications'])):
            application = _bound(attempt / ('application-' + str(index)) / 'application.json', stage, receipt)
            if stable_hash(read_json(application)) != stable_hash(app):
                raise ValueError('Ambiguity application differs from its saved record')
            check_bounded_application(app, {'candidate': candidate, 'image': image, 'execution_limits': limits,
                'timeout_seconds': timeout, 'observation_manifest': bound_file(world['observation_manifest'])})
        compare_archives(*[app['prediction'] for app in saved['applications']],
                         keys={'relative_cna', 'callable_mask'}, atol=1e-6)
        if saved.get('status') != 'passed' or any(saved.get(k) != v for k, v in pair.items()):
            raise ValueError('Saved ambiguity verdict differs from recomputed worlds and predictions')
        checks[family] = {'status': 'passed', **pair, 'applications_verified': 2}
    if result.get('status') != 'passed':
        raise ValueError('Saved ambiguity audit does not pass')
    return {'status': 'passed', 'checks': checks, 'candidate_sha256': candidate['code_sha256'], 'image': image}


def verify_correctness_evidence(folder, tag, candidate, *, image, limits, timeout, events):
    semantic = recompute_semantics(folder, tag, candidate, image, timeout, events)
    ambiguity = recompute_ambiguity(folder, tag, candidate, image, limits, timeout, events)
    if semantic['status'] != 'passed' or ambiguity['status'] != 'passed':
        raise ValueError('Delivered candidate does not pass recomputed correctness probes')
    return {'status': 'verified', 'semantics': semantic, 'ambiguity': ambiguity,
            'scope': 'Saved probe inputs, executions and comparisons rechecked; no new candidate execution. '
                     'Bounded correctness probes do not prove accuracy or absence of hardcoding.'}
