"""Additional real development data without changing the frozen primary gates.

Original identity-bound protocols remain immutable. Explicit full dense views
are verified against every source count and axis before the same candidate is
executed. DNA, identities and acquisition metadata stay outside its container.
Supplemental results are development feedback, never held-out qualification.
"""
from copy import deepcopy
from pathlib import Path
import io
import math
import shutil
import zipfile

import numpy as np

from .autonomous_release import bound_file, arrays_path, compare_archives
from .autonomous_semantics import ATOL
from .copykat_capabilities import _equal_npz_members
from .copykat_release import check_bounded_application
from .execution import validate_execution_limits
from .campaign_evidence import execution_summary
from .observations import ObservationReader, local_file
from .paths import resolve_artifact
from .real_benchmark import export_profile, evaluate_supplemental_profile as evaluate_cna_profile
from .real_execution import (freeze_protocol, verify_frozen, validate_candidates,
                             apply_candidate, measurement_manifest)
from .util import read_json, write_json, sha256, stable_hash, redact


KIND = 'bioalgo_supplemental_real_development_v1'
AXES = ('spot_ids', 'section_ids', 'gene_ids', 'chromosomes', 'starts', 'ends',
        'reference_mask', 'coordinates')
SCOPE = ('Additional source-verified real development evidence; repeated regions '
         'from one patient are not independent patients. Original qualification '
         'criteria remain unchanged. Supplied RNA reference masks are source-based '
         'calibration; non-reference rows are not independently verified tumor. '
         'No spot DNA, absolute-copy or WGD claim.')
SPATIAL_PROBES = ('invalid-coordinates-near', 'invalid-coordinates-far')


def _spatial_validity(reader):
    mask = reader.axes.get('spatial_valid_mask')
    declared_unverified = reader.manifest.get('source_quality_policy') == 'rna_only_spatial_unverified'
    if mask is None:
        if declared_unverified:
            raise ValueError('Unverified spatial input requires an explicit validity mask')
        return {'declared': False, 'verified_rows': reader.shape[0], 'unavailable_rows': 0}
    if mask.dtype != bool or mask.shape != (reader.shape[0],):
        raise ValueError('Spatial validity mask must be boolean with one value per row')
    unavailable = int((~mask).sum())
    if unavailable and (not declared_unverified or reader.manifest.get('morphology_kind') != 'absent'):
        raise ValueError('Unavailable coordinates require declared spatial uncertainty and absent image')
    return {'declared': True, 'verified_rows': int(mask.sum()), 'unavailable_rows': unavailable}


def _check_identity_truth(case):
    identity = read_json(case['identity'])
    if identity.get('identity_kind') == 'zzh_hcc_expansion_v1' or 'truth_manifest_path' in identity:
        declaration = next(e for e in case['evaluations'] if e['task'] == 'cna_profile')
        truth = Path(declaration['truth']).resolve()
        if (Path(identity.get('truth_manifest_path', '')).resolve() != truth
                or identity.get('truth_manifest_sha256') != sha256(truth)):
            raise ValueError('Supplemental DNA reference differs from verified source identity')


def _prepare_spatial_probes(observation, output):
    """Freeze coordinate-only semantic probes; never infer missing geometry."""
    observation, output = Path(observation), Path(output)
    with ObservationReader(observation) as reader:
        validity = _spatial_validity(reader)
        if not validity['unavailable_rows']:
            return validity, [], {}
        mask = reader.axes['spatial_valid_mask'].copy()
        original_coordinates = reader.axes['coordinates'].copy()
    original = arrays_path(observation)
    meta = read_json(observation)
    probes, files = [], {}
    for index, name in enumerate(SPATIAL_PROBES):
        target = output / name
        target.mkdir(parents=True, exist_ok=False)
        coordinates = original_coordinates.astype(float, copy=True)
        rows = np.arange(validity['unavailable_rows'], dtype=float)
        # These are explicit test placeholders, never biological locations.
        # Both differ from a source's usual zero placeholder. The first puts
        # invalid rows near real spots; the second spreads them far apart.
        center = original_coordinates[mask].mean(axis=0) if mask.any() else np.array([17., -19.])
        coordinates[~mask] = (center + np.column_stack((rows + .125, -rows - .375))
                              if index == 0 else np.column_stack((1e7 + 997 * rows, -1e7 - 991 * rows)))
        raw = io.BytesIO()
        np.save(raw, coordinates, allow_pickle=False)
        array_path = target / 'observations.npz'
        # Copy unchanged compressed-array contents in bounded chunks. Full RNA
        # data stay present in every probe without another dense RAM copy.
        with zipfile.ZipFile(original) as src, zipfile.ZipFile(array_path, 'w', zipfile.ZIP_DEFLATED) as dst:
            for member in src.infolist():
                if member.filename == 'coordinates.npy':
                    dst.writestr(member.filename, raw.getvalue())
                else:
                    with src.open(member) as inp, dst.open(member.filename, 'w', force_zip64=True) as out:
                        shutil.copyfileobj(inp, out, 1024 * 1024)
        _equal_npz_members(original, array_path, ignored=('coordinates',))
        with np.load(array_path, allow_pickle=False) as saved:
            if not np.array_equal(saved['coordinates'], coordinates) or not np.array_equal(saved['coordinates'][mask], original_coordinates[mask]):
                raise ValueError('Spatial probe changed verified coordinates')
        probe_meta = deepcopy(meta)
        probe_meta.update(arrays_file=array_path.name, arrays_sha256=sha256(array_path))
        probe_meta['limitations'] = [*probe_meta.get('limitations', []),
            'Truth-free coordinate placeholder semantics probe, not measured geometry: ' + name]
        manifest = write_json(target / 'manifest.json', probe_meta)
        receipt = write_json(target / 'derivation.json', {
            'kind': 'invalid_spatial_placeholder_probe_v1', 'source_observation': bound_file(observation),
            'derived_observation': bound_file(manifest), 'derived_arrays': bound_file(array_path),
            'changed_axis': 'coordinates', 'changed_rows': 'spatial_valid_mask_false_only',
            'unchanged_rna_axes_masks_verified': True, 'truth_used': False, 'spatial_validity': validity})
        probes.append({'name': name, 'observation': str(manifest), 'receipt': bound_file(receipt)})
        files.update({str(p): sha256(p) for p in (manifest, array_path, receipt)})
    return validity, probes, files


def _exact_dense_view(source, identity, output, maximum_entries):
    """Explicit full conversion with a derived identity receipt, not new labels."""
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    with ObservationReader(source) as original:
        entries = math.prod(original.shape)
        if entries > maximum_entries:
            raise ValueError('Supplemental full input exceeds explicit dense entry limit')
        spatial = _spatial_validity(original)
        arrays = {key: original.axes[key].copy() for key in AXES}
        if spatial['declared']:
            arrays['spatial_valid_mask'] = original.axes['spatial_valid_mask'].copy()
        arrays['counts'] = np.zeros(original.shape, dtype=np.int64)
        arrays['count_mask'] = np.zeros(original.shape, dtype=bool)
        total = 0
        for start, stop, block in original.blocks(64):
            arrays['counts'][start:stop] = block.toarray()
            arrays['count_mask'][start:stop] = original.read_mask(start, stop)
            total += int(block.sum())
        array_path = output / 'observations.npz'
        np.savez_compressed(array_path, **arrays)
        del arrays
        meta = deepcopy(original.manifest)
        for key in ('counts_file', 'counts_sha256'):
            meta.pop(key, None)
        meta.update(storage_format='npz', arrays_file=array_path.name,
                    arrays_sha256=sha256(array_path))
        # Metadata remains host-side. Resolve source bindings without replacing
        # them or making a synthetic acquisition claim about the new view.
        if meta.get('image_path'):
            meta['image_path'] = str(resolve_artifact(meta['image_path'], base=source.parent).resolve())
        for item in meta.get('source_files', {}).values():
            for key in ('name', 'path'):
                if item.get(key):
                    item[key] = str(resolve_artifact(item[key], base=source.parent).resolve())
        manifest = write_json(output / 'manifest.json', meta)
        with ObservationReader(manifest) as converted:
            if original.shape != converted.shape:
                raise ValueError('Supplemental conversion changed dimensions')
            for key in AXES:
                if not np.array_equal(original.axes[key], converted.axes[key]):
                    raise ValueError('Supplemental conversion changed axis: ' + key)
            if spatial['declared'] and not np.array_equal(original.axes['spatial_valid_mask'], converted.axes['spatial_valid_mask']):
                raise ValueError('Supplemental conversion changed spatial validity')
            for start, stop, block in original.blocks(64):
                if (not np.array_equal(block.toarray(), converted.axes['counts'][start:stop])
                        or not np.array_equal(original.read_mask(start, stop), converted.read_mask(start, stop))):
                    raise ValueError('Supplemental conversion changed counts or assayed mask')
        receipt = {'kind': 'exact_full_dense_identity_derivation_v1',
            'source_observation': bound_file(source), 'source_identity': bound_file(identity),
            'derived_observation': bound_file(manifest), 'derived_arrays': bound_file(array_path),
            'shape': list(original.shape), 'counts_total': total,
            'exact_counts_axes_masks_verified': True, 'filtered_rows': 0, 'filtered_genes': 0,
            'truth_used': False, 'morphology_kind': meta.get('morphology_kind', 'absent'),
            'spatial_validity': spatial,
            'identity_scope': 'Same verified donor and sections; full count and axis equivalence, not a new source identity'}
        receipt_path = write_json(output / 'identity-derivation.json', receipt)
    return {'observation': str(manifest), 'receipt': bound_file(receipt_path),
            'files': {str(p): sha256(p) for p in (manifest, array_path, receipt_path)}}


def prepare_supplemental_real(root, protocol_path, output, *, image, limits=None,
                              maximum_entries=160_000_000, timeout=1800):
    """Freeze original source identity/truth, then prepare complete inference views."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if type(maximum_entries) is not int or maximum_entries <= 0:
        raise ValueError('Supplemental dense limit must be an explicit positive integer')
    if type(timeout) is not int or not 60 <= timeout <= 3600:
        raise ValueError('Invalid supplemental candidate timeout')
    limits = validate_execution_limits(limits or {'memory_limit': '16g', 'cpu_limit': 2})
    source = resolve_artifact(protocol_path, base=root).resolve()
    spec = read_json(source)
    if not spec.get('datasets') or any(case.get('partition') != 'development' or not case.get('identity')
                                       for case in spec['datasets']):
        raise ValueError('Supplemental data require source-verified development identities')
    if set(spec.get('required_tasks', [])) != {'cna_profile', 'computational_efficiency'}:
        raise ValueError('Supplemental protocol requires CNA profile and computational efficiency')
    for case in spec['datasets']:
        declarations = [e for e in case['evaluations'] if e['task'] == 'cna_profile']
        if len(declarations) != 1 or not declarations[0].get('truth') or declarations[0].get('unavailable_reason'):
            raise ValueError('Every supplemental region needs verified matched DNA')
    output.mkdir(parents=True, exist_ok=False)
    execution_spec = deepcopy(spec)
    execution_spec.update(image=image, execution_limits=limits, timeout_seconds=timeout)
    execution_path = write_json(output / 'execution-protocol.json', execution_spec)
    # freeze_protocol verifies actual identity, partitions, source hashes, DNA
    # provenance and the content-addressed container before any candidate runs.
    frozen = freeze_protocol(root, execution_path)
    frozen['files'][str(source)] = sha256(source)
    frozen_path = write_json(output / 'frozen-protocol.json', frozen)
    files = {str(p): sha256(p) for p in (execution_path, frozen_path)}
    cases = []
    for case in frozen['protocol']['datasets']:
        _check_identity_truth(case)
        view = _exact_dense_view(case['observation'], case['identity'], output / 'views' / case['id'], maximum_entries)
        files.update(view.pop('files'))
        validity, probes, probe_files = _prepare_spatial_probes(view['observation'], output / 'spatial-probes' / case['id'])
        files.update(probe_files)
        cases.append({**case, 'source_observation': case['observation'], **view,
                      'spatial_validity': validity, 'spatial_probes': probes})
    result = {'kind': KIND, 'scope': SCOPE, 'source_protocol': bound_file(source),
        'frozen_protocol': bound_file(frozen_path), 'maximum_entries': maximum_entries,
        'image': frozen['protocol']['image'], 'limits': limits, 'timeout': timeout,
        'cases': cases, 'files': files, 'independent_patient_count': len({
            (item['study_id'], item['patient_id']) for item in frozen['source_verified_identities'].values()})}
    result['prepared_sha256'] = stable_hash(result)
    write_json(output / 'prepared.json', result)
    validate_supplemental_real(result)
    return result


def validate_supplemental_real(prepared):
    """Validate immutable preparation and original source identities at each use."""
    if (prepared.get('kind') != KIND or prepared.get('scope') != SCOPE
            or prepared.get('prepared_sha256') != stable_hash({k: v for k, v in prepared.items() if k != 'prepared_sha256'})):
        raise ValueError('Supplemental prepared binding changed')
    for path, digest in prepared['files'].items():
        if sha256(path) != digest:
            raise ValueError('Supplemental prepared artifact changed: ' + path)
    frozen = read_json(prepared['frozen_protocol']['path'])
    verify_frozen(frozen)
    if (prepared['image'] != frozen['protocol']['image'] or prepared['limits'] != frozen['protocol']['execution_limits']
            or prepared['timeout'] != frozen['protocol']['timeout_seconds']):
        raise ValueError('Supplemental execution contract changed')
    originals = frozen['protocol']['datasets']
    if [case['id'] for case in originals] != [case['id'] for case in prepared['cases']]:
        raise ValueError('Supplemental case membership changed')
    for case, original in zip(prepared['cases'], originals):
        _check_identity_truth(original)
        for key in ('id', 'patient_id', 'section_id', 'identity', 'partition', 'evaluations'):
            if case[key] != original[key]:
                raise ValueError('Supplemental original case identity changed: ' + key)
        receipt = read_json(case['receipt']['path'])
        if (receipt['source_observation'] != bound_file(original['observation'])
                or receipt['source_identity'] != bound_file(original['identity'])
                or receipt['derived_observation'] != bound_file(case['observation'])
                or receipt['filtered_rows'] != 0 or receipt['filtered_genes'] != 0
                or receipt['truth_used'] is not False or receipt['exact_counts_axes_masks_verified'] is not True):
            raise ValueError('Supplemental derived identity receipt changed')
        if case.get('spatial_validity') != receipt.get('spatial_validity'):
            raise ValueError('Supplemental spatial validity changed')
        names = list(SPATIAL_PROBES) if case['spatial_validity']['unavailable_rows'] else []
        if [probe['name'] for probe in case.get('spatial_probes', [])] != names:
            raise ValueError('Supplemental spatial probe membership changed')
        for probe in case['spatial_probes']:
            derivation = read_json(probe['receipt']['path'])
            if (probe['receipt'] != bound_file(probe['receipt']['path'])
                    or derivation.get('kind') != 'invalid_spatial_placeholder_probe_v1'
                    or derivation.get('source_observation') != bound_file(case['observation'])
                    or derivation.get('derived_observation') != bound_file(probe['observation'])
                    or derivation.get('derived_arrays') != bound_file(arrays_path(probe['observation']))
                    or derivation.get('changed_axis') != 'coordinates'
                    or derivation.get('changed_rows') != 'spatial_valid_mask_false_only'
                    or derivation.get('unchanged_rna_axes_masks_verified') is not True
                    or derivation.get('truth_used') is not False
                    or derivation.get('spatial_validity') != case['spatial_validity']):
                raise ValueError('Supplemental spatial probe derivation changed')
    return frozen


def supplemental_files(prepared):
    """Host-only complete seal bindings; never pass these paths to model roles."""
    frozen = validate_supplemental_real(prepared)
    return {**frozen['files'], **prepared['files']}


def _public_score(case, application, score, measurement=None, profile=None):
    # Only explicit scalar measurement fields enter model feedback. No truth
    # arrays, genomic truth records, acquisition paths or identity files escape.
    metrics = []
    for row in score.get('metrics', []):
        values = {}
        for key, value in row.items():
            if key in {'Method', 'Metric', 'Type', 'Value', 'Score', 'metric', 'value', 'PCC', 'SCC',
                       'Gain_AUC', 'Loss_AUC', 'Macro_AUC', 'F1', 'F1_max'} and (
                    value is None or isinstance(value, (str, int, float, bool))):
                if isinstance(value, float) and not math.isfinite(value):
                    value = None
                values[key] = value
        if values:
            metrics.append(values)
    validation = application.get('validation', {})
    called, entries = validation.get('n_callable'), validation.get('n_entries')
    call_fraction = (called / entries if type(called) is int and type(entries) is int
                     and entries > 0 and 0 <= called <= entries else None)
    profile = profile or {}
    defined = any(row.get('Metric') in {'PCC', 'Gain_AUC', 'Loss_AUC'}
                  and type(row.get('Value')) in (int, float) and math.isfinite(row['Value']) for row in metrics)
    scoring_status = score.get('status', 'not_scored')
    if scoring_status == 'completed' and not defined:
        scoring_status = 'undefined_metrics'
    result = {'dataset_id': case['id'], 'patient_id': case['patient_id'], 'section_id': case['section_id'],
        'partition': 'development', 'status': application['status'],
        'scoring_status': scoring_status, 'metrics': metrics,
        'callability': {k: application.get('validation', {}).get(k) for k in
                        ('n_callable', 'n_entries', 'performance_comparison_eligible')},
        'full_input_call_fraction': call_fraction,
        'profile_coverage': {key: profile.get(key) for key in
                             ('spots_eligible', 'genes_total', 'genes_retained', 'minimum_call_fraction')},
        'common_bins': score.get('common_bins'), 'truth_bins': score.get('truth_bins'),
        'common_truth_coverage': score.get('common_truth_coverage'),
        'resource_measurement_available': measurement is not None,
        'execution_summary': execution_summary(application),
        'threshold_policy': 'Maximum F1, when reported, is an evaluation oracle, not a deployable threshold.',
        'scope': SCOPE}
    if application.get('output_resolution') == 'bin' or validation.get('entry_unit') == 'spot_by_bin':
        result['output_resolution'] = 'bin'
        result['genes_per_bin'] = application.get('genes_per_bin', profile.get('genes_per_bin'))
        result['callability']['entry_unit'] = validation.get('entry_unit', 'spot_by_bin')
        result['full_input_call_fraction_unit'] = result['callability']['entry_unit']
        result['profile_coverage'].update({key: profile.get(key) for key in
            ('bins_total', 'bins_retained', 'genes_with_profile_call_coverage', 'output_resolution')})
    return result


def _spatial_audit_result(case, checks):
    expected = len(case['spatial_probes'])
    passed = len(checks) == expected and all(check['status'] == 'passed' for check in checks)
    return {'status': 'not_required' if not expected else 'passed' if passed else 'failed',
        'spatial_validity': case['spatial_validity'], 'checks': checks,
        'comparison_policy': {'keys': ['callable_mask', 'relative_cna'], 'absolute_tolerance': ATOL,
                              'relative_tolerance': 0, 'masks_dtype_shape': 'exact'},
        'scope': 'Truth-free full-input invariance to unavailable-coordinate placeholders; no biological score'}


def _compare_spatial_predictions(original, transformed):
    if original.get('status') != 'completed' or transformed.get('status') != 'completed':
        return 'execution_failed'
    try:
        compare_archives(arrays_path(original['prediction']), arrays_path(transformed['prediction']),
                         {'relative_cna', 'callable_mask'}, atol=ATOL)
    except (OSError, KeyError, ValueError):
        return 'output_changed_or_invalid'
    return 'passed'


def _run_spatial_audit(case, app, candidate, prepared, output, deadline):
    checks = []
    if app.get('status') == 'completed':
        for probe in case['spatial_probes']:
            target = Path(output) / probe['name']
            timeout = deadline.execution_timeout(prepared['timeout']) if deadline else prepared['timeout']
            transformed = apply_candidate(probe['observation'], candidate, target, image=prepared['image'],
                timeout=timeout, execution_limits=prepared['limits'])
            checks.append({'name': probe['name'], 'application': bound_file(target / 'application.json'),
                           'status': _compare_spatial_predictions(app, transformed)})
    return _spatial_audit_result(case, checks)


def _verify_spatial_audit(case, app, candidate, prepared, saved):
    expected = [probe['name'] for probe in case['spatial_probes']]
    if [check['name'] for check in saved.get('checks', [])] != expected:
        raise ValueError('Supplemental spatial audit probe membership changed')
    checks = []
    for probe, check in zip(case['spatial_probes'], saved['checks']):
        if check['application'] != bound_file(check['application']['path']):
            raise ValueError('Supplemental spatial audit application changed')
        transformed = read_json(check['application']['path'])
        check_bounded_application(transformed, {'candidate': candidate, 'image': prepared['image'],
            'execution_limits': prepared['limits'], 'timeout_seconds': prepared['timeout'],
            'observation_manifest': bound_file(probe['observation'])})
        checks.append({'name': probe['name'], 'application': check['application'],
                       'status': _compare_spatial_predictions(app, transformed)})
    result = _spatial_audit_result(case, checks)
    if result != saved or result['status'] not in {'passed', 'not_required'}:
        raise ValueError('Supplemental spatial audit failed independent verification')
    return result


def _score_application(root, prepared, case, app, application_path, output, spatial_audit):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    measurement = None
    score = {'status': 'not_scored'}
    profile = None
    error = None
    try:
        measurement = measurement_manifest(app, application_path, case['id'], output / 'measurement')
        if spatial_audit['status'] == 'failed':
            score = {'status': 'invalid_coordinate_dependence_or_execution_failure'}
        elif app['status'] == 'completed' and app.get('validation', {}).get('performance_comparison_eligible'):
            export_profile(case['observation'], app['prediction'], output / 'profile',
                           patient_id=case['patient_id'], section_id=case['section_id'])
            profile = bound_file(output / 'profile/profile.json')
            declaration = next(e for e in case['evaluations'] if e['task'] == 'cna_profile')
            score = evaluate_cna_profile(root, {'Candidate': profile['path']}, declaration['truth'], output / 'score',
                                         **declaration.get('parameters', {}))
    except (OSError, ValueError, KeyError) as exc:
        score = {'status': 'failed'}
        error = bound_file(write_json(output / 'failure.json', {'error_type': type(exc).__name__, 'reason': redact(exc)}))
    summary = _public_score(case, app, score, measurement, read_json(profile['path']) if profile else None)
    summary['spatial_coordinate_audit'] = {key: spatial_audit[key] for key in ('status', 'spatial_validity')}
    summary['spatial_coordinate_audit']['planned_probes'] = len(case['spatial_probes'])
    summary['spatial_coordinate_audit']['passed_probes'] = sum(check['status'] == 'passed' for check in spatial_audit['checks'])
    return {'dataset_id': case['id'], 'application': bound_file(application_path), 'spatial_audit': spatial_audit,
        'profile': profile, 'score': bound_file(output / 'score/result.json') if score.get('status') == 'completed' else None,
        'measurement': bound_file(measurement) if measurement else None, 'error': error,
        'summary': summary}


def _finish(prepared, candidate, rows, output, *, verification=False):
    completed = len(rows) == len(prepared['cases']) and all(
        row['summary']['status'] == row['summary']['scoring_status'] == 'completed'
        and row['measurement'] is not None for row in rows)
    summary = {'status': 'completed' if completed else 'partial', 'scope': SCOPE,
        'prepared_sha256': prepared['prepared_sha256'], 'candidate_sha256': candidate['code_sha256'],
        'independent_patient_count': prepared['independent_patient_count'],
        'planned_regions': len(prepared['cases']), 'regions': [row['summary'] for row in rows],
        'qualification_policy_changed': False, 'held_out_validation': False}
    result = {'status': 'verified' if verification and completed else summary['status'],
        'prepared_sha256': prepared['prepared_sha256'], 'candidate': candidate,
        'summary': summary, 'rows': rows}
    write_json(Path(output) / 'result.json', result)
    return result


def evaluate_supplemental_real(root, prepared, candidate, output, *, deadline=None, max_workers=1):
    """Evaluate exact model bytes in Docker; expose only sanitized measured feedback."""
    validate_supplemental_real(prepared)
    candidate = validate_candidates(root, [candidate])[0]
    if candidate['io_contract'] != 'npz_multimodal_v2':
        raise ValueError('Supplemental evaluation requires the same multimodal candidate contract')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    from .parallel_cases import bounded_map
    def run_case(case):
        timeout = deadline.execution_timeout(prepared['timeout']) if deadline else prepared['timeout']
        target = output / case['id']
        app = apply_candidate(case['observation'], candidate, target / 'application', image=prepared['image'],
                              timeout=timeout, execution_limits=prepared['limits'])
        audit = _run_spatial_audit(case, app, candidate, prepared, target / 'spatial-audit', deadline)
        return _score_application(root, prepared, case, app, target / 'application/application.json', target / 'evaluation', audit)
    rows = bounded_map(prepared['cases'], run_case, max_workers=max_workers, deadline=deadline,
        progress=lambda partial: write_json(output / 'partial.json',
            {'status':'partial', 'planned_cases':len(prepared['cases']), 'completed_cases':len(partial), 'rows':partial}))
    validate_supplemental_real(prepared)
    return _finish(prepared, candidate, rows, output)


def recompute_supplemental_real(root, prepared, candidate, saved, output):
    """Verify bound Docker jobs and recompute saved outputs independently for release."""
    validate_supplemental_real(prepared)
    candidate = validate_candidates(root, [candidate])[0]
    if (saved.get('prepared_sha256') != prepared['prepared_sha256'] or saved.get('candidate') != candidate
            or [row['dataset_id'] for row in saved.get('rows', [])] != [case['id'] for case in prepared['cases']]):
        raise ValueError('Supplemental saved evaluation binding changed')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case, row in zip(prepared['cases'], saved['rows']):
        if row['application'] != bound_file(row['application']['path']):
            raise ValueError('Supplemental application receipt changed')
        app = read_json(row['application']['path'])
        check_bounded_application(app, {'candidate': candidate, 'image': prepared['image'],
            'execution_limits': prepared['limits'], 'timeout_seconds': prepared['timeout'],
            'observation_manifest': bound_file(case['observation'])})
        audit = _verify_spatial_audit(case, app, candidate, prepared, row.get('spatial_audit', {}))
        result = _score_application(root, prepared, case, app, row['application']['path'], output / case['id'], audit)
        if result['summary'] != row['summary']:
            raise ValueError('Supplemental recomputed metrics differ from measured feedback')
        rows.append(result)
    validate_supplemental_real(prepared)
    return _finish(prepared, candidate, rows, output, verification=True)
