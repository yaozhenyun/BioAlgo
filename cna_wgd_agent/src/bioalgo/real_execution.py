"""Frozen real-data candidate panel, isolated inference, then task-specific scoring.

This harness never repairs candidates using evaluation results. It accepts the
legacy dense NPZ and portable CSR contracts explicitly; neither is substituted.
"""
from __future__ import annotations

import json
import platform
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

from .benchmark_suite import NEEDS_TRUTH, PARAMETERS, TASKS, run_suite
from .benchmark_outputs import OPTIONAL_TASKS, export_optional_outputs
from .execution import EnvironmentRegistry, EnvironmentSpec, JobRunner, UnresolvedJobError, validate_execution_limits
from .observations import local_file
from .paths import resolve_artifact
from .util import read_json, redact, sha256, stable_hash, write_json
from .binning import validate_resolution

PROFILE_TASKS = {'cna_profile', 'rna_proxy_profile', 'published_dna_correlation', 'normal_diploid_rmse'}
CONTRACTS = {'npz_v1', 'npz_multimodal_v2', 'bioalgo_csr_v1'}
ORIGINS = {'runtime_api_generated', 'build_time_reference', 'external_baseline'}


def project_path(root, value):
    return resolve_artifact(value, base=Path(root)).resolve()


def freeze_protocol(root, protocol_path):
    """Resolve and hash inputs before algorithm development, without exposing truth.

    All protocol paths are project-relative or absolute. Missing references must
    be declared unavailable; mutable observation files never pass preflight.
    """
    root = Path(root).resolve()
    path = project_path(root, protocol_path)
    spec = read_json(path)
    if set(spec) - {'schema_version', 'image', 'timeout_seconds', 'execution_limits', 'required_tasks', 'datasets', 'scope'}:
        raise ValueError('Unknown real benchmark protocol fields')
    if 'execution_limits' in spec and not isinstance(spec['execution_limits'], dict):
        raise ValueError('Protocol execution_limits must be an object')
    spec['execution_limits'] = validate_execution_limits(spec.get('execution_limits'))
    if spec.get('schema_version') != '1.0' or not spec.get('scope'):
        raise ValueError('Real benchmark requires schema_version 1.0 and explicit scope')
    required = spec.get('required_tasks', [])
    if not required or len(required) != len(set(required)) or not set(required) <= TASKS:
        raise ValueError('Explicit unique required_tasks required')
    if not isinstance(spec.get('datasets'), list) or not spec['datasets']:
        raise ValueError('Nonempty real dataset panel required')
    timeout = spec.get('timeout_seconds', 600)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 3600:
        raise ValueError('Invalid candidate timeout')
    files = {str(path): sha256(path)}
    seen = set()
    patient_partitions, identities = {}, {}
    for case in spec['datasets']:
        required_case = {'id', 'observation', 'patient_id', 'section_id', 'evaluations'}
        if not required_case <= set(case) or set(case) - required_case - {'identity', 'partition'}:
            raise ValueError('Each dataset needs id, observation, patient_id, section_id, evaluations')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', case['id']) or case['id'] in seen:
            raise ValueError('Invalid or duplicate dataset ID')
        seen.add(case['id'])
        if not case['patient_id'] or not case['section_id']:
            raise ValueError('Explicit patient and section provenance required')
        obs = project_path(root, case['observation'])
        om = read_json(obs)
        if not om.get('real_data'):
            raise ValueError('Real observation required')
        if om.get('genome_build') == 'GRCh37' and any(e.get('task') in {'cna_profile', 'segmentation_accuracy'}
                and not e.get('unavailable_reason') for e in case['evaluations']):
            from .benchmark_grch37 import reference_evidence
            files.update(reference_evidence(root))
        partition = case.get('partition', 'unspecified')
        if partition not in {'unspecified', 'development', 'evaluation'}:
            raise ValueError('Unknown benchmark partition')
        if partition != 'unspecified' and not case.get('identity'):
            raise ValueError('Explicit partitions require source-verified patient identity')
        identity = None
        if case.get('identity'):
            from .sample_identity import checked_identity
            identity_path = project_path(root, case['identity'])
            identity, evidence = checked_identity(root, identity_path, obs)
            if any(case[k] != identity[k] for k in ('patient_id', 'section_id')):
                raise ValueError('Protocol patient/section conflicts with source-verified identity')
            case['identity'] = str(identity_path)
            files.update(evidence)
            identities[case['id']] = {'study_id': identity['study_id'], 'patient_id': identity['patient_id'],
                'partition': partition, 'identity_sha256': sha256(identity_path)}
            key = (identity['study_id'], identity['patient_id'])
            patient_partitions.setdefault(key, set()).add(partition)
            if {'development', 'evaluation'} <= patient_partitions[key]:
                raise ValueError('Patient leakage between development and evaluation partitions')
        case['observation'] = str(obs)
        files[str(obs)] = sha256(obs)
        for field in ('arrays', 'counts'):
            if field + '_file' in om:
                artifact = local_file(obs.parent, om[field + '_file'])
                digest = sha256(artifact)
                if om.get(field + '_sha256') and om[field + '_sha256'] != digest:
                    raise ValueError('Observation ' + field + ' hash mismatch')
                files[str(artifact)] = digest
        evaluations = case['evaluations']
        if not isinstance(evaluations, list) or sorted(e['task'] for e in evaluations) != sorted(required):
            raise ValueError('Each dataset must declare every required task exactly once')
        for entry in evaluations:
            if set(entry) - {'task', 'truth', 'parameters', 'unavailable_reason', 'unavailable_kind'}:
                raise ValueError('Unknown real evaluation fields')
            task = entry['task']
            if entry.get('unavailable_reason'):
                if not isinstance(entry['unavailable_reason'], str) or entry.get('unavailable_kind', 'blocked') not in {'blocked', 'unsupported'}:
                    raise ValueError('Invalid unavailability declaration')
                if 'truth' in entry or 'parameters' in entry:
                    raise ValueError('Unavailable task cannot also declare scoring inputs')
                continue
            if 'unavailable_kind' in entry:
                raise ValueError('Unavailable kind needs a reason')
            if task not in PROFILE_TASKS | OPTIONAL_TASKS | {'computational_efficiency'}:
                raise ValueError('No candidate-output exporter for task; declare unsupported: ' + task)
            if not set(entry.get('parameters', {})) <= PARAMETERS[task]:
                raise ValueError('Unknown scoring parameters')
            if task in NEEDS_TRUTH:
                truth = project_path(root, entry['truth'])
                if (identity and identity.get('identity_kind') == 'zzh_hcc_expansion_v1'
                        and task in {'cna_profile', 'segmentation_accuracy'}
                        and (truth != project_path(root, identity['truth_manifest_path'])
                             or sha256(truth) != identity['truth_manifest_sha256'])):
                    raise ValueError('Expanded HCC scoring truth differs from source-verified identity')
                tm = read_json(truth)
                entry['truth'] = str(truth)
                files[str(truth)] = sha256(truth)
                field = ('facets_vcf' if task in {'cna_profile', 'segmentation_accuracy'} else
                         'labels' if task in {'tumor_normal', 'subclone_detection_in_slice', 'subclone_detection_organ'} else
                         'clone_profiles' if task == 'subclone_genomic_profile' else 'reference')
                artifact = local_file(truth.parent, tm[field])
                digest = sha256(artifact)
                if tm.get('sha256') != digest:
                    raise ValueError('Reference artifact hash mismatch')
                files[str(artifact)] = digest
                if field == 'labels':
                    coords = local_file(truth.parent, tm['coordinates'])
                    if sha256(coords) != tm.get('coordinates_sha256'):
                        raise ValueError('Reference coordinates hash mismatch')
                    files[str(coords)] = tm['coordinates_sha256']
    image = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', spec['image']], text=True).strip()
    if not re.fullmatch(r'sha256:[a-f0-9]{64}', image):
        raise ValueError('Docker must resolve to a content-addressed image')
    spec['image'] = image
    spec['timeout_seconds'] = timeout
    source = Path(__file__).parent
    code = {str(p.relative_to(source)): sha256(p) for p in sorted(source.rglob('*.py'))}
    upstream = root / 'data/st_cnabench/upstream.json'
    files[str(upstream)] = sha256(upstream)
    return {'schema_version': '1.0', 'protocol': spec, 'protocol_sha256': stable_hash(spec), 'files': files,
            'source_verified_identities': identities,
            'evaluator_code_sha256': stable_hash(code), 'evaluator_files': code,
            'policy': 'Frozen public benchmark; no claim of unseen independent validation. No repair after scoring.'}


def verify_frozen(frozen):
    if frozen.get('protocol_sha256') is not None and stable_hash(frozen['protocol']) != frozen['protocol_sha256']:
        raise ValueError('Frozen benchmark protocol changed')
    validate_execution_limits(frozen['protocol'].get('execution_limits'))
    for name, digest in frozen['files'].items():
        if sha256(Path(name)) != digest:
            raise ValueError('Frozen benchmark input changed: ' + name)
    source = Path(__file__).parent
    code = {str(p.relative_to(source)): sha256(p) for p in sorted(source.rglob('*.py'))}
    if stable_hash(code) != frozen['evaluator_code_sha256']:
        raise ValueError('Frozen real evaluator code changed; start a new run')


def validate_candidates(root, candidates):
    if not isinstance(candidates, list) or not candidates:
        raise ValueError('Nonempty frozen candidate panel required')
    panel, seen = [], set()
    for item in candidates:
        name = item['id']
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]{0,63}', name) or name in seen or name == 'GT':
            raise ValueError('Invalid or duplicate candidate ID')
        seen.add(name)
        code = project_path(root, item['code_artifact'])
        if code.suffix != '.py' or sha256(code) != item['code_sha256']:
            raise ValueError('Candidate source differs from frozen hash')
        contract = item.get('io_contract', 'npz_v1')
        if contract not in CONTRACTS or item['origin'] not in ORIGINS:
            raise ValueError('Explicit supported contract and origin required')
        resolution, genes_per_bin = validate_resolution(item.get('output_resolution', 'gene'),
            item.get('genes_per_bin', 25), io_contract=contract)
        conversion = item.get('observation_conversion')
        if conversion is not None and (conversion != 'npz_to_csr' or contract != 'bioalgo_csr_v1'):
            raise ValueError('Only explicit NPZ-to-CSR conversion for a CSR candidate is supported')
        args = item.get('arguments', [])
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ValueError('Candidate arguments must be strings')
        if any((a.startswith('--') and len(a.split('=', 1)[0]) > 2 and
                any(flag.startswith(a.split('=', 1)[0]) for flag in ('--input', '--output')))
               or '{workspace}' in a or '{output}' in a for a in args):
            raise ValueError('Candidate arguments cannot override harness input/output')
        panel.append({'id': name, 'code_artifact': str(code), 'code_sha256': item['code_sha256'],
                      'origin': item['origin'], 'io_contract': contract, 'arguments': args,
                      'output_resolution': resolution, 'genes_per_bin': genes_per_bin,
                      **({'observation_conversion': conversion} if conversion else {})})
    return panel


def candidate_input_issue(manifest, candidate):
    """Shared contract check for planning and actual execution."""
    storage = manifest.get('storage_format', 'npz')
    if candidate['io_contract'] in {'npz_v1', 'npz_multimodal_v2'} and storage != 'npz':
        return 'Dense NPZ candidate cannot consume CSR observations; no implicit densification or replacement'
    if (candidate['io_contract'] == 'bioalgo_csr_v1' and storage == 'npz'
            and candidate.get('observation_conversion') != 'npz_to_csr'):
        return 'CSR candidate on legacy NPZ requires declared npz_to_csr conversion'
    return None


def dense_prediction_archive_limit(input_path, *, io_contract='npz_v1', output_resolution='gene', genes_per_bin=25):
    """Bound dense real outputs by exported axes without loading their counts."""
    import numpy as np
    validate_resolution(output_resolution, genes_per_bin, io_contract=io_contract)
    with zipfile.ZipFile(input_path) as archive, archive.open('counts.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version not in {(1, 0), (2, 0)}:
            raise ValueError('Unsupported exported NPZ counts header')
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, _ = read_header(stream)
    if len(shape) != 2 or any(type(value) is not int or value <= 0 for value in shape):
        raise ValueError('Exported counts must have two positive dimensions')
    if output_resolution == 'bin':
        with np.load(input_path, allow_pickle=False) as axes:
            from .binning import validate_bin_axes
            validate_bin_axes(axes, genes_per_bin)
            shape = (shape[0], len(axes['bin_ids']))
    # Float64 signals plus byte masks, with room for axes and metadata. This
    # only raises the archive-size cap; shape and value validation stay intact.
    ceiling = 4 * 1024**3 if io_contract == 'npz_multimodal_v2' else 1024**3
    return min(ceiling, max(128 * 1024**2, shape[0] * shape[1] * 9 + 16 * 1024**2))


def apply_candidate(observation, candidate, output, *, image, timeout=600, execution_limits=None):
    """One frozen candidate, no truth mounted, credentials or automatic host fallback."""
    from .live import assemble_prediction, export_candidate_inputs
    from .sparse_inputs import export_sparse_candidate_inputs
    from .sparse_predictions import assemble_sparse_prediction
    limits = validate_execution_limits(execution_limits)
    resolution, genes_per_bin = validate_resolution(candidate.get('output_resolution', 'gene'),
        candidate.get('genes_per_bin', 25), io_contract=candidate['io_contract'])
    resolution_kwargs = ({'output_resolution': resolution, 'genes_per_bin': genes_per_bin}
                         if resolution == 'bin' else {})
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    observation = Path(observation).resolve()
    cpu_text = Path('/proc/cpuinfo').read_text()
    cpu = next((line.split(':', 1)[1].strip() for line in cpu_text.splitlines() if line.startswith('model name')), platform.processor())
    record = {'status': 'running', 'observation_manifest_sha256': sha256(observation),
        'candidate_sha256': candidate['code_sha256'], 'candidate_origin': candidate['origin'],
        'io_contract': candidate['io_contract'], 'candidate_arguments': candidate['arguments'], 'image': image, 'api_calls': 0,
        'output_resolution': resolution, 'genes_per_bin': genes_per_bin if resolution == 'bin' else None,
        'observation_conversion': candidate.get('observation_conversion'), 'execution_limits': limits,
        'hardware': {'cpu_model': cpu, 'architecture': platform.machine(), 'kernel': platform.release(), **limits}}
    write_json(output / 'application.json', record)
    try:
        om = read_json(observation)
        issue = candidate_input_issue(om, candidate)
        if issue:
            record.update(status='unsupported', reason=issue)
            return record
        workspace = output / 'workspace'
        if candidate['io_contract'] == 'bioalgo_csr_v1':
            input_path = export_sparse_candidate_inputs(observation, workspace)
            raw_output = '{output}'
            expected = ['prediction.json', 'relative_cna.bin', 'callable_mask.bin', 'observation_indices.npy', 'gene_indices.npy']
        else:
            input_path = export_candidate_inputs(observation, workspace, io_contract=candidate['io_contract'], **resolution_kwargs)
            raw_output = '{output}/predictions.npz'
            expected = ['predictions.npz']
        shutil.copyfile(candidate['code_artifact'], workspace / 'candidate.py')
        if sha256(workspace / 'candidate.py') != candidate['code_sha256']:
            raise ValueError('Candidate changed during export')
        record['input_sha256'] = sha256(input_path)
        registry = EnvironmentRegistry(output / 'environments.json')
        registry.register(EnvironmentSpec(id='real-candidate', kind='docker', image=image, **limits))
        runner = JobRunner(output / 'jobs', registry)
        job = runner.submit_job('real-candidate', workspace, 'candidate.py',
            args=['--input', '{workspace}/' + input_path.name, '--output', raw_output, *candidate['arguments']],
            expected_artifacts=expected, job_id='candidate', timeout=timeout, measure_resources=True)
        record['job'] = job
        write_json(output / 'application.json', record)
        job = runner.wait_until_terminal(job['id'], observation_seconds=min(30, timeout + 15))
        record.update(job=job, status=job['status'])
        if job['status'] == 'completed':
            if candidate['io_contract'] == 'bioalgo_csr_v1':
                pred, validation = assemble_sparse_prediction(observation, job['output_dir'], output / 'prediction',
                    input_sha256=record['input_sha256'], candidate_sha256=candidate['code_sha256'], origin=candidate['origin'])
            else:
                pred = assemble_prediction(observation, Path(job['output_dir']) / 'predictions.npz', output / 'prediction', candidate['id'],
                    origin=candidate['origin'], max_archive_bytes=dense_prediction_archive_limit(
                        input_path,io_contract=candidate['io_contract'], **resolution_kwargs),
                    io_contract=candidate['io_contract'], **resolution_kwargs)
                from .artifact_storage import open_array_manifest
                with open_array_manifest(pred) as (_, arrays):
                    calls = arrays['callable_mask']
                    called = int(calls.sum())
                    eligible = int(calls.size)
                validation = {'performance_comparison_eligible': called > 0,
                    'n_callable': called, 'n_entries': eligible,
                    'entry_unit': 'spot_by_bin' if resolution == 'bin' else 'spot_by_gene',
                    'scope': ('Host-defined fixed genomic bins; observed-gene eligibility is applied by scoring' if resolution == 'bin'
                              else 'Full legacy input axes; callability reported separately; no high-resolution retention claim')}
            record.update(prediction=pred, validation=validation)
    except UnresolvedJobError as exc:
        record.update(status='unresolved', job=exc.job, reason=str(exc))
        raise
    except Exception as exc:
        record.update(status='rejected_output' if record.get('job', {}).get('status') == 'completed' else 'failed',
                      reason=redact(exc), error_type=type(exc).__name__)
    finally:
        write_json(output / 'application.json', record)
    return record


def measurement_manifest(app, application_path, dataset_id, output):
    """Failed jobs with valid capture remain in the resource denominator."""
    job = app.get('job', {})
    capture = job.get('resource_measurement', {})
    if capture.get('status') != 'captured':
        return None
    perf = resolve_artifact(capture['path'])
    if sha256(perf) != capture['sha256']:
        raise ValueError('Resource capture changed')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(perf, output / 'run.perf')
    feasible = app['status'] == 'completed' and app.get('validation', {}).get('performance_comparison_eligible', False)
    record = {'perf': 'run.perf', 'sha256': sha256(output / 'run.perf'), 'dataset_id': dataset_id,
        'input_sha256': app['input_sha256'], 'hardware': app['hardware'], 'execution_environment': app['image'],
        'measurement_scope': 'Candidate Python including input verification, inference and serialization; excludes host export and container startup',
        'measurement_tool': 'GNU time -v', 'memory_scope': 'algorithm_process_tree',
        'status': 'completed' if feasible else 'failed', 'execution_status': job['status'],
        'candidate_sha256': app['candidate_sha256'], 'candidate_origin': app['candidate_origin'],
        'candidate_arguments': app['candidate_arguments'], 'application_sha256': sha256(application_path),
        'job_fingerprint': job['fingerprint'], 'limitation': 'Single run; not a robust runtime ranking'}
    if 'execution_limits' in app:
        record['execution_limits'] = app['execution_limits']
    return write_json(output / 'measurement.json', record)


def run_real_panel(root, frozen, candidates, output):
    """Run all declared pairs, retain failures, score only validated predictions."""
    from .real_benchmark import export_profile
    verify_frozen(frozen)
    panel = validate_candidates(root, candidates)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    from .orchestrator import snapshot_code
    snapshot_code(Path(root), output)
    write_json(output / 'protocol.json', frozen)
    write_json(output / 'candidates.json', panel)
    result = {'schema_version': '1.0', 'status': 'running', 'protocol_sha256': stable_hash(frozen),
        'candidate_panel_sha256': stable_hash(panel), 'scope': frozen['protocol']['scope'],
        'planned_pairs': len(panel) * len(frozen['protocol']['datasets']), 'applications': [], 'datasets': [],
        'api_calls': 0, 'overall_accuracy_score': None,
        'policy': 'Frozen candidates; no real-result repair. Public benchmark is not unseen independent validation.'}
    write_json(output / 'result.json', result)
    for case in frozen['protocol']['datasets']:
        case_dir = output / case['id']
        profiles, measurements, cases = {}, {}, []
        optional = {task: {} for task in OPTIONAL_TASKS}
        for candidate in panel:
            method = candidate['id']
            app_dir = case_dir / method
            app = apply_candidate(case['observation'], candidate, app_dir,
                image=frozen['protocol']['image'], timeout=frozen['protocol']['timeout_seconds'],
                execution_limits=frozen['protocol'].get('execution_limits'))
            row = {'dataset': case['id'], 'method': method, 'status': app['status'],
                   'application': str(app_dir / 'application.json'), 'application_sha256': sha256(app_dir / 'application.json')}
            if app.get('reason'):
                row['reason'] = app['reason']
            try:
                measurement = measurement_manifest(app, app_dir / 'application.json', read_json(case['observation'])['id'], app_dir / 'measurement')
                if measurement:
                    measurements[method] = str(measurement)
                if app['status'] == 'completed' and app.get('validation', {}).get('performance_comparison_eligible'):
                    export_profile(case['observation'], app['prediction'], app_dir / 'profile',
                                   patient_id=case['patient_id'], section_id=case['section_id'])
                    profiles[method] = str(app_dir / 'profile/profile.json')
                elif app['status'] == 'completed':
                    row.update(status='ineligible', reason='Prediction failed declared feasibility/retention gate')
            except Exception as exc:
                row.update(status='postprocessing_failed', reason=redact(exc))
            row['profile_available'] = method in profiles
            row['resource_capture_available'] = method in measurements
            if app['status'] == 'completed':
                exports = export_optional_outputs(case['observation'], app['job']['output_dir'], app_dir / 'optional_outputs',
                    patient_id=case['patient_id'], section_id=case['section_id'],
                    candidate_sha256=candidate['code_sha256'], candidate_origin=candidate['origin'])
            else:
                exports = {task: {'status': 'blocked', 'reason': 'Candidate execution did not complete'} for task in OPTIONAL_TASKS}
            row['optional_outputs'] = exports
            for task, export in exports.items():
                if export['status'] == 'completed':
                    optional[task][method] = export['manifest']
            cases.append(row)
            result['applications'].append(row)
            write_json(output / 'result.json', result)
        evaluations = []
        for declaration in case['evaluations']:
            entry = dict(declaration, id=declaration['task'].replace('_', '-'))
            if not entry.get('unavailable_reason'):
                inputs = (measurements if entry['task'] == 'computational_efficiency' else
                          optional[entry['task']] if entry['task'] in OPTIONAL_TASKS else profiles)
                if inputs:
                    entry['inputs'] = inputs
                else:
                    entry = {'id': entry['id'], 'task': entry['task'], 'unavailable_kind': 'blocked',
                             'unavailable_reason': 'No eligible candidate artifacts; all planned methods retained in panel result'}
            evaluations.append(entry)
        spec_path = write_json(case_dir / 'suite_spec.json', {'schema_version': '1.0',
            'required_tasks': frozen['protocol']['required_tasks'], 'evaluations': evaluations})
        suite = run_suite(root, spec_path, case_dir / 'suite')
        # Suite may score the valid subset, but exporter failures and absent
        # method outputs must remain visible at task level, not only panel level.
        changed = False
        for evaluation in suite['evaluations']:
            task = evaluation['task']
            declaration = next(e for e in case['evaluations'] if e['task'] == task)
            if task not in OPTIONAL_TASKS or declaration.get('unavailable_reason'):
                continue
            export_states = {r['method']: r['optional_outputs'][task] for r in cases}
            evaluation['candidate_export_states'] = export_states
            has_failure = any(e['status'] == 'failed' for e in export_states.values())
            all_absent = all(e['status'] == 'unsupported' for e in export_states.values())
            if not optional[task]:
                evaluation['status'] = 'failed' if has_failure else 'unsupported' if all_absent else 'blocked'
                evaluation['reason'] = 'See per-method export states; missing/invalid predictions are not successful evaluations'
            elif len(optional[task]) < len(panel) and evaluation['status'] == 'completed':
                evaluation['status'] = 'partial'
            changed = True
        if changed:
            states = [e['status'] for e in suite['evaluations']]
            suite['status'] = states[0] if len(set(states)) == 1 else 'partial'
            suite['counts'] = {state: states.count(state) for state in sorted(set(states))}
            write_json(case_dir / 'suite/result.json', suite)
        numeric = []
        for scored in suite['evaluations']:
            if scored.get('result'):
                detailed = read_json(case_dir / 'suite' / scored['result'])
                numeric.append(task_summary(scored, detailed))
        coverage = [{'task': e['task'], 'planned_methods': [c['id'] for c in panel],
            'submitted_methods': list(e.get('inputs', {})),
            'excluded_methods': [c['id'] for c in panel if c['id'] not in e.get('inputs', {})]} for e in evaluations]
        result['datasets'].append({'id': case['id'], 'status': suite['status'], 'counts': suite['counts'],
            'patient_id': case['patient_id'], 'section_id': case['section_id'],
            'partition': case.get('partition', 'unspecified'),
            'source_verified_identity': frozen.get('source_verified_identities', {}).get(case['id']),
            'suite': str(case_dir / 'suite/result.json'), 'suite_sha256': sha256(case_dir / 'suite/result.json'),
            'method_coverage': coverage, 'task_metrics': numeric})
        write_json(output / 'result.json', result)
    verify_frozen(frozen)
    result['completed_pairs'] = sum(r['status'] == 'completed' for r in result['applications'])
    result['status'] = 'completed' if (result['completed_pairs'] == result['planned_pairs']
        and all(d['status'] == 'completed' for d in result['datasets'])) else 'partial'
    write_json(output / 'result.json', result)
    return result


def task_summary(scored, detailed):
    # Coverage and oracle-threshold semantics precede metrics so even a bounded
    # critic excerpt retains the denominator and interpretation of the scores.
    fields = ('scope', 'common_bins', 'truth_bins', 'reference_bins', 'common_truth_coverage',
              'common_reference_coverage', 'method_bins', 'unscored_methods', 'threshold_policy',
              'zero_policy', 'score_policy', 'n_truth', 'n_eligible', 'n_calibration_excluded',
              'n_shared_called', 'n_called', 'call_rate', 'n_predictions_without_truth', 'coverage', 'n_shared_bins',
              'metrics', 'measurements', 'methods', 'tree_accuracy', 'limitations')
    return {'task': scored['task'], 'status': scored['status'],
            **{key: detailed[key] for key in fields if key in detailed}}


def critic_summary(result):
    """Only aggregate evidence goes to critic; full paths/truth never go to developer."""
    return {key: result[key] for key in ('status', 'scope', 'planned_pairs', 'completed_pairs', 'policy')} | {
        'datasets': [{'id': d['id'], 'status': d['status'], 'counts': d['counts'],
            'task_metrics_excerpt': json.dumps(d.get('task_metrics', []))[:4000],
            'excerpt_may_be_truncated': len(json.dumps(d.get('task_metrics', []))) > 4000} for d in result['datasets'][:4]],
        'datasets_omitted_from_excerpt': max(0, len(result['datasets']) - 4),
        'failures': [{k: r[k] for k in ('dataset', 'method', 'status')} for r in result['applications'] if r['status'] != 'completed'],
        'limitation': 'Completion counts are not biological accuracy; full task-specific numerical results remain in the benchmark report.'}
