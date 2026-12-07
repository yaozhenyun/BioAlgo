"""Two independent campaign processes under one explicit aggregate resource budget."""
from copy import deepcopy
from pathlib import Path
import os
import hashlib
import json
import shutil
import signal
import subprocess
import sys
import time

import yaml

from .campaign_limits import campaign_limits
from .parallel_cases import parallel_configuration, case_workers
from .util import read_json, write_json, sha256, redact


def lane_configurations(config):
    """Split the declared total budget; neither lane can silently borrow the other."""
    parallel = parallel_configuration(config)
    seeds = config.get('qualification_seeds')
    if (not isinstance(seeds, dict) or set(seeds) != {'parent', 'denovo'}
            or any(type(seed) is not int or seed < 0 for seed in seeds.values())
            or seeds['parent'] == seeds['denovo']):
        raise ValueError('Dual launch requires distinct explicit qualification_seeds for parent and denovo')
    if parallel['cpu_budget'] < 2 or parallel['memory_budget_gib'] < 2 or parallel['max_workers'] < 2:
        raise ValueError('Dual launch aggregate execution budget must support two independent lanes')
    lanes = {}
    for index, route in enumerate(('parent', 'denovo')):
        child = deepcopy(config)
        child.pop('qualification_seeds', None)
        child.pop('dual_timeout_seconds', None)
        child.update(algorithm_route=route, qualification_seed=seeds[route])
        child['execution_parallelism'] = {
            key: value // 2 + (value % 2 if index == 0 else 0) for key, value in parallel.items()}
        if route == 'denovo':
            for key in ('seed_candidate', 'lessons_file', 'research_synthesis'):
                child.pop(key, None)
        else:
            child.pop('literature_catalog', None)
        for limits in [child.get('candidate_execution_limits', {'memory_limit':'6g','cpu_limit':2}),
                       *([child['supplemental_real'].get('candidate_execution_limits', {'memory_limit':'16g','cpu_limit':2})]
                         if child.get('supplemental_real') else [])]:
            case_workers(child['execution_parallelism'], limits)
        lanes[route] = child
    return lanes


def campaign_timeout(config):
    limits = campaign_limits(config)
    default = (limits['seed_timeout_seconds'] + config.get('max_rounds', 5) * limits['round_timeout_seconds']
               + limits['qualification_timeout_seconds'] + 7200)
    value = config.get('dual_timeout_seconds', default)
    if type(value) is not int or not 60 <= value <= 7 * 86400:
        raise ValueError('Dual launcher deadline must be 60 seconds..7 days')
    return value


def _process_identity(pid):
    try:
        return Path('/proc/' + str(pid) + '/stat').read_text().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def _owned_cli_identity(job, lane):
    """Capture an independently sessioned CLI only while its actual parent is ours."""
    pid = job.get('pid')
    if type(pid) is not int or pid <= 1:
        return None
    try:
        stat = Path('/proc/' + str(pid) + '/stat').read_text().rsplit(')', 1)[1].split()
        command = Path('/proc/' + str(pid) + '/cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        if (int(stat[1]) != lane['pid'] or int(stat[2]) != pid
                or [part.decode() for part in command] != job['command']):
            return None
        return {'pid':pid, 'start_ticks':stat[19], 'process_group':pid}
    except (OSError, ValueError, UnicodeError, KeyError, IndexError):
        return None


def _bound_lane_job(path, lane):
    """Reject copied, renamed, foreign-supervisor and path-escaping records."""
    from .execution import TERMINAL_JOB_STATES
    path = Path(path).resolve()
    folder = Path(lane['folder']).resolve()
    if not path.is_relative_to(folder):
        raise ValueError('Job record escapes the current lane')
    job = read_json(path)
    if job.get('status') in TERMINAL_JOB_STATES:
        return job, None
    spec = job.get('spec', {})
    fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    identity = hashlib.sha256(json.dumps({'job_record_path':str(path),
        'fingerprint':fingerprint}, sort_keys=True).encode()).hexdigest()
    expected = {'identity_version':1, 'job_record_path':str(path),
                'identity_sha256':identity, 'name':'bioalgo-' + identity}
    if (job.get('fingerprint') != fingerprint or job.get('container') != expected
            or job.get('id') != path.parent.name or spec.get('environment', {}).get('kind') != 'docker'
            or job.get('supervisor_pid') != lane.get('pid')
            or not lane.get('process_start_ticks')
            or job.get('supervisor_identity') != lane['process_start_ticks']):
        raise ValueError('Active job ownership does not match this launcher lane')
    for field, value in [('workspace', spec.get('workspace')), ('output', job.get('output_dir'))]:
        if not value or not Path(value).resolve().is_relative_to(folder):
            raise ValueError('Job ' + field + ' escapes the current lane')
    command = job.get('command', [])
    try:
        if (command[command.index('--name') + 1] != expected['name']
                or command[command.index('--label') + 1] != 'bioalgo.job-identity=' + identity):
            raise ValueError('Docker command ownership differs from the job record')
    except (ValueError, IndexError) as exc:
        raise ValueError('Docker command ownership differs from the job record') from exc
    return job, expected


def _docker_inspect(docker, reference, *, identity=None):
    """Inspect exactly one recorded container; a narrow successful list proves absence."""
    from .execution import candidate_environment
    result = subprocess.run([docker, 'inspect', '--type', 'container', reference],
        capture_output=True, text=True, timeout=8, env=candidate_environment())
    if result.returncode:
        selector = 'name=^/' + reference + '$' if reference.startswith('bioalgo-') else 'id=' + reference
        check = subprocess.run([docker, 'ps', '-a', '--filter', selector, '--format', '{{.ID}}'],
            capture_output=True, text=True, timeout=8, env=candidate_environment())
        if check.returncode == 0 and not check.stdout.strip():
            return None
        raise RuntimeError('Recorded container absence cannot be confirmed')
    containers = json.loads(result.stdout)
    if not isinstance(containers, list) or len(containers) != 1:
        raise ValueError('Ambiguous Docker container identity')
    container = containers[0]
    cid = container.get('Id', '')
    if len(cid) != 64 or any(c not in '0123456789abcdef' for c in cid):
        raise ValueError('Invalid Docker immutable container identity')
    if identity and container.get('Config', {}).get('Labels', {}).get('bioalgo.job-identity') != identity:
        raise ValueError('Live container label differs from the current lane record')
    return container


def _finish_owned_job(path, lane, *, cli_identity=None):
    """After the lane stops, reconcile only its cryptographically named container."""
    from .execution import TERMINAL_JOB_STATES, candidate_environment
    job, owned = _bound_lane_job(path, lane)
    record = {'job_record':str(path), 'original_status':job.get('status')}
    if job.get('status') in TERMINAL_JOB_STATES:
        return {**record, 'status':'terminal', 'terminal_status':job['status']}
    docker = shutil.which('docker')
    if not docker:
        raise RuntimeError('Docker CLI unavailable for owned job reconciliation')
    # Stop a verified launch client before inspecting the daemon. Otherwise an
    # absent-name check can race with that client creating its container later.
    client_uncertain = False
    if cli_identity and _process_identity(cli_identity['pid']) == cli_identity['start_ticks']:
        try:
            if os.getpgid(cli_identity['pid']) != cli_identity['process_group']:
                raise ValueError('Recorded Docker CLI process group changed')
            os.killpg(cli_identity['process_group'], signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif not cli_identity and type(job.get('pid')) is int and _process_identity(job['pid']) is not None:
        # A reparented or recycled PID cannot be killed on record contents alone.
        # We can still remove the label-verified container, but not certify that
        # this unverified launch client will not create one after inspection.
        client_uncertain = True
    container = _docker_inspect(docker, owned['name'], identity=owned['identity_sha256'])
    if container is not None:
        removed = subprocess.run([docker, 'rm', '-f', container['Id']], capture_output=True,
            text=True, timeout=20, env=candidate_environment())
        if removed.returncode != 0:
            raise RuntimeError('Owned container cancellation command failed')
        if _docker_inspect(docker, owned['name'], identity=owned['identity_sha256']) is not None:
            raise RuntimeError('Owned container still exists after cancellation')
    if client_uncertain:
        raise RuntimeError('Container removed or absent, but launch client termination is unverified')
    before = Path(path).with_name('dual-cleanup-before.json')
    number = 0
    while before.exists():
        number += 1
        before = Path(path).with_name('dual-cleanup-before-' + str(number) + '.json')
    write_json(before, job)
    job.update(status='cancelled', cancellation_confirmed=True,
        dual_launcher_cleanup={'reason':'Launcher stopped this lane; owned container absence verified',
                               'previous_record':str(before), 'previous_sha256':sha256(before)})
    write_json(path, job)
    record.update(status='cancelled', cancellation_confirmed=True, container_name=owned['name'],
                  previous_record=str(before), previous_sha256=sha256(before), terminal_status='cancelled')
    write_json(Path(path).with_name('dual-cleanup.json'), record)
    return record


def _stop_children(processes, lanes, *, grace_seconds=30, terminate_seconds=5):
    """Request cooperative job cancellation, then reconcile owned jobs after shutdown."""
    tracked, errors, signals = {}, {}, []
    def collect():
        for route, lane in lanes.items():
            folder = Path(lane['folder']).resolve()
            if route not in processes or not folder.is_dir():
                continue
            for path in folder.rglob('job.json'):
                key = str(path.resolve())
                try:
                    job, owned = _bound_lane_job(path, lane)
                    if owned is None:
                        continue
                    tracked.setdefault(key, {'path':path.resolve(), 'route':route,
                        'cli_identity':_owned_cli_identity(job, lane)})
                    # Refresh an identity if the job was queued during the first scan.
                    if tracked[key]['cli_identity'] is None:
                        tracked[key]['cli_identity'] = _owned_cli_identity(job, lane)
                    (path.parent / 'cancel.requested').write_text(
                        'Dual launcher requests cancellation of this owned lane job.\n', encoding='utf-8')
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    errors[key] = {'job_record':key, 'status':'unresolved', 'reason':redact(exc)}
    collect()
    for route, child in processes.items():
        if child.poll() is None:
            try:
                child.send_signal(signal.SIGINT)
                signals.append({'lane':route, 'signal':'SIGINT'})
            except OSError as exc:
                errors[route] = {'lane':route, 'status':'unresolved', 'reason':'Lane interrupt failed: ' + redact(exc)}
    until = time.monotonic() + grace_seconds
    while any(child.poll() is None for child in processes.values()) and time.monotonic() < until:
        collect()
        time.sleep(min(.2, max(0, until - time.monotonic())))
    # Capture any last launch before stopping supervisors. Direct reconciliation
    # below does not depend on their daemon threads surviving.
    collect()
    for route, child in processes.items():
        if child.poll() is None:
            try:
                child.terminate()
                signals.append({'lane':route, 'signal':'SIGTERM'})
            except OSError as exc:
                errors[route] = {'lane':route, 'status':'unresolved', 'reason':'Lane termination failed: ' + redact(exc)}
    until = time.monotonic() + terminate_seconds
    for route, child in processes.items():
        if child.poll() is None:
            try:
                child.wait(timeout=max(.01, until - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    child.kill()
                    signals.append({'lane':route, 'signal':'SIGKILL'})
                    child.wait(timeout=max(.01, terminate_seconds))
                except (subprocess.TimeoutExpired, OSError) as exc:
                    errors[route] = {'lane':route, 'status':'unresolved', 'reason':'Lane process termination unconfirmed: ' + redact(exc)}
    collect()
    jobs = []
    for key, item in tracked.items():
        route = item['route']
        try:
            if processes[route].poll() is None:
                raise RuntimeError('Lane supervisor still active; terminal job record cannot be rewritten')
            jobs.append(_finish_owned_job(item['path'], lanes[route], cli_identity=item['cli_identity']))
            errors.pop(key, None)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            errors[key] = {'job_record':key, 'lane':route, 'status':'unresolved', 'reason':redact(exc)}
    return {'status':'unresolved' if errors else 'confirmed', 'jobs':jobs,
            'unresolved':list(errors.values()), 'signals':signals,
            'scope':'Only current lane job records with matching supervisor, spec, path and live container identity'}


def run_dual_campaign(root, config, run_id):
    root = Path(root).resolve()
    if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in run_id):
        raise ValueError('Safe fresh dual campaign ID required')
    lanes = lane_configurations(config)
    timeout = campaign_timeout(config)
    output = Path(config.get('campaign_output_root', root / 'runs'))
    if not output.is_absolute():
        raise ValueError('Dual campaign output root must be absolute')
    output = output.resolve()
    folder = output / run_id
    if folder.exists() or any((output / (run_id + '-' + route)).exists() for route in lanes):
        raise FileExistsError('Fresh dual launch required; existing child campaigns must not be duplicated')
    from .copykat_panel import checked_panel
    development_seeds = {seed for name in [config['development_panel'], *config.get('regression_panels', [])]
                         for seed in checked_panel(root / name)['seeds']}
    if any(child['qualification_seed'] in development_seeds for child in lanes.values()):
        raise ValueError('A lane qualification seed is already in development')
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {'schema_version':1, 'kind':'independent_parent_denovo_campaigns', 'run_id':run_id,
        'status':'running', 'aggregate_resource_budget':parallel_configuration(config),
        'timeout_seconds':timeout, 'lanes':{},
        'interpretation':'Each lane has an independent archive, model budget, qualification seed and release decision. '
            'A result in one lane does not qualify the other.',
        'resource_scope':'Scheduling caps plus host-memory allowance; Docker enforces each candidate container limit.'}
    processes, logs = {}, {}
    started = time.monotonic()
    launch_error = None
    def save():
        write_json(folder / 'status.json', manifest)
    def cleanup(reason):
        try:
            result = _stop_children(processes, manifest['lanes'])
        except Exception as exc:
            result = {'status':'unresolved', 'unresolved':[{'reason':redact(exc), 'type':type(exc).__name__}]}
        manifest['cleanup'] = {'trigger':reason, **result}
        write_json(folder / 'cleanup.json', manifest['cleanup'])
        if result['status'] != 'confirmed':
            manifest['termination_reason'] = reason
            manifest['status'] = 'cleanup_unresolved'
        save()
    save()
    try:
        for route, child_config in lanes.items():
            path = folder / (route + '.yaml')
            path.write_text(yaml.safe_dump(child_config, sort_keys=False), encoding='utf-8')
            log_path = folder / (route + '.log')
            logs[route] = log_path.open('x', encoding='utf-8')
            command = [sys.executable, '-B', '-m', 'bioalgo', '--project', str(root), 'run',
                '--config', str(path), '--run-id', run_id + '-' + route]
            process = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL,
                stdout=logs[route], stderr=subprocess.STDOUT, start_new_session=True)
            processes[route] = process
            manifest['lanes'][route] = {'status':'running', 'pid':process.pid,
                'process_start_ticks':_process_identity(process.pid), 'config':str(path), 'config_sha256':sha256(path),
                'log':str(log_path), 'folder':str(output / (run_id + '-' + route)),
                'qualification_seed':child_config['qualification_seed'], 'resource_budget':child_config['execution_parallelism']}
            save()
        while any(process.poll() is None for process in processes.values()):
            if time.monotonic() - started >= timeout:
                manifest['status'] = 'deadline_exceeded'
                cleanup('deadline_exceeded')
                break
            for route, process in processes.items():
                entry = manifest['lanes'][route]
                if process.poll() is not None and entry['status'] == 'running':
                    entry.update(status='exited', exit_code=process.returncode)
                    # An unexpectedly exited supervisor cannot enforce its Docker
                    # deadlines. Reconcile its own jobs while the other lane continues.
                    lane_cleanup = _stop_children({route:process}, {route:entry}, grace_seconds=0)
                    manifest.setdefault('lane_cleanup', {})[route] = lane_cleanup
                    if lane_cleanup['status'] != 'confirmed':
                        manifest['status'] = 'cleanup_unresolved'
                    save()
            time.sleep(1)
    except KeyboardInterrupt:
        manifest['status'] = 'interrupted'
        cleanup('interrupted')
    except BaseException as exc:
        launch_error = exc
        manifest.update(status='launcher_failed', failure={'type':type(exc).__name__, 'reason':redact(exc)})
        cleanup('launcher_failed')
    finally:
        for stream in logs.values():
            stream.close()
    # Both processes may exit between polling iterations. Reconcile active
    # records once more even on ordinary launcher completion.
    if 'cleanup' not in manifest:
        cleanup('child_exit_reconciliation')
    for route, process in processes.items():
        entry = manifest['lanes'][route]
        path = Path(entry['folder']) / 'status.json'
        try:
            result = read_json(path) if path.is_file() else {'status':'blocked','reason':'Child exited without a terminal campaign record'}
            if not isinstance(result, dict):
                raise ValueError('Child terminal campaign record is not an object')
        except (OSError, ValueError) as exc:
            result = {'status':'blocked', 'reason':'Child terminal record is unreadable', 'detail':redact(exc)}
        state = result.get('status', 'blocked')
        if state == 'running' or (state == 'qualified' and process.returncode != 0):
            state = 'interrupted' if manifest['status'] == 'interrupted' else 'blocked'
        entry.update(status=state, exit_code=process.returncode, result=result)
    if manifest['status'] == 'running':
        passed = sum(entry['status'] == 'qualified' for entry in manifest['lanes'].values())
        manifest['status'] = 'qualified' if passed == 2 else 'partially_qualified' if passed else 'not_qualified'
    save()
    if launch_error is not None:
        raise launch_error
    return {**manifest, 'manifest':str(folder / 'status.json')}
