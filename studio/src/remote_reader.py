"""Read-only BioAlgo metadata reader. Executed over SSH, on the server only.

The desktop application sends REQUEST. No candidate code or project module is
imported, no command is executed, and no server file is written by this reader.
"""
from pathlib import Path
import base64
import datetime
import hashlib
import json
import math
import os
import re
import stat
import time

ROOT = Path('/opt/bioalgo')
RUNS = ROOT / 'external_runs/cna_wgd_agent'
METRICS = ('PCC', 'Macro_AUC', 'Gain_AUC', 'Loss_AUC')
SAFE_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,150}$')
VISIBLE_RUN = re.compile(r'^(?:cluster-dual-bin25-\d{8}-c\d+|studio-\d{8}T\d{6}Z-[a-f0-9]{8})(?:-parent|-denovo)?$')
MAX_JSON = 16 * 1024 * 1024
ROUND_PATTERN = re.compile(r'^(round-\d+|seed)(?:-|$)')
TERMINAL_STATES = {'qualified', 'not_qualified', 'blocked', 'completed', 'complete', 'finished', 'failed', 'terminal_failure', 'stopped', 'cancelled', 'canceled'}


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def safe_run(name):
    if not isinstance(name, str) or not SAFE_ID.fullmatch(name):
        raise ValueError('Invalid run ID')
    p = RUNS / name
    if p.is_symlink() or not p.is_dir() or p.resolve().parent != RUNS.resolve():
        raise ValueError('Run not found')
    return p


def safe_file(run, relative):
    if not isinstance(relative, str) or len(relative) > 1500:
        raise ValueError('Invalid artifact path')
    parts = relative.split('/')
    if Path(relative).is_absolute() or not parts or any(x in ('', '.', '..') for x in parts) or '\\' in relative:
        raise ValueError('Invalid artifact path')
    p = run
    for part in parts:
        p = p / part
        if p.is_symlink():
            raise ValueError('Indirect artifact paths are not allowed')
    if not p.resolve().is_relative_to(run.resolve()) or not p.is_file():
        raise ValueError('Artifact not found')
    if not stat.S_ISREG(p.stat().st_mode):
        raise ValueError('Not a regular artifact')
    return p


def read_bytes(path, maximum, tail_bytes=None, *, boundary=None):
    """Bounded read beneath RUNS; every component is opened without symlinks."""
    base = RUNS if boundary is None else Path(boundary)
    relative = Path(path).relative_to(base)
    if any(part in ('', '.', '..') for part in relative.parts):
        raise ValueError('Invalid artifact path')
    directory = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    file_fd = None
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        file_fd = os.open(relative.parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        before = os.fstat(file_fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('Not a regular artifact')
        if tail_bytes is None and before.st_size > maximum:
            raise ValueError('Artifact exceeds viewer size limit')
        with os.fdopen(file_fd, 'rb') as stream:
            file_fd = None
            if tail_bytes is not None:
                stream.seek(max(0, before.st_size - tail_bytes))
            raw = stream.read(maximum + 1)
            after = os.fstat(stream.fileno())
        if len(raw) > maximum:
            raise ValueError('Artifact exceeds viewer size limit')
        if tail_bytes is None and (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('Artifact changed during reading; refresh to retry')
        return raw
    finally:
        if file_fd is not None:
            os.close(file_fd)
        os.close(directory)


def read_json(path, fallback=None):
    try:
        result = json.loads(read_bytes(path, MAX_JSON).decode('utf-8'))
        return fallback if isinstance(fallback, dict) and not isinstance(result, dict) else result
    except (OSError, ValueError, UnicodeError):
        return fallback


def finite(value):
    return value if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) else None


def mapping(value):
    return value if isinstance(value, dict) else {}


def records(value):
    return [x for x in value if isinstance(x, dict)] if isinstance(value, list) else []


def modified(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0


def metric_cell(value):
    if isinstance(value, dict):
        return {'value': finite(value.get('mean')), 'defined': value.get('defined'), 'planned': value.get('planned')}
    return {'value': finite(value), 'defined': None, 'planned': None}


def metric_row(identifier, candidate, baseline, **extra):
    candidate, baseline = mapping(candidate), mapping(baseline)
    return {'id': str(identifier), 'candidate': {m: metric_cell(candidate.get(m)) for m in METRICS},
            'baseline': {m: metric_cell(baseline.get(m)) for m in METRICS}, **extra}


def compact_status(status):
    if not isinstance(status, dict):
        return {'status': 'unknown'}
    fields = ('status', 'run_id', 'algorithm_route', 'rounds', 'attempted_rounds',
              'measured_candidate_count', 'failed_stage', 'category', 'reason', 'scientific_qualification')
    out = {k: status[k] for k in fields if k in status}
    provider = status.get('provider') or {}
    if not isinstance(provider, dict):
        provider = {}
    out['provider'] = {k: provider.get(k) for k in ('request_count', 'reported_token_usage')}
    out['provider']['unknown_completions'] = len(provider.get('unknown_completion') or [])
    return out


def process_scan(proc_root=Path('/proc')):
    found = []
    uid = os.getuid()
    studio_runs = {}
    registered_lanes = {str(ROOT/'runtime/studio/lane.py')}
    try:
        registry=json.loads(read_bytes(ROOT/'runtime/studio-control-config.json',1024*1024,boundary=ROOT/'runtime'))
        for entry in mapping(registry.get('releases')).values():
            controller=Path(str(mapping(entry).get('controller','')))
            if controller.is_relative_to(ROOT/'runtime/releases') and controller.name=='control.py':
                registered_lanes.add(str(controller.with_name('lane.py')))
    except (ValueError,OSError):pass
    for run in RUNS.glob('studio-*-*'):
        if run.is_symlink() or not run.is_dir() or not VISIBLE_RUN.fullmatch(run.name):
            continue
        marker = read_json(run/'studio-owner.json', {})
        invocation = marker.get('invocation_id')
        route = 'parent' if run.name.endswith('-parent') else 'denovo' if run.name.endswith('-denovo') else None
        if invocation and route:
            studio_runs[(invocation, route)] = run.name
    for item in proc_root.iterdir():
        if not item.name.isdigit():
            continue
        try:
            if item.stat().st_uid != uid:
                continue
            first = (item/'stat').read_text().rsplit(')', 1)[1].split()
            if first[0] in ('Z', 'X', 'x'):
                continue
            args = (item / 'cmdline').read_bytes().decode('utf-8', 'replace').split('\0')
            # Do not return arguments, environment variables or credentials.
            module = next((args[i+1] for i, a in enumerate(args[:-1]) if a == '-m'), None)
            is_campaign = module in ('bioalgo.cli', 'bioalgo') and 'run' in args and '--run-id' in args
            launch = next((a for a in args if a.startswith(str(ROOT/'runtime/launches')+'/') and a.endswith('/launch.py')), None)
            is_launcher = launch is not None
            studio_lane = next((a for a in args if a in registered_lanes),None)
            studio_run = None
            if studio_lane and studio_lane in args:
                index = args.index(studio_lane)
                if len(args) > index+2:
                    studio_run = studio_runs.get((args[index+1], args[index+2]))
            if not (is_campaign or is_launcher or studio_run):
                continue
            run_id = studio_run or (args[args.index('--run-id')+1] if is_campaign else Path(launch).parent.name)
            if not VISIBLE_RUN.fullmatch(run_id):
                continue
            last = (item/'stat').read_text().rsplit(')', 1)[1].split()
            if last[19] != first[19] or last[0] in ('Z', 'X', 'x') or item.stat().st_uid != uid:
                continue
            found.append({'pid': int(item.name), 'uid': uid, 'start_ticks': last[19], 'state': last[0],
                          'runs': [run_id], 'role': 'supervisor' if is_launcher else 'campaign',
                          'observed_live': True})
        except (OSError, ValueError, IndexError):
            pass
    return found


def list_runs():
    groups = {}
    processes = process_scan()
    for p in RUNS.iterdir():
        if not p.is_dir() or p.is_symlink() or not SAFE_ID.fullmatch(p.name):
            continue
        if not VISIBLE_RUN.fullmatch(p.name):
            continue
        base = re.sub(r'-(parent|denovo)$', '', p.name)
        group = groups.setdefault(base, {'id': base, 'lanes': [], 'updated': 0, 'status': 'unknown'})
        st = read_json(p/'status.json', {})
        updated = modified(p/'status.json') or modified(p)
        group['updated'] = max(group['updated'], updated)
        if p.name == base:
            group['status'] = st.get('status', 'unknown')
        else:
            group['lanes'].append({'id': p.name, 'route': 'parent' if p.name.endswith('-parent') else 'denovo',
                                   **compact_status(st)})
    result = sorted(groups.values(), key=lambda x: x['updated'], reverse=True)
    for r in result:
        r['lanes'].sort(key=lambda x: x['route'])
        own = [p for p in processes if p['role'] == 'campaign' and any(lane['id'] in p['runs'] for lane in r['lanes'])]
        r['process_live'] = bool(own)
        if own:
            r['status'] = 'paused' if all(p['state'] in ('T', 't') for p in own) else 'running'
        elif r['status'] == 'unknown' and r['lanes']:
            states = {str(lane.get('status', 'unknown')).lower() for lane in r['lanes']}
            if states <= {'completed', 'complete', 'finished', 'not_qualified', 'qualified', 'blocked'}:
                r['status'] = 'completed'
            elif states & {'failed', 'terminal_failure'}:
                r['status'] = 'failed'
            elif states <= {'stopped', 'cancelled', 'canceled', 'paused'}:
                r['status'] = 'stopped'
            elif states & {'running', 'active', 'started'}:
                r['status'] = 'interrupted'
    return {'runs': result[:80], 'checked_at': utc(), 'processes': processes,
            'server': 'bioalgo-server', 'root': str(ROOT), 'read_only': True}


def events_tail(run):
    p = run/'campaign-events.jsonl'
    try:
        lines = read_bytes(p, 100000, tail_bytes=100000).decode('utf-8', 'replace').splitlines()
        rows = []
        for line in lines:
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    continue
                payload = obj.get('payload', {})
                if not isinstance(payload, dict):
                    payload = {}
                rows.append({'sequence': obj.get('sequence'), 'event': obj.get('event'),
                             'time': obj.get('time_unix'), 'stage': payload.get('name'),
                             'rounds': payload.get('rounds'), 'category': payload.get('category')})
            except ValueError:
                pass
        return rows[-100:]
    except (OSError, ValueError):
        return []


def stages(run):
    rows = []
    p = run/'stages'
    if not p.is_dir() or p.is_symlink():
        return rows
    for stage in p.iterdir():
        if not stage.is_dir() or stage.is_symlink():
            continue
        attempts = sorted(p for p in stage.glob('attempt-*') if p.is_dir() and not p.is_symlink())
        if not attempts:
            continue
        attempt = attempts[-1]
        failure = read_json(attempt/'failure.json', {})
        # Stage receipts live one level above attempts in the current runtime.
        # An older receipt must not complete a newer retry that is still running.
        started = attempt/'started.json'
        stage_receipt = stage/'complete.json'
        result_ready = read_json(attempt/'result.json') is not None
        complete = read_json(attempt/'complete.json') is not None
        complete |= (read_json(stage_receipt) is not None and modified(stage_receipt) >= modified(started))
        state = 'failed' if failure else ('completed' if complete else 'result_ready' if result_ready else 'unconfirmed')
        rows.append({'name': stage.name, 'status': state, 'attempt': attempt.name,
                     'updated': modified(attempt), 'started': modified(started) or None,
                     'category': failure.get('category'), 'reason': str(failure.get('reason', ''))[:1200]})
    return sorted(rows, key=lambda x: (x['started'] or x['updated'], x['name']))


def jsonl_tail(path, limit=160000):
    try:
        raw = read_bytes(path, limit, tail_bytes=limit).decode('utf-8', 'replace')
    except (OSError, ValueError):
        return []
    result = []
    for line in raw.splitlines():
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                result.append(value)
        except ValueError:
            pass
    return result


def stage_role(name):
    suffix = ROUND_PATTERN.sub('', name or '').lower()
    roles = [('ideas', 'idea_generator'), ('wgd', 'evaluation'), ('research', 'researcher'), ('plan', 'experiment_manager'),
             ('development', 'evaluation'), ('develop', 'algorithm_developer'), ('review', 'code_reviewer'),
             ('analysis', 'performance_analyst'), ('visualization-page', 'report_builder'),
             ('visualization', 'visualization_agent'), ('figures', 'figure_generator'), ('semantic', 'semantic_validator'),
             ('real', 'evaluation'), ('reference', 'evaluation'), ('measure', 'evaluation')]
    return next((role for fragment, role in roles if fragment in suffix), 'runtime')


def activity(name, all_stages=None, all_events=None, processes=None, status=None):
    """Small live snapshot; no candidate matrices, prompts, or provider messages."""
    run = safe_run(name)
    all_stages = stages(run) if all_stages is None else all_stages
    all_events = events_tail(run) if all_events is None else all_events
    processes = process_scan() if processes is None else processes
    status = compact_status(read_json(run/'status.json', {})) if status is None else status
    own = [p for p in processes if p.get('role') == 'campaign' and name in p.get('runs', [])]
    live = bool(own)
    paused = live and all(p.get('state') in ('T', 't') for p in own)
    latest = all_stages[-1] if all_stages else None
    # Events resolve timestamps that may be equal on coarse filesystems.
    stage_events = [e for e in all_events if isinstance(e.get('stage'), str)]
    if stage_events:
        latest = next((s for s in all_stages if s['name'] == stage_events[-1]['stage']), latest)
    stage_name = latest['name'] if latest else None
    match = ROUND_PATTERN.match(stage_name or '')
    rid = match.group(1) if match else ('round-001' if str(stage_name).startswith('denovo-ideas') else None)
    unfinished = bool(latest and latest['status'] in ('unconfirmed', 'result_ready'))
    raw_state = str(status.get('status', 'unknown')).lower()
    if paused:
        state = 'paused'
    elif live:
        state = 'running'
    elif raw_state in TERMINAL_STATES:
        state = 'completed' if raw_state in ('completed', 'complete', 'finished') else raw_state
    elif raw_state in ('paused', 'pausing'):
        state = raw_state
    elif unfinished or raw_state in ('running', 'started', 'active'):
        state = 'interrupted'
    else:
        state = raw_state
    request = None
    if latest and unfinished:
        # The actual runtime ledger is lane-global. Bind requests to this stage
        # by explicit stage identity or timestamp AND expected role; stale pending
        # requests from previous stages must never impersonate the current agent.
        rows = jsonl_tail(run/'model_requests.jsonl')
        pending = {}
        for row in rows:
            request_id = row.get('request_id')
            if not isinstance(request_id, str):
                continue
            if row.get('event') == 'request_start':
                pending[request_id] = row
            elif row.get('event') in ('request_end', 'request_failed', 'request_error'):
                pending.pop(request_id, None)
        expected_role = stage_role(stage_name)
        linked = []
        for row in pending.values():
            request_stage = row.get('stage') or row.get('stage_name')
            timestamp = finite(row.get('timestamp'))
            role_matches = row.get('role') == expected_role
            time_matches = timestamp is not None and latest.get('started') is not None and timestamp >= latest['started']
            if request_stage == stage_name or (request_stage is None and role_matches and time_matches):
                linked.append(row)
        if linked:
            row = linked[-1]
            role = row.get('role')
            role = role if isinstance(role, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,80}', role) else None
            request = {'status': 'pending' if live and not paused else 'interrupted' if not live else 'paused',
                       'role': role, 'started_at': finite(row.get('timestamp')),
                       'pending_count': len(linked), 'association': 'stage' if row.get('stage') or row.get('stage_name') else 'stage_time_and_role'}
    role = request.get('role') if request and request.get('role') else stage_role(stage_name)
    round_stages = [s for s in all_stages if rid and (s['name'] == rid or s['name'].startswith(rid+'-'))]
    return {'jobs': studio_job_progress(run, latest), 'usage': studio_usage(run), 'round_stages': round_stages, 'run_id': name, 'round_id': rid, 'stage': stage_name, 'subagent': role,
            'stage_kind': 'scientific_evaluation' if role == 'evaluation' else 'model_subagent' if request else 'workflow',
            'subagent_source': 'model_ledger' if request else 'stage_name',
            'status': state, 'recorded_status': raw_state, 'process_live': live,
            'stage_status': ('paused' if paused else 'running' if live else 'interrupted') if unfinished else (latest or {}).get('status'),
            'request': request, 'updated_at': max([modified(run/'status.json')] + [s['updated'] for s in all_stages]),
            'progress': {'completed_stages': sum(s['status'] == 'completed' for s in round_stages),
                         'observed_stages': len(round_stages), 'total_stages': None,
                         'note': 'Observed stages only; dynamic retries and branches prevent a fixed total.'},
            'checked_at': utc()}


def artifact_descriptor(run, path, kind, expected_sha=None):
    try:
        path = Path(path)
        relative = str(path.relative_to(run)) if path.is_absolute() else str(path)
        p = safe_file(run, relative)
        return {'path': relative, 'name': p.name, 'kind': kind, 'bytes': p.stat().st_size,
                'expected_sha256': expected_sha}
    except (OSError, ValueError):
        return None


def round_ids(run, all_stages):
    ids = {p.stem for p in (run/'archive').glob('*.json')} if (run/'archive').is_dir() else set()
    ids |= {p.name[:-len('-feedback.json')] for p in run.glob('round-*-feedback.json')}
    if (run/'seed-feedback.json').is_file():
        ids.add('seed')
    for item in all_stages:
        m = ROUND_PATTERN.match(item['name'])
        if m:
            ids.add(m.group(1))
    return sorted((x for x in ids if re.fullmatch(r'round-\d+|seed', x)),
                  key=lambda x: -1 if x == 'seed' else int(x.split('-')[1]))


def round_summary(run, rid):
    archive = read_json(run/'archive'/(rid+'.json'), {})
    feedback = read_json(run/(rid+'-feedback.json'), {})
    gate = mapping(feedback.get('gates'))
    checks = mapping(gate.get('checks'))
    identity = mapping(feedback.get('measurement_identity'))
    return {'id': rid, 'parent_id': identity.get('parent_id', archive.get('parent_id')),
            'code_sha256': identity.get('code_sha256', mapping(archive.get('code')).get('sha256')),
            'correctness': archive.get('correctness'), 'measured': bool(feedback.get('development') or feedback.get('real_public_selection')),
            'qualified': gate.get('qualified'), 'checks_passed': sum(v is True for v in checks.values()),
            'checks_total': len(checks), 'main_real': real_means(feedback.get('real_public_selection') or {})}


def real_means(real):
    patients = mapping(mapping(real).get('patients'))
    expected = {'P2', 'P5', 'P6', 'P9'}
    complete = set(patients) == expected
    result = {}
    for method in ('candidate', 'CopyKAT'):
        result[method] = {}
        for metric in METRICS:
            vals = [finite(mapping(mapping(x).get(method)).get(metric)) for x in patients.values()]
            valid = [x for x in vals if x is not None]
            # Only a complete equal-patient mean is displayed. Missing != zero.
            result[method][metric] = sum(valid)/len(valid) if complete and valid and len(valid)==len(vals) else None
    result['patient_count'] = len(patients)
    result['expected_patients'] = sorted(expected)
    result['complete_patient_set'] = complete
    return result


def figure_metadata(fig, case, run_id, rid):
    """Match scientific identities, never the ordinal prefix of a figure file."""
    case = mapping(case)
    kind = str(fig.get('type') or 'figure')
    raw_id = str(fig.get('id') or Path(str(fig.get('file') or '')).stem)
    semantic_id = re.sub(r'^\d+-', '', raw_id)
    case_id = case.get('id')
    mode = case.get('reference_mode')
    facet = semantic_id[len(str(case_id))+1:] if case_id and semantic_id.startswith(str(case_id)+'-') else semantic_id
    if case_id and case.get('kind') and (mode or case.get('kind') != 'simulation'):
        key = json.dumps([case.get('kind'), mode, str(case_id), kind, facet], separators=(',', ':'), ensure_ascii=False)
        matching = 'case_identity'
    elif fig.get('comparison_key') and fig.get('scope'):
        key = json.dumps([fig['scope'], fig['comparison_key'], kind], separators=(',', ':'), ensure_ascii=False)
        matching = 'explicit_identity'
    else:
        # metrics-001 may refer to a different cohort in another run.
        key = json.dumps([run_id, rid, raw_id], separators=(',', ':'))
        matching = 'unscoped'
    panel_states = mapping(mapping(case.get('display_sampling')).get('panel_states'))
    aliases = {'current': 'candidate', 'candidate': 'candidate', 'CopyKAT': 'CopyKAT',
               'copykat': 'CopyKAT', 'truth': 'truth', 'incumbent': 'incumbent'}
    # Case-level panel evidence describes genome/spatial comparison figures.
    # It cannot prove that a separate H&E photo or ablation contains CopyKAT.
    methods = [aliases[k] for k, state in panel_states.items() if k in aliases and state == 'rendered'] if kind in ('cna_heatmap', 'spatial') else []
    if kind == 'subclone_partition':
        aliases = {'ground_truth': 'truth', 'candidate': 'candidate', 'parent': 'parent'}
        panel_states = {name: state for name, state in mapping(fig.get('panel_states')).items() if name in aliases}
        methods = [label for name, label in aliases.items() if panel_states.get(name) == 'rendered']
    else:
        explicit = fig.get('method')
        if isinstance(explicit, str) and explicit in aliases:
            methods = [aliases[explicit]]
        elif isinstance(fig.get('methods'), list):
            methods = [aliases[x] for x in fig['methods'] if isinstance(x, str) and x in aliases]
    return {'comparison_key': key, 'matching_status': matching, 'case_id': case_id,
            'case_kind': case.get('kind'), 'reference_mode': mode, 'truth_scope': case.get('truth_scope'),
            'methods': list(dict.fromkeys(methods)), 'panel_states': panel_states,
            'panel_reasons': {k: v for k, v in mapping(fig.get('panel_reasons')).items() if k in panel_states}, 'parent_id': fig.get('parent_id'),
            'baseline_only': methods == ['CopyKAT'],
            'presentation': 'standalone' if len(methods) == 1 else 'shared_panel' if methods else 'unspecified'}


def append_figure_inventory(run, rid, manifest_path, manifest, result, *, partitions_only=False):
    case_index = {}
    for case in records(manifest.get('cases')):
        for fig in records(case.get('figures')):
            if isinstance(fig.get('file'), str) and fig['file']:
                case_index[fig['file']] = case
    seen = set()
    for fig in records(manifest.get('figure_inventory')) + records(manifest.get('metric_figures')):
        if not isinstance(fig.get('file'), str) or not fig['file'] or fig['file'] in seen:
            continue
        if partitions_only:
            filename = Path(fig['file'])
            if (fig.get('type') != 'subclone_partition' or filename.is_absolute()
                    or '..' in filename.parts or filename.suffix.lower() != '.png'
                    or not re.fullmatch('[a-f0-9]{64}', str(fig.get('sha256') or ''))):
                continue
        seen.add(fig['file'])
        metadata = figure_metadata(fig, case_index.get(fig['file']), run.name, rid)
        fdesc = artifact_descriptor(run, manifest_path.parent/fig['file'], 'image', fig.get('sha256'))
        if fdesc:
            result['figures'].append({**fdesc, **{k: fig.get(k) for k in ('id', 'title', 'caption', 'type')}, **metadata, 'explanation': studio_figure_explanation(fig, case_index.get(fig['file']))})
        else:
            result['missing_figures'].append({'file': fig['file'], 'id': fig.get('id'), 'status': 'unavailable', **metadata})


def figure_bundle(run, rid):
    result = {'figures': [], 'missing_figures': [], 'figure_status': 'not_generated', 'figure_limitations': [], 'case_metrics': []}
    viz = read_json(run/'visualizations/index.json', {})
    report = next((x for x in reversed(records(viz.get('reports'))) if x.get('candidate_id') == rid), None)
    if not report:
        return result
    desc = artifact_descriptor(run, report.get('manifest', ''), 'figure_manifest', report.get('manifest_sha256'))
    if not desc:
        result.update(figure_status='unavailable', figure_limitations=['Recorded visualization manifest is unavailable.'])
        return result
    try:
        manifest_path = safe_file(run, desc['path'])
        manifest_raw = read_bytes(manifest_path, MAX_JSON)
        manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
        if desc['expected_sha256'] and manifest_sha != desc['expected_sha256']:
            raise ValueError('Figure manifest differs from its recorded identity; refresh before viewing.')
        manifest = json.loads(manifest_raw)
        if not isinstance(manifest, dict) or manifest.get('candidate_id') != rid:
            raise ValueError('Figure manifest belongs to a different candidate.')
    except (OSError, ValueError) as error:
        result.update(figure_status='identity_mismatch', figure_limitations=[str(error)])
        return result
    result.update(figure_manifest_sha256=manifest_sha, figure_status=manifest.get('visualization_status'),
                  figure_identity={k: manifest.get(k) for k in ('candidate_id', 'pre_round_incumbent_id', 'qualification_status')},
                  figure_limitations=manifest.get('limitations') if isinstance(manifest.get('limitations'), list) else [])
    append_figure_inventory(run, rid, manifest_path, manifest, result)
    if not any(fig.get('type') == 'subclone_partition' for fig in records(manifest.get('figure_inventory'))):
        supplement_path = run/'visualizations'/'subclone-partitions'/str(rid)/'manifest.json'
        if supplement_path.is_file():
            supplement = read_json(supplement_path, {})
            if supplement.get('candidate_id') == rid and supplement.get('source_manifest_sha256') == manifest_sha:
                append_figure_inventory(run, rid, supplement_path, supplement, result, partitions_only=True)
            else:
                result['figure_limitations'].append('Subclone map supplement does not match this round and manifest.')
    result['figure_expected_count'] = len(result['figures']) + len(result['missing_figures'])
    if result['missing_figures']:
        result['figure_limitations'] = list(result['figure_limitations']) + [
            str(len(result['missing_figures'])) + ' recorded figure artifact(s) are unavailable; absence is not a successful result.']
    result['case_metrics'] = [{k: x.get(k) for k in ('id', 'kind', 'family', 'scenario', 'seed', 'reference_mode', 'metrics', 'measurement_status', 'truth_scope')}
                              for x in records(manifest.get('cases'))]
    return result


def run_detail(name, requested_round=None, _context=None, _include_rounds=True):
    run = safe_run(name)
    st = compact_status(read_json(run/'status.json', {}))
    context = _context or {}
    all_stages = context.get('stages') if 'stages' in context else stages(run)
    ids = round_ids(run, all_stages)
    if requested_round is not None and requested_round not in ids:
        raise ValueError('Round not found')
    rid = requested_round or (ids[-1] if ids else None)
    rounds = [round_summary(run, r) for r in ids] if _include_rounds else []
    events = context.get('events') if 'events' in context else events_tail(run)
    processes = context.get('processes') if 'processes' in context else process_scan()
    result = {'run_id': name, 'status': st, 'checked_at': utc(), 'rounds': rounds,
              'selected_round': rid, 'stages': all_stages, 'events': events,
              'processes': [p for p in processes if name in p['runs'] or re.sub(r'-(parent|denovo)$', '', name) in p['runs']],
              'artifacts': [], 'figures': [], 'tables': {}, 'checks': {}, 'proposal': None}
    result['process_live'] = any(p['role'] == 'campaign' and name in p['runs'] for p in result['processes'])
    result['activity'] = activity(name, all_stages, events, processes, st)
    result['knowledge_snapshot'] = read_json(run/'knowledge_snapshot/receipt.json', None)
    result['workflow'] = read_json(run/'workflow_sources/effective-source-map.json', {})
    if rid is None:
        return result
    archive = read_json(run/'archive'/(rid+'.json'), {})
    feedback = read_json(run/(rid+'-feedback.json'), {})
    result['proposal'] = archive.get('proposal')
    result['round_decision'] = read_json(run/'round-decisions'/(rid+'.json'), None)
    result['vision_input'] = read_json(run/(rid+'-vision-input.json'), None)
    archive_sha = mapping(archive.get('code')).get('sha256')
    measured_sha = mapping(feedback.get('measurement_identity')).get('code_sha256')
    result['code_identity_consistent'] = archive_sha == measured_sha if archive_sha and measured_sha else None
    result['checks'] = mapping(mapping(feedback.get('gates')).get('checks'))
    result['comparison_summary'] = feedback.get('comparison_summary')
    result['wgd'] = feedback.get('wgd')
    result['wgd_real'] = feedback.get('wgd_real')
    result['wgd_qualification'] = feedback.get('wgd_qualification')
    result['cna_qualified'] = mapping(mapping(feedback.get('gates')).get('cna_only_gate')).get('qualified')
    artifacts = []
    code = mapping(archive.get('code'))
    if code.get('path'):
        desc = artifact_descriptor(run, code['path'], 'code', code.get('sha256'))
        if desc:
            artifacts.append(desc)
    # Include a developing candidate before it has been accepted into the archive.
    candidates = sorted((run/'stages').glob(rid+'-develop*/attempt-*/workers/*/candidate.py'), key=modified, reverse=True)
    if not artifacts and candidates:
        desc = artifact_descriptor(run, candidates[0], 'code')
        if desc:
            artifacts.append(desc)
    if artifacts:
        for basename in ('design.md', 'implementation.md'):
            desc = artifact_descriptor(run, Path(artifacts[0]['path']).parent/basename, 'design')
            if desc:
                artifacts.append(desc)
    for suffix, kind in (('-feedback.json', 'feedback'), ('-comparison.json', 'comparison'), ('-analysis-feedback.json', 'analysis')):
        desc = artifact_descriptor(run, rid+suffix, kind)
        if desc:
            artifacts.append(desc)
    for pattern, kind in [(rid+'-analysis*/attempt-*/workers/*/analysis.md', 'analysis'),
                          (rid+'-review*/attempt-*/workers/*/review.json', 'review'),
                          (rid+'-plan*/attempt-*/workers/*/experiment.json', 'proposal')]:
        matches = sorted((run/'stages').glob(pattern), key=modified, reverse=True)
        if matches:
            desc = artifact_descriptor(run, matches[0], kind)
            if desc:
                artifacts.append(desc)
    for rel, kind in [(str(p.relative_to(run)), 'decision') for p in sorted((run/'round-decisions').glob(rid+'*')) if p.is_file()] + [(rid+'-vision-input.json','vision'),('knowledge_snapshot/receipt.json','knowledge')]:
        desc=artifact_descriptor(run,rel,kind)
        if desc:artifacts.append(desc)
    result['artifacts'] = artifacts
    sim = []
    for row in records(feedback.get('development')):
        sim.append(metric_row(row.get('family', '')+' / '+row.get('scenario', ''),
                              mapping(row.get('metrics')).get('candidate', {}), mapping(row.get('metrics')).get('CopyKAT', {}),
                              scope='supplied_reference', coverage=row.get('coverage'), failures=len(row.get('failures') or []),
                              negative_rmse=row.get('negative_rmse'), negative_altered_fraction=row.get('negative_altered_fraction'),
                              execution_summaries=row.get('execution_summaries')))
    real = mapping(feedback.get('real_public_selection'))
    tables = {'simulation': sim, 'reference_free': [], 'patients': [], 'sections': [], 'supplemental': [], 'he': []}
    for row in records(mapping(real.get('reference_capability')).get('metrics')):
        tables['reference_free'].append(metric_row(row.get('family', '')+' / '+row.get('scenario', ''),
            mapping(row.get('metrics')).get('candidate', {}), mapping(row.get('metrics')).get('CopyKAT', {}),
            scope='reference_free', coverage=row.get('coverage'), failures=len(row.get('failures') or []),
            negative_rmse=row.get('negative_rmse'), negative_altered_fraction=row.get('negative_altered_fraction'),
            execution_summaries=row.get('execution_summaries')))
    for field in ('patients', 'sections'):
        for identifier, row in mapping(real.get(field)).items():
            row = mapping(row)
            tables[field].append(metric_row(identifier, row.get('candidate', {}), row.get('CopyKAT', {}),
                scope=row.get('scope', ''), coverage=row.get('domain_coverage'),
                provisional=row.get('formal_ground_truth_accepted') is False or re.match(r'^(P2|P5|P9)(_|$)', str(identifier)) is not None,
                status=row.get('status'), n_entries=mapping(row.get('candidate')).get('n_entries')))
    for row in records(mapping(feedback.get('supplemental_copykat')).get('patient_metrics')):
        tables['supplemental'].append(metric_row(row.get('patient_id'), row.get('candidate', {}), row.get('CopyKAT', {}),
                                                scope=' / '.join(row.get('regions', []))))
    for identifier, row in mapping(mapping(real.get('image_ablation')).get('patients')).items():
        row = mapping(row)
        tables['he'].append(metric_row(identifier, row.get('with_he', {}), row.get('without_he', {}),
                                      scope=row.get('scope', ''), paired=row.get('paired_inputs_verified')))
    result['tables'] = tables
    result['real_scope'] = real.get('scope')
    result['reference_summary'] = mapping(real.get('reference_capability')).get('summary')
    result['main_real'] = real_means(real)
    result.update(figure_bundle(run, rid))
    return result


def comparison_item(detail, role, label):
    return {'id': detail['run_id']+':'+str(detail['selected_round']), 'label': label, 'role': role,
            'run_id': detail['run_id'], 'round_id': detail['selected_round'], 'candidate_id': detail['selected_round'],
            'main_real': detail.get('main_real', {}), 'tables': detail.get('tables', {}),
            'wgd':detail.get('wgd'),'wgd_real':detail.get('wgd_real'),'cna_qualified':detail.get('cna_qualified'),
            'case_metrics': detail.get('case_metrics', []), 'figures': detail.get('figures', []),
            'missing_figures': detail.get('missing_figures', []), 'figure_status': detail.get('figure_status'),
            'figure_limitations': detail.get('figure_limitations', []),
            'available': bool(detail.get('figures') or any(detail.get('tables', {}).values())),
            'reason': None if detail.get('figures') or any(detail.get('tables', {}).values()) else 'No measurements or figures recorded for this round.',
            'scope': detail.get('real_scope'), 'code_identity_consistent': detail.get('code_identity_consistent'),
            'comparability': 'unverified', 'delta_allowed': False,
            'scope_warning': 'Each source retains its original evaluation scope. Cross-round comparability has not been verified.'}


def seed_provenance(run):
    """Follow the frozen seed only when its recorded code hash verifies the source."""
    seed = read_json(run/'archive/seed.json', {})
    code = mapping(seed.get('code'))
    sha = code.get('sha256')
    source_path = code.get('path')
    if not isinstance(sha, str) or not isinstance(source_path, str):
        return None
    try:
        parts = Path(source_path).relative_to(RUNS).parts
        if len(parts) < 2 or parts[0] == run.name:
            return None
        source = safe_run(parts[0])
        # Source identity must come from the frozen seed record, never a global latest parent.
        matches = []
        for archived in (source/'archive').glob('*.json'):
            candidate = archived.stem
            if not re.fullmatch(r'round-\d+|seed', candidate):
                continue
            meta = read_json(archived, {})
            feedback = read_json(source/(candidate+'-feedback.json'), {})
            if mapping(meta.get('code')).get('sha256') == sha and mapping(feedback.get('measurement_identity')).get('code_sha256') == sha:
                matches.append((source.name, candidate))
        return matches[0] if len(matches) == 1 else None
    except (OSError, ValueError):
        return None


def baseline_item(detail):
    item = comparison_item(detail, 'baseline', 'CopyKAT baseline')
    item['id'] += ':CopyKAT'
    item['candidate_id'] = 'CopyKAT'
    item['source_method'] = 'CopyKAT'
    item['main_real'] = {**detail.get('main_real', {}), 'candidate': detail.get('main_real', {}).get('CopyKAT', {})}
    # Preserve domains; H&E with/without is a candidate ablation, not CopyKAT.
    item['tables'] = {key: [{**row, 'candidate': row['baseline']} for row in rows]
                      for key, rows in detail.get('tables', {}).items() if key != 'he'}
    item['case_metrics'] = [{**row, 'metrics': {**mapping(row.get('metrics')),
                             'candidate': mapping(row.get('metrics')).get('CopyKAT', {})}}
                            for row in detail.get('case_metrics', []) if mapping(row.get('metrics')).get('CopyKAT')]
    item['figures'] = [fig for fig in detail.get('figures', []) if 'CopyKAT' in fig.get('methods', [])]
    item['missing_figures'] = [fig for fig in detail.get('missing_figures', []) if 'CopyKAT' in fig.get('methods', [])]
    item['available'] = bool(item['figures'] or any(item['tables'].values()))
    shared = any(not fig.get('baseline_only') for fig in item['figures'])
    item['reason'] = ('CopyKAT is the baseline panel in the original figure; candidate and truth panels are retained.' if shared else
                      None if item['figures'] else 'No verified CopyKAT figure. Recorded baseline metrics remain available.')
    item['comparability'] = 'paired_source'
    item['scope_warning'] = 'CopyKAT metrics come from the same feedback. Only figures confirmed to include CopyKAT are shown.'
    return item


def comparisons(name, requested_round=None):
    run = safe_run(name)
    context = {'stages': stages(run), 'events': events_tail(run), 'processes': process_scan()}
    ids = round_ids(run, context['stages'])
    if requested_round is not None and requested_round not in ids:
        raise ValueError('Round not found')
    rid = requested_round or (ids[-1] if ids else None)
    if rid is None:
        return {'items': [], 'run_id': name, 'round_id': None, 'scope': 'No candidate results', 'checked_at': utc()}
    current = run_detail(name, rid, context, False)
    items = [comparison_item(current, 'current', 'Selected · '+rid)]
    earlier = [x for x in ids[:ids.index(rid)] if x != 'seed']
    for previous in reversed(earlier[-12:]):
        items.append(comparison_item(run_detail(name, previous, context, False), 'previous', previous))
    if 'seed' in ids and rid != 'seed':
        seed = run_detail(name, 'seed', context, False)
        seed_item = comparison_item(seed, 'seed', 'Initial parent for this run')
        if not seed_item['available']:
            provenance = seed_provenance(run)
            if provenance:
                seed_item = comparison_item(run_detail(*provenance, _include_rounds=False), 'seed', 'Initial parent for this run')
                seed_item['provenance'] = {'source_run_id': provenance[0], 'source_round_id': provenance[1], 'verified_by': 'frozen_seed_code_sha256'}
        items.append(seed_item)
    elif 'seed' not in ids:
        items.append({'id': name+':seed', 'role': 'seed', 'label': 'Initial parent for this run', 'run_id': name,
                      'round_id': 'seed', 'candidate_id': 'seed', 'available': False, 'figures': [], 'tables': {},
                      'main_real': {}, 'case_metrics': [], 'reason': 'No verified initial parent for this route. Another batch is not substituted.'})
    items.append(baseline_item(current))
    return {'items': items, 'run_id': name, 'round_id': rid, 'checked_at': utc(),
            'scope': 'Figures match by case, reference mode and type. Metrics retain their original scope. No unverified cross-round deltas.',
            'previous_rounds_total': len(earlier), 'previous_rounds_included': min(len(earlier), 12)}


def read_artifact(name, relative, expected_sha=None):
    run = safe_run(name)
    p = safe_file(run, relative)
    image_types = {'.png':'image/png', '.jpg':'image/jpeg', '.jpeg':'image/jpeg', '.webp':'image/webp', '.gif':'image/gif'}
    ext = p.suffix.lower()
    if ext not in image_types and ext not in ('.py', '.md', '.json', '.txt', '.csv', '.tsv', '.diff'):
        raise ValueError('Unsupported artifact type')
    if p.stat().st_size > 12*1024*1024:
        raise ValueError('Artifact exceeds the 12 MB viewer limit')
    raw = read_bytes(p, 12*1024*1024)
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha and digest != expected_sha:
        raise ValueError('Artifact hash differs from its recorded identity; refresh the run before viewing')
    result = {'path': relative, 'bytes': len(raw), 'sha256': digest, 'verified': bool(expected_sha)}
    if ext in image_types:
        result.update(mime=image_types[ext], data=base64.b64encode(raw).decode('ascii'))
    else:
        result.update(mime='text/plain', text=raw.decode('utf-8', 'replace'))
    return result



def studio_panel_total(run, stage_name):
    """Read the run-bound asset plan. Unknown plans stay unknown."""
    seal = read_json(run/'campaign-seal.json', {})
    cfg = mapping(seal.get('configuration'))
    suffix = ROUND_PATTERN.sub('', stage_name or '').strip('-')
    def receipt(name):
        return mapping(read_json(run/'stages'/name/'complete.json', {})).get('result') or {}
    if suffix in ('development','reference-free','qualification'):
        paths = ([cfg.get('development_panel')] + (cfg.get('regression_panels') or []))
        if suffix == 'qualification':
            return None, 'Qualification plan is not yet recorded'
        total = 0
        for rel in paths:
            if not isinstance(rel,str): return None,'No bound panel manifest'
            p = Path(rel)
            if not p.is_absolute(): p = ROOT/'cna_wgd_agent'/p
            try:
                p=p.resolve()
                p.relative_to(ROOT/'cna_wgd_agent/benchmarks')
                manifest=json.loads(read_bytes(p,MAX_JSON,boundary=ROOT/'cna_wgd_agent/benchmarks'))
                if manifest.get('kind') == 'bioalgo_frozen_asset_v1':
                    raw=read_bytes(p.with_name('source-manifest.json'),MAX_JSON,boundary=ROOT/'cna_wgd_agent/benchmarks')
                    if hashlib.sha256(raw).hexdigest()!=manifest.get('source_manifest_sha256'):
                        return None,'Panel identity mismatch'
                    manifest=json.loads(raw)
                cases=manifest.get('cases')
                if not isinstance(cases,list): return None,'No recorded case list'
                total+=len(cases)
            except (ValueError,OSError):
                return None,'Panel plan unavailable'
        return total or None,'Frozen CNA case manifests'
    if suffix == 'wgd':
        panel=receipt('wgd-development-panel')
        cases=panel.get('cases') if isinstance(panel,dict) else None
        return (len(cases) if isinstance(cases,list) else None),'Run-bound WGD panel'
    if suffix == 'supplemental-real':
        cases=mapping(receipt('supplemental-real-inputs')).get('cases')
        return (sum(1+len(c.get('spatial_probes') or []) for c in cases) if isinstance(cases,list) else None),'Prepared supplemental cases and coordinate probes'
    if suffix == 'real':
        sections=mapping(receipt('real-inputs')).get('sections')
        # Each section is evaluated with and without the H&E input.
        if isinstance(sections,(list,dict)):
            return 2*len(sections),'Prepared sections, paired with/without H&E'
    return None,'No fixed total recorded'

def studio_job_progress(run, latest):
    if not latest:return None
    name=latest['name']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',name) or not re.fullmatch(r'attempt-\d+',latest['attempt']):return None
    directory=run/'stages'/name/latest['attempt']
    total,source=studio_panel_total(run,name)
    jobs={}
    # Keep the last attempt for each logical case; retries are not extra cases.
    for file in directory.glob('**/jobs/*/job.json'):
        try:
            safe_file(run,str(file.relative_to(run)))
            row=read_json(file,{})
            if not row:continue
            relative=str(file.relative_to(directory))
            key=re.sub(r'/attempt-\d+(?=/)', '', relative)
            previous=jobs.get(key)
            if previous is None or modified(file)>previous[0]:jobs[key]=(modified(file),row)
        except (ValueError,OSError):continue
    if not jobs and total is None:return None
    rows=[r for _,r in jobs.values()]
    completed=sum(r.get('status')=='completed' and r.get('exit_code')==0 for r in rows)
    failed=sum(r.get('status') in ('failed','timed_out','cancelled','killed') or (r.get('exit_code') is not None and r.get('exit_code')!=0) for r in rows)
    running=sum(r.get('status') in ('running','started') and r.get('exit_code') is None for r in rows)
    return {'completed':completed,'failed':failed,'running':running,'observed':len(rows),
            'total':total,'total_source':source,'unit':'cases','attempt':latest['attempt'],
            'stage_completed':latest['status']=='completed',
            'note':'Successful executions; scientific acceptance is evaluated separately.'}

def studio_usage(run):
    p=run/'model_requests.jsonl'
    try:raw=read_bytes(p,8*1024*1024)
    except (OSError,ValueError):return {'available':False,'note':'Ledger unavailable or exceeds reader limit'}
    rows=[]
    for line in raw.decode('utf8','replace').splitlines():
        try:rows.append(json.loads(line))
        except ValueError:pass
    starts={r['request_id']:r for r in rows if r.get('event')=='request_start' and r.get('request_id')}
    ends={r['request_id']:r for r in rows if r.get('event')=='request_end' and r.get('request_id')}
    latency=sum(finite(r.get('latency_seconds')) or 0 for r in ends.values())
    return {'available':True,'requests':len(starts),'completed':len(ends),
            'pending':len(set(starts)-set(ends)),
            'unknown':sum(r.get('completion')=='unknown' for r in ends.values()),
            'latency_seconds':latency}

def studio_figure_explanation(fig, case):
    kind=fig.get('type');case=mapping(case)
    guides={
      'cna_heatmap':('Genome-wide CNA patterns','Compare coherent gains and losses across the aligned panels. Gray regions are missing calls, not zero. The candidate and truth use fixed log2 ranges; CopyKAT retains its own native scale.'),
      'spatial':('Spatial structure','Read the spatial arrangement of altered regions and compare matched spots across panels. A visually similar pattern alone is not evidence of accurate copy numbers.'),
      'metrics':('Quantitative performance','Read each metric on its labelled axis. Higher PCC and AUC are better; a missing value is undefined, not zero. Use the complete scored domain, not the displayed sample size.'),
      'subclone_partition':('Subclone partition maps','Compare the same spot positions across panels. Look for groups that split, merge or disappear. Consult the legend for unassigned spots and the panel status for missing label sources.'),
      'wgd':('Subclone-level WGD','Probabilities describe historical WGD in inferred tumor subclones. Match coverage and uncertainty matter alongside AUROC, balanced accuracy and Brier score. Real tissue has no independent WGD truth.'),
      'wgd_summary':('Subclone-level WGD','Inspect clone coverage before accuracy. Missing matched clones stay in the planned denominator. Brier is better when lower; AUROC and balanced accuracy are better when higher.'),
      'he':('Histology context','Histology provides tissue context. It is not an independent copy-number or WGD ground truth. Compare with and without H&E using the same candidate and inputs.')
    }
    key=next((k for k in guides if k==kind),None)
    if key is None:key='wgd' if 'wgd' in str(kind) else 'metrics' if 'metric' in str(kind) else 'he' if str(kind) in ('histology','he_image','image_ablation') else None
    title,guide=guides[key] if key else ('Reading this figure','Use the labelled axes, legend and recorded caption. This image is diagnostic evidence; the recorded numerical checks determine acceptance.')
    return {'title':title,'reading_guide':guide,'caption':fig.get('caption') or 'No figure-specific caption was recorded.',
            'case_id':case.get('id'),'reference_mode':case.get('reference_mode'),
            'truth_scope':case.get('truth_scope'),'measurement_status':case.get('measurement_status'),
            'metrics':case.get('metrics'),'warnings':case.get('warnings') or [],
            'sampling':case.get('display_sampling') or {}}


def main(request):
    if not isinstance(request, dict):
        raise ValueError('Invalid request')
    action = request.get('action')
    if action == 'runs':
        return list_runs()
    if action == 'run':
        return run_detail(request.get('run_id'), request.get('round_id'))
    if action == 'activity':
        return activity(request.get('run_id'))
    if action == 'comparisons':
        return comparisons(request.get('run_id'), request.get('round_id'))
    if action == 'artifact':
        return read_artifact(request.get('run_id'), request.get('path'), request.get('expected_sha256'))
    raise ValueError('Unknown read-only action')


if __name__ == '__main__':
    try:
        print(json.dumps({'ok': True, 'result': main(REQUEST)}, ensure_ascii=False, allow_nan=False))
    except Exception as error:
        print(json.dumps({'ok': False, 'error': str(error), 'type': type(error).__name__}, ensure_ascii=False))
