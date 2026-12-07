"""BioAlgo Studio remote controller. Execute on the BioAlgo Linux server ONLY.

This desktop asset is a new SSH control component, not a local BioAlgo engine.
An installed, source-bound engine adapter is required for every mutation. It is
deliberately unavailable until runtime/studio/engine-profile.json is reviewed and
installed on the server. No scientific implementation is embedded here.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import base64
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid


ROOT = Path('/opt/bioalgo')
CODE = Path(__file__).resolve().parent
PATHS = json.loads((CODE / 'runtime-paths.json').read_text()) if (CODE / 'runtime-paths.json').exists() else {}
ROOT = Path(PATHS.get('root', str(ROOT)))
STATE = Path(PATHS.get('state_root', str(CODE / 'state')))
RUNS = Path(PATHS.get('runs_root', str(ROOT / 'external_runs/cna_wgd_agent')))
PROJECT = Path(PATHS.get('project_root', str(CODE / 'project')))
MAX_JSON = 2 * 1024 * 1024
MUTATIONS = ('start', 'stop', 'resume', 'reset')
STATES = ('starting', 'running', 'stopping', 'stopped', 'resuming',
          'completed', 'failed', 'unknown', 'resetting')
TERMINAL = ('stopped', 'completed', 'failed')
UUID_RE = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$')
HASH_RE = re.compile(r'^[0-9a-f]{64}$')
RUN_PREFIX_RE = re.compile(r'^studio-\d{8}T\d{6}Z-[a-f0-9]{8}$')


class ControlError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def require(condition, code, message):
    if not condition:
        raise ControlError(code, message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def safe_path(path, parent=ROOT, exists=False):
    path, parent = Path(path), Path(parent)
    require(path.is_absolute() and path.is_relative_to(parent), 'unsafe_path', 'Control path is outside its owned root.')
    cursor = Path(path.anchor)
    for part in path.parts[1:]:
        cursor /= part
        require(not cursor.is_symlink(), 'unsafe_path', 'Symlinks are not allowed in control paths.')
    require(not exists or path.exists(), 'missing_path', 'Required control path is missing.')
    return path


def read_json(path):
    path = safe_path(path, exists=True)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as stream:
        before = os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode) and before.st_uid == os.getuid()
                and before.st_size <= MAX_JSON, 'unsafe_file', 'Control file type, owner, or size is invalid.')
        raw = stream.read(MAX_JSON + 1)
        after = os.fstat(stream.fileno())
    require(len(raw) <= MAX_JSON and (before.st_ino, before.st_size, before.st_mtime_ns)
            == (after.st_ino, after.st_size, after.st_mtime_ns), 'unstable_file', 'Control file changed during reading.')
    value = json.loads(raw)
    require(isinstance(value, dict), 'invalid_record', 'Control record must be an object.')
    return value


def read_source(path):
    path = safe_path(path, exists=True)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as stream:
        before = os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode) and before.st_uid == os.getuid()
                and before.st_size <= 32 * 1024 * 1024, 'unsafe_file', 'Bound source file has invalid type, owner or size.')
        raw = stream.read(32 * 1024 * 1024 + 1)
        after = os.fstat(stream.fileno())
    require(len(raw) <= 32 * 1024 * 1024 and (before.st_ino, before.st_size, before.st_mtime_ns)
            == (after.st_ino, after.st_size, after.st_mtime_ns), 'unstable_file', 'Bound source changed during verification.')
    return raw


def write_json(path, value):
    path = safe_path(path)
    safe_path(path.parent, exists=True)
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode() + b'\n'
    require(len(raw) <= MAX_JSON, 'invalid_record', 'Control record exceeds its size limit.')
    descriptor, temporary = tempfile.mkstemp(prefix='.studio-', dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def validate_request(request):
    require(type(request) is dict, 'invalid_request', 'Request must be an object.')
    action = request.get('action')
    fields = {'model_catalog': {'action', 'api_profile'}, 'status': {'action'}, 'command_status': {'action', 'request_id'},
              'start': {'action', 'request_id', 'options'},
              'stop': {'action', 'request_id', 'invocation_id'},
              'resume': {'action', 'request_id', 'invocation_id', 'expected_pause_revision', 'expected_pause_episode_id', 'ack_unknown_request_ids'},
              'reset': {'action', 'request_id', 'invocation_id'}}
    require(action in fields and set(request) <= fields[action], 'invalid_request', 'Unknown action or request field.')
    if action == 'model_catalog':
        require(request.get('api_profile') in (None, 'openai', 'openai-relay', 'tsinghua'), 'invalid_request', 'Unknown API profile.')
    if action not in ('status', 'model_catalog'):
        require(isinstance(request.get('request_id'), str) and UUID_RE.fullmatch(request['request_id']),
                'invalid_request', 'A lowercase UUID v4 request ID is required.')
    if action in ('stop', 'resume', 'reset'):
        require(isinstance(request.get('invocation_id'), str) and UUID_RE.fullmatch(request['invocation_id']),
                'invalid_request', 'A lowercase UUID v4 invocation ID is required.')
    if action == 'resume':
        require(type(request.get('expected_pause_revision')) is int and request['expected_pause_revision'] >= 1
                and isinstance(request.get('expected_pause_episode_id'), str)
                and UUID_RE.fullmatch(request['expected_pause_episode_id']),
                'pause_revision_required', 'Continue requires the current pause revision and episode.')
        ack = request.get('ack_unknown_request_ids')
        require(type(ack) is list and len(ack) <= 4096 and len(ack) == len(set(x for x in ack if isinstance(x, str)))
                and all(isinstance(x, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}', x) for x in ack),
                'invalid_unknown_ack', 'Confirm exactly the current unknown request IDs.')
    if action == 'start':
        options = request.get('options', {})
        require(type(options) is dict and set(options) <= {'route', 'max_rounds', 'label', 'api_profile', 'model', 'secondary_model'},
                'invalid_request', 'Unknown start option.')
        rounds, route, label = options.get('max_rounds', 5), options.get('route', 'dual'), options.get('label', '')
        require(type(rounds) is int and 1 <= rounds <= 5, 'invalid_request', 'Maximum rounds must be an integer from 1 to 5.')
        require(route in ('dual', 'parent', 'denovo'), 'invalid_request', 'Unsupported route.')
        require(isinstance(label, str) and len(label) <= 80 and not any(ord(c) < 32 for c in label),
                'invalid_request', 'Label must be at most 80 printable characters.')
        require(('api_profile' in options) == ('model' in options), 'invalid_request', 'Select both API profile and model.')
        if 'secondary_model' in options:
            require('model' in options and isinstance(options['secondary_model'], str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_./:+-]{0,199}', options['secondary_model']), 'invalid_request', 'Invalid secondary model.')
        if 'api_profile' in options:
            require(options['api_profile'] in ('openai', 'openai-relay', 'tsinghua'), 'invalid_request', 'Unknown API profile.')
            require(isinstance(options['model'], str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_./:+-]{0,199}', options['model']), 'invalid_request', 'Invalid model ID.')
        return {**request, 'options': {**options, 'route': route, 'max_rounds': rounds, 'label': label.strip()}}
    return request


def process_identity(pid):
    """Immutable Linux identity, never just a PID. No secrets leave this helper."""
    try:
        proc = Path('/proc') / str(int(pid))
        before = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        argv_hash = hashlib.sha256((proc / 'cmdline').read_bytes()).hexdigest()
        cwd = os.readlink(proc / 'cwd')
        uid = proc.stat().st_uid
        after = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        if before[19] != after[19] or after[0] in ('Z', 'X', 'x'):
            return None
        return {'pid': int(pid), 'uid': uid, 'start_ticks': after[19], 'argv_sha256': argv_hash, 'cwd': cwd}
    except (OSError, ValueError, IndexError):
        return None


def verify_processes_gone(identities):
    require(type(identities) is list, 'invalid_engine_result', 'Missing process ownership evidence.')
    for expected in identities:
        require(type(expected) is dict and set(expected) == {'pid', 'uid', 'start_ticks', 'argv_sha256', 'cwd'},
                'invalid_engine_result', 'Malformed process ownership identity.')
        require(type(expected['pid']) is int and expected['pid'] > 1 and expected['uid'] == os.getuid()
                and isinstance(expected['start_ticks'], str) and expected['start_ticks'].isdigit()
                and isinstance(expected['argv_sha256'], str) and HASH_RE.fullmatch(expected['argv_sha256'])
                and isinstance(expected['cwd'], str), 'invalid_engine_result', 'Invalid process ownership identity.')
        current = process_identity(expected['pid'])
        require(current != expected, 'still_running', 'An owned process is still running; reset is not permitted.')


class Controller:
    def __init__(self, engine_runner=None):
        self.engine_runner = engine_runner
        self._control_lock_fd = None

    @contextmanager
    def locked(self, create=False):
        if create:
            safe_path(STATE.parent, exists=True)
            STATE.mkdir(mode=0o700, exist_ok=True)
            for name in ('invocations', 'requests', 'tombstones'):
                safe_path(STATE / name).mkdir(mode=0o700, exist_ok=True)
        safe_path(STATE, exists=True)
        descriptor = os.open(safe_path(STATE / 'control.lock'), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            require(os.fstat(descriptor).st_uid == os.getuid(), 'unsafe_file', 'Control lock has the wrong owner.')
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ControlError('controller_busy', 'Another control request is in progress; inspect status before retrying.')
            self._control_lock_fd = descriptor
            yield
        finally:
            self._control_lock_fd = None
            os.close(descriptor)

    def profile(self):
        profile = read_json(CODE / 'engine-profile.json')
        require(profile.get('schema_version') == 1 and profile.get('reviewed') is True
                and profile.get('server_tests_passed') is True,
                'engine_unverified', 'The server control engine has not completed installation and tests.')
        require(profile.get('stop_semantics') in ('checkpoint', 'same_process_pause')
                and profile.get('auto_restart') is False and profile.get('bounded_invocation') is True,
                'engine_unverified', 'The engine does not attest bounded runs and resumable stopping.')
        caps = profile.get('capabilities')
        require(type(caps) is dict and all(type(caps.get(x)) is bool for x in MUTATIONS),
                'engine_unverified', 'The server control capability profile is invalid.')
        bindings = profile.get('source_bindings')
        require(type(bindings) is dict and bindings, 'engine_unverified', 'Canonical source bindings are missing.')
        require('runtime/python.sh' in bindings, 'engine_unverified', 'The server Python entry is not bound.')
        for component in ('control.py', 'engine.py', 'lane.py', 'pause_protocol.py', 'runtime-paths.json'):
            require(str((CODE / component).relative_to(ROOT)) in bindings,
                    'engine_unverified', 'A relay-pause runtime component is not source-bound.')
        require(profile.get('pause_protocol_version') == 2 and profile.get('automatic_resume') is False,
                'engine_unverified', 'Pause protocol and manual resume policy are not verified.')
        overrides = PATHS.get('transport_overrides')
        if overrides:
            require(set(overrides) == {'bioalgo.response_stream', 'bioalgo.role_budget', 'bioalgo.provider'},
                    'engine_unverified', 'Transport override inventory is incomplete.')
            require(str((CODE / 'transport_bootstrap.py').relative_to(ROOT)) in bindings,
                    'engine_unverified', 'Transport bootstrap is not source-bound.')
            for entry in overrides.values():
                require(isinstance(entry, dict) and set(entry) == {'path', 'sha256'},
                        'engine_unverified', 'Transport override binding is invalid.')
                source_path = safe_path(entry['path'], exists=True)
                require(bindings.get(str(source_path.relative_to(ROOT))) == entry['sha256'],
                        'engine_unverified', 'Transport override is not bound to the tested profile.')
        workflow = PATHS.get('workflow_sources')
        if workflow:
            require(set(workflow) == {'bioalgo.partition_specialist', 'bioalgo.partition_pilot', 'bioalgo.analysis_change_facts', 'bioalgo.copykat_multimodal','bioalgo.copykat_multimodal_runtime','bioalgo.paired_image_predictions','bioalgo.copykat_capabilities','bioalgo.review_input_domain','bioalgo.copykat_cohort','bioalgo.round_retention','bioalgo.prepared_inputs','bioalgo.step_diagnostics','bioalgo.copykat_release_scope','bioalgo.fixed_evaluation', 'bioalgo.campaign_evidence', 'bioalgo.execution_diagnostics', 'bioalgo.copykat_multimodal_release','bioalgo.review_history', 'bioalgo.development_blocker', 'bioalgo.literature_catalog', 'bioalgo.worker_documents', 'bioalgo.review_evidence', 'bioalgo.review_schema', 'bioalgo.design_review', 'bioalgo.artifact_storage', 'bioalgo.analyst_vision', 'bioalgo.candidate_submission', 'bioalgo.planning_evidence', 'bioalgo.research_submission', 'bioalgo.research_handoff', 'bioalgo.engineering_limits', 'bioalgo.campaign_limits', 'bioalgo.worker_context', 'bioalgo.contracts', 'bioalgo.source_probe', 'bioalgo.design_revision_context', 'bioalgo.campaign_planning', 'bioalgo.clone_split_probe', 'bioalgo.development_branches', 'bioalgo.subclone_partition', 'bioalgo.round_visualization', 'bioalgo.design_submission', 'bioalgo.experiment_manager', 'bioalgo.review_repair', 'bioalgo.planning_reader', 'bioalgo.reader_history', 'bioalgo.research_workflow', 'bioalgo.wgd_task', 'bioalgo.live', 'bioalgo.knowledge_store', 'bioalgo.copykat_release', 'bioalgo.submission_diagnostics', 'bioalgo.autonomous_release', 'bioalgo.denovo_campaign', 'bioalgo.autonomous', 'bioalgo.workers', 'bioalgo.copykat_campaign', 'bioalgo.evaluators', 'bioalgo.wgd_simulation', 'bioalgo.real_benchmark', 'bioalgo.supplemental_real'},
                    'engine_unverified', 'Workflow source inventory is incomplete.')
            require(str((CODE/'workflow_bootstrap.py').relative_to(ROOT)) in bindings,
                    'engine_unverified', 'Workflow loader is not source-bound.')
            for entry in workflow.values():
                require(isinstance(entry,dict) and set(entry)=={'path','sha256'},
                        'engine_unverified', 'Workflow binding is invalid.')
                source_path=safe_path(entry['path'],exists=True)
                require(bindings.get(str(source_path.relative_to(ROOT)))==entry['sha256'],
                        'engine_unverified', 'Workflow source is not bound to the tested profile.')
        canonical = profile.get('canonical_python_inventory')
        require(type(canonical) is dict and canonical, 'engine_unverified', 'Complete canonical Python inventory is missing.')
        actual_canonical = {str(path.relative_to(ROOT)): hashlib.sha256(read_source(path)).hexdigest()
                            for path in safe_path(PROJECT / 'src', exists=True).rglob('*.py')}
        require(actual_canonical == canonical, 'engine_changed', 'Canonical Python inventory changed since validation.')
        for relative, expected in bindings.items():
            require(isinstance(relative, str) and relative and not Path(relative).is_absolute()
                    and all(p not in ('', '.', '..') for p in relative.split('/')) and '\\' not in relative,
                    'engine_unverified', 'A source binding path is invalid.')
            path = safe_path(ROOT / relative, exists=True)
            require(isinstance(expected, str) and HASH_RE.fullmatch(expected)
                    and hashlib.sha256(read_source(path)).hexdigest() == expected,
                    'engine_changed', 'Installed source changed since control validation.')
        source = read_source(CODE / 'engine.py')
        require(len(source) <= MAX_JSON and hashlib.sha256(source).hexdigest() == profile.get('engine_sha256'),
                'engine_changed', 'The server control engine differs from its verified version.')
        return profile, source

    def capabilities(self):
        try:
            profile, _ = self.profile()
            return {**profile['capabilities'], 'reason': None,
                    'stop_semantics': profile['stop_semantics'], 'durable_resume': profile['stop_semantics'] == 'checkpoint',
                    'supported_routes': ['dual', 'parent', 'denovo'], 'max_rounds': 5,
                    'stop_at_stage_boundary': True, 'resume_survives_app_close': True,
                    'pause_protocol_version': 2, 'relay_outage_pause': True, 'automatic_resume': False,
                    'unknown_completion_requires_confirmation': True}
        except (ControlError, OSError, ValueError) as error:
            return {**dict.fromkeys(MUTATIONS, False), 'reason': getattr(error, 'code', 'controller_not_installed'),
                    'message': 'Server control is not installed or has not passed source-bound verification.',
                    'durable_resume': False}

    def invoke_engine(self, action, manifest=None, request=None):
        profile, source = self.profile()
        if manifest:
            require(manifest['engine_sha256'] == profile['engine_sha256']
                    and manifest['engine_profile_sha256'] == digest(profile), 'engine_changed',
                    'This invocation belongs to a different engine version.')
        payload = {'schema_version': 1, 'action': action, 'invocation': manifest, 'request': request,
                   'root': str(ROOT), 'state_root': str(STATE), 'runs_root': str(RUNS),
                   'control_lock_fd': self._control_lock_fd}
        if self.engine_runner:
            result = self.engine_runner(payload)
        else:
            encoded = base64.b64encode(json.dumps(payload, ensure_ascii=False).encode()).decode()
            code = "import base64,json\n__file__=" + repr(str(CODE / 'engine.py')) + "\nREQUEST=json.loads(base64.b64decode(" + repr(encoded) + "))\n" + source.decode('utf-8')
            try:
                completed = subprocess.run(['bash', str(ROOT / 'runtime/python.sh'), '-I', '-B', '-'],
                                           input=code, capture_output=True, text=True, timeout=30,
                                           cwd=str(ROOT), check=False,
                                           pass_fds=() if self._control_lock_fd is None else (self._control_lock_fd,))
            except (subprocess.TimeoutExpired, OSError):
                raise ControlError('outcome_unknown', 'The engine reply was interrupted; inspect command status before taking another action.')
            require(completed.returncode == 0 and len(completed.stdout) <= MAX_JSON,
                    'outcome_unknown', 'The engine did not return a complete control result.')
            try:
                result = json.loads(completed.stdout)
            except ValueError:
                raise ControlError('outcome_unknown', 'The engine returned an incomplete control result.')
        require(type(result) is dict and result.get('schema_version') == 1,
                'invalid_engine_result', 'Invalid server engine result.')
        return result

    def manifest(self, invocation_id):
        value = read_json(STATE / 'invocations' / invocation_id / 'manifest.json')
        require(value.get('invocation_id') == invocation_id and value.get('schema_version') == 1,
                'invalid_record', 'Invocation ownership record does not match.')
        require(value.get('state') in STATES, 'invalid_record', 'Invocation lifecycle state is invalid.')
        expected_lanes = ('parent', 'denovo') if value['options']['route'] == 'dual' else (value['options']['route'],)
        require(isinstance(value.get('run_prefix'), str) and RUN_PREFIX_RE.fullmatch(value['run_prefix'])
                and value.get('run_ids') == [value['run_prefix'] + '-' + lane for lane in expected_lanes],
                'invalid_record', 'Invocation output ownership differs from its reserved names.')
        return value

    def public(self, manifest):
        value = {key: manifest.get(key) for key in ('invocation_id', 'label', 'state', 'run_ids', 'created_at', 'updated_at',
                                                  'max_rounds', 'route', 'resumable', 'stop_semantics', 'model_config',
                                                  'pending_external_calls', 'failure_code', 'current_stage', 'round', 'lanes',
                                                  'pause', 'pause_control', 'pause_revision', 'pause_episode_id', 'unknown_external_calls',
                                                  'historical_unknown_calls', 'resume_blockers')}
        value.update(group_id=manifest['run_prefix'],
                     can_stop=manifest['state'] in ('starting', 'running', 'stopping', 'stopped', 'resuming'),
                     can_resume=manifest['state']=='stopped' and manifest.get('resumable') is True,
                     can_reset=manifest['state'] in TERMINAL and not manifest.get('pending_external_calls')
                     and not any(x.get('code')=='invalid_request_ledger'
                                 or str(x.get('code','')).startswith(('missing_request_ledger:','invalid_request_ledger_state:'))
                                 for x in manifest.get('resume_blockers',[])))
        return value

    def save_manifest(self, value):
        value['updated_at'] = utc()
        write_json(STATE / 'invocations' / value['invocation_id'] / 'manifest.json', value)

    def records(self):
        folder = STATE / 'invocations'
        if not folder.exists():
            return []
        safe_path(folder)
        records = []
        for directory in sorted(folder.iterdir()):
            if UUID_RE.fullmatch(directory.name):
                records.append(self.manifest(directory.name))
        return sorted(records, key=lambda row: row.get('created_at',''), reverse=True)

    def base(self, action, status='succeeded'):
        return {'schema_version': 1, 'action': action, 'status': status, 'observed_at': utc(),
                'capabilities': self.capabilities(), 'defaults': {'max_rounds': 5, 'route': 'dual'},
                'limits': {'max_rounds': 5}}

    def status(self):
        result = self.base('status')
        result['invocations'] = [self.public(row) for row in self.records()]
        if all(result['capabilities'].get(x) for x in ('start', 'stop')):
            try:
                observed = self.invoke_engine('status')
                result['external_active'] = observed.get('external_active', [])
                observations = observed.get('invocations', [])
                require(type(observations) is list, 'invalid_engine_result', 'Invalid invocation status result.')
                by_id = {row['invocation_id']: row for row in self.records()}
                for observation in observations:
                    require(type(observation) is dict and observation.get('invocation_id') in by_id,
                            'invalid_engine_result', 'Engine returned an unowned invocation.')
                    self.apply_observation(by_id[observation['invocation_id']], observation)
                result['invocations'] = [self.public(row) for row in self.records()]
            except (ControlError, OSError, ValueError):
                result['observation_warning'] = 'Current engine state could not be verified; stored state is shown.'
        return result

    def command_status(self, request_id):
        key = hashlib.sha256(request_id.encode()).hexdigest()
        tombstone = STATE / 'tombstones' / (key + '.json')
        if tombstone.exists():
            receipt = read_json(tombstone)
            return {**self.base('command_status'), 'request_id': request_id,
                    'command_status': 'forgotten_after_reset', 'original_action': receipt['action'],
                    'reset_complete': True}
        path = STATE / 'requests' / (key + '.json')
        if not path.exists():
            return {**self.base('command_status'), 'request_id': request_id, 'command_status': 'not_found'}
        record = read_json(path)
        if record['action'] == 'reset' and record.get('reset_targets'):
            # A lost reply after deletion can be reconciled without executing
            # reset a second time. Partial deletion remains explicitly unknown.
            absent = all(not safe_path(Path(target)).exists() for target in record['reset_targets'])
            if absent:
                self.forget_records(record['invocation_id'])
                return self.command_status(request_id)
            return {**self.base('command_status'), 'request_id': request_id, 'command_status': record['status'],
                    'original_action': 'reset', 'result': record.get('result'), 'reset_complete': False}
        if record['status'] in ('pending', 'unknown'):
            try:
                row = self.manifest(record['invocation_id'])
                observation = self.invoke_engine('command_status', row, {'request_id': request_id})
                if observation.get('status') == 'succeeded':
                    self.apply_observation(row, observation)
                    record.update(status='succeeded', result={**self.base(record['action']), 'invocation': self.public(row),
                                                             'request_id': request_id})
                    write_json(path, record)
            except (ControlError, OSError, ValueError):
                pass
        return {**self.base('command_status'), 'request_id': request_id, 'command_status': record['status'],
                'original_action': record['action'], 'result': record.get('result')}

    def apply_observation(self, row, observation):
        require(observation.get('invocation_id') == row['invocation_id'] and observation.get('state') in STATES,
                'invalid_engine_result', 'Engine observation has the wrong invocation identity or state.')
        require('resumable' not in observation or type(observation['resumable']) is bool,
                'invalid_engine_result', 'Invalid resumability flag.')
        require('pending_external_calls' not in observation or type(observation['pending_external_calls']) is list,
                'invalid_engine_result', 'Invalid external-call status.')
        for key in ('state', 'resumable', 'pending_external_calls', 'current_stage', 'round', 'failure_code', 'lanes',
                    'pause', 'pause_control', 'pause_revision', 'pause_episode_id', 'unknown_external_calls', 'historical_unknown_calls', 'resume_blockers'):
            if key in observation:
                row[key] = observation[key]
        if 'process_identities' in observation:
            require(type(observation['process_identities']) is list, 'invalid_engine_result', 'Invalid process identity list.')
            history = {digest(item): item for item in row.get('process_identities', [])}
            history.update({digest(item): item for item in observation['process_identities']})
            row['process_identities'] = list(history.values())
        self.save_manifest(row)

    def begin(self, request):
        profile, _ = self.profile()
        require(profile['capabilities']['start'], 'unsupported', 'Starting runs is unavailable on this deployment.')
        existing = self.records()
        require(not any(row['state'] not in ('completed', 'failed') for row in existing),
                'invocation_exists', 'Finish or reset the existing invocation before starting another.')
        observed = self.invoke_engine('preflight', request=request)
        require(observed.get('ready') is True and observed.get('external_active') == [],
                'engine_not_ready', 'Server preflight found an active campaign or an unready deployment.')
        invocation_id = str(uuid.uuid4())
        run_prefix = 'studio-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
        selection = observed.get('model_config')
        require(type(selection) is dict and set(selection) in ({'api_profile', 'model', 'base_url'}, {'api_profile', 'model', 'base_url', 'secondary_model'}), 'invalid_engine_result', 'Missing resolved model configuration.')
        options = {**request['options'], **{k:v for k,v in selection.items() if k != 'base_url'}}
        lanes = ('parent', 'denovo') if options['route'] == 'dual' else (options['route'],)
        run_ids = [run_prefix + '-' + lane for lane in lanes]
        for run_id in run_ids:
            require(not safe_path(RUNS / run_id).exists(), 'ownership_conflict', 'Reserved invocation output already exists.')
        directory = safe_path(STATE / 'invocations' / invocation_id)
        directory.mkdir(mode=0o700)
        row = {'schema_version': 1, 'invocation_id': invocation_id, 'state': 'starting',
               'created_at': utc(), 'options': options, 'model_config': selection, 'label': options['label'], 'route': options['route'],
               'max_rounds': options['max_rounds'], 'run_prefix': run_prefix, 'run_ids': run_ids, 'ownership_token': str(uuid.uuid4()),
               'engine_sha256': profile['engine_sha256'], 'engine_profile_sha256': digest(profile),
               'stop_semantics': profile['stop_semantics'],
               'resumable': False, 'pending_external_calls': [], 'process_identities': [],
               'auto_restart': False}
        self.save_manifest(row)
        return row

    def reset_owned(self, row, observation, record_path, record):
        require(row['state'] in TERMINAL and observation.get('quiescent') is True
                and observation.get('containers') == [] and observation.get('pending_external_calls') == [],
                'not_quiescent', 'Reset requires all owned work and external calls to be resolved.')
        verify_processes_gone(observation.get('process_identities'))
        verify_processes_gone(row.get('process_identities'))
        require(shutil.rmtree.avoids_symlink_attacks, 'unsafe_platform', 'Safe directory deletion is unavailable.')
        targets = []
        for run_id in row['run_ids']:
            path = safe_path(RUNS / run_id)
            if not path.exists():
                continue
            marker = read_json(path / 'studio-owner.json')
            require(marker == {'invocation_id': row['invocation_id'], 'ownership_token': row['ownership_token']},
                    'ownership_conflict', 'An output directory does not match this invocation owner.')
            targets.append(path)
        own = safe_path(STATE / 'invocations' / row['invocation_id'], exists=True)
        targets.append(own)
        for target in targets:
            device = target.stat().st_dev
            for parent, directories, files in os.walk(target, followlinks=False):
                for name in directories + files:
                    path = Path(parent) / name
                    require(not path.is_symlink() and path.lstat().st_dev == device,
                            'unsafe_path', 'Reset refuses links and mounted/shared paths.')
        record['reset_targets'] = [str(path) for path in targets]
        write_json(record_path, record)
        for target in targets:
            shutil.rmtree(target)
        self.forget_records(row['invocation_id'])

    def forget_records(self, invocation_id):
        # Emit a completion barrier only AFTER every owned data directory is
        # gone. A partially interrupted deletion must never report completion.
        for path in list((STATE / 'requests').glob('*.json')):
            record = read_json(path)
            if record.get('invocation_id') == invocation_id:
                write_json(STATE / 'tombstones' / path.name, {'action': record['action'], 'forgotten': True})
        for path in list((STATE / 'requests').glob('*.json')):
            if read_json(path).get('invocation_id') == invocation_id:
                path.unlink()

    def mutate(self, request):
        action, request_id = request['action'], request['request_id']
        key = hashlib.sha256(request_id.encode()).hexdigest()
        record_path = STATE / 'requests' / (key + '.json')
        if (STATE / 'tombstones' / (key + '.json')).exists():
            return {**self.base(action, 'rejected'), 'request_id': request_id,
                    'error': {'code': 'forgotten_after_reset', 'message': 'This request belongs to an invocation already reset; it cannot be replayed.'}}
        if record_path.exists():
            prior = read_json(record_path)
            require(prior['request_sha256'] == digest(request), 'request_conflict', 'This request ID was already used for different input.')
            return prior.get('result') or {**self.base(action, prior['status']), 'request_id': request_id,
                                          'invocation_id': prior.get('invocation_id')}
        profile, _ = self.profile()
        require(profile['capabilities'][action], 'unsupported', 'This control action is unavailable on this deployment.')
        row = self.begin(request) if action == 'start' else self.manifest(request['invocation_id'])
        if action != 'start':
            # Refresh while the shared control lock is held. Stored manifest
            # state cannot authorize a resume or erase a repeated manual hold.
            self.apply_observation(row, self.invoke_engine('observe', row, request))
        if action == 'stop':
            require(row['state'] in ('starting', 'running', 'stopping', 'stopped', 'resuming'),
                    'invalid_state', 'This invocation has no live resumable execution.')
        if action == 'resume':
            require(row['state'] == 'stopped' and row.get('resumable') is True,
                    'not_resumable', 'Every expected lane must acknowledge a safe pause.')
            require(row.get('pending_external_calls') == [], 'external_call_unknown', 'Pending external calls block continue.')
        if action == 'reset':
            require(row['state'] in TERMINAL, 'invalid_state', 'Stop the invocation and resolve unknown work before reset.')
        record = {'action': action, 'request_sha256': digest(request), 'request_id': request_id,
                  'invocation_id': row['invocation_id'], 'status': 'pending'}
        write_json(record_path, record)
        try:
            observed = self.invoke_engine('reset_prepare' if action == 'reset' else action, row, request)
            if observed.get('status') == 'rejected':
                self.apply_observation(row, observed)
                result = {**self.base(action, 'rejected'), 'request_id': request_id,
                          'invocation': self.public(row), 'error': observed.get('error')}
                record.update(status='rejected', result=result)
                write_json(record_path, record)
                return result
            require(observed.get('status') == 'succeeded', 'outcome_unknown', 'Engine action did not reach a verified outcome.')
            self.apply_observation(row, observed)
            if action == 'reset':
                self.reset_owned(row, observed, record_path, record)
                return {**self.base(action), 'request_id': request_id, 'reset_complete': True}
            result = {**self.base(action), 'request_id': request_id, 'invocation': self.public(row)}
            record.update(status='succeeded', result=result)
            write_json(record_path, record)
            return result
        except (ControlError, OSError, ValueError) as error:
            # Never automatically resubmit: an external action may already have
            # happened. The adapter resolves it by immutable request identity.
            if (STATE / 'invocations' / row['invocation_id']).exists():
                row.update(state='unknown', failure_code=getattr(error, 'code', 'control_interrupted'))
                self.save_manifest(row)
            result = {**self.base(action, 'unknown'), 'request_id': request_id, 'invocation_id': row['invocation_id'],
                      'error': {'code': getattr(error, 'code', 'control_interrupted'),
                                'message': 'Outcome is unverified. Inspect this request before another control action.'}}
            record.update(status='unknown', result=result)
            write_json(record_path, record)
            return result

    def handle(self, request):
        request = validate_request(request)
        action = request['action']
        if action == 'status' and not STATE.exists():
            return {**self.base(action), 'invocations': []}
        if action == 'command_status' and not STATE.exists():
            return {**self.base(action), 'request_id': request['request_id'], 'command_status': 'not_found'}
        # A missing deployment is an ordinary disabled-capability response.
        if action in MUTATIONS and not self.capabilities().get(action):
            return {**self.base(action, 'rejected'), 'request_id': request['request_id'],
                    'error': {'code': 'controller_not_ready', 'message': 'The server control engine is not installed and verified.'}}
        if action == 'model_catalog':
            return self.invoke_engine('model_catalog', request=request)
        with self.locked(create=action in MUTATIONS):
            if action == 'status':
                return self.status()
            if action == 'command_status':
                return self.command_status(request['request_id'])
            return self.mutate(request)


def main(request):
    require(sys.platform.startswith('linux') and os.getuid() != 0,
            'server_only', 'BioAlgo Studio controls run only as the ordinary BioAlgo user on the Linux server.')
    try:
        return Controller().handle(request)
    except ControlError as error:
        return {'schema_version': 1, 'action': request.get('action') if isinstance(request, dict) else None,
                'status': 'rejected', 'error': {'code': error.code, 'message': str(error)}}


if __name__ == '__main__':
    try:
        request = globals().get('REQUEST')
        if request is None:
            raw = sys.stdin.buffer.read(32769)
            require(len(raw) <= 32768, 'invalid_request', 'Request is too large.')
            request = json.loads(raw)
        print(json.dumps({'ok': True, 'result': main(request)}, ensure_ascii=False, allow_nan=False))
    except Exception:
        print(json.dumps({'ok': False, 'error': 'The server control request could not be read or validated.'}))
