"""Bounded, model-authored synthetic probes against an immutable source copy.

Only Python source and the probe are mounted. No observation, truth, provider
environment or worker feedback files enter the container. A result establishes
only what this model-authored finite example computed, never a universal proof
or a scientific performance measurement.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from .engineering_limits import ceiling, maximum, unrestricted
from pathlib import Path
import re
import threading

from .execution import EnvironmentRegistry, EnvironmentSpec, JobRunner, safe_path
from .util import sha256, write_json

MAX_PROBES = 2
TIMEOUT_SECONDS = 30
MAX_RESULT_BYTES = 4096
LIMITATIONS = (
    'Model-authored synthetic example, not evaluator truth or benchmark performance. '
    'Source identity and execution are verified; the relevance of the chosen example '
    'and its interpretation remain reviewable hypotheses. Finite examples cannot '
    'establish a universal invariance or validate patient-level behaviour.'
)

BOOTSTRAP = '''import importlib.util,json,os,resource,sys
from pathlib import Path
resource.setrlimit(resource.RLIMIT_FSIZE,(131072,131072))
resource.setrlimit(resource.RLIMIT_NOFILE,(64,64))
with open(os.devnull,"w") as sink:
    os.dup2(sink.fileno(),1)
    os.dup2(sink.fileno(),2)
# Fixed labels only: never expose exception messages, source text or locals.
error_types = {IndexError: "IndexError", ValueError: "ValueError",
    TypeError: "TypeError", KeyError: "KeyError", NameError: "NameError",
    AttributeError: "AttributeError", ImportError: "ImportError",
    ModuleNotFoundError: "ModuleNotFoundError", RuntimeError: "RuntimeError",
    OSError: "OSError", PermissionError: "PermissionError",
    FileNotFoundError: "FileNotFoundError", MemoryError: "MemoryError",
    ZeroDivisionError: "ZeroDivisionError", OverflowError: "OverflowError",
    AssertionError: "AssertionError", RecursionError: "RecursionError"}
source_names = {"/work/source.py": "source", "/work/model_probe.py": "probe",
                "/work/bootstrap.py": "bootstrap"}
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module
phase="source_import"
try:
    source=load("probe_source", "/work/source.py")
    phase="probe_import"
    implementation=load("model_probe", "/work/model_probe.py")
    phase="probe_execution"
    result=implementation.probe(source)
    phase="result_serialization"
    serialized=json.dumps(result,allow_nan=False)
    phase="result_write"
    Path(sys.argv[1]).write_text(serialized,encoding="utf-8")
except Exception as exc:
    frames=[]
    tb=exc.__traceback__
    while tb is not None:
        name=source_names.get(tb.tb_frame.f_code.co_filename)
        if name is not None:
            frames.append({"source":name,"line":tb.tb_lineno})
            frames=frames[-8:]
        tb=tb.tb_next
    diagnostic={"schema":"bioalgo-source-probe-failure-v1","phase":phase,
                "exception_type":error_types.get(type(exc),"OtherError"),"frames":frames}
    try:
        Path(sys.argv[1]).write_text(json.dumps(diagnostic,allow_nan=False),encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(1)
'''


def _digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def validate_probe(code, fields):
    if not isinstance(code, str) or not 0 < len(code.encode('utf-8')) <= ceiling(12000):
        raise ValueError('invalid_probe_size')
    if (not isinstance(fields, list) or not 1 <= len(fields) <= ceiling(24)
            or any(not isinstance(key, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,47}', key) for key in fields)
            or len(set(fields)) != len(fields)):
        raise ValueError('invalid_result_fields')
    tree = ast.parse(code)
    compile(code, '<model_source_probe>', 'exec', dont_inherit=True)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError('one_probe_function_required')
    fn = tree.body[0]
    args = fn.args
    if (fn.name != 'probe' or fn.decorator_list or fn.returns is not None
            or len(args.args) != 1 or args.args[0].arg != 'module'
            or args.args[0].annotation is not None or args.posonlyargs
            or args.vararg or args.kwarg or args.kwonlyargs or args.defaults):
        raise ValueError('signature_must_be_probe_module')


def scalar_result(path, fields):
    """Read only the bounded flat numerical result, never raw stdout/errors."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= ceiling(MAX_RESULT_BYTES):
        raise ValueError('invalid_result_file')

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate_result_field')
            result[key] = value
        return result

    try:
        value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique_pairs)
    except RecursionError:
        raise ValueError('invalid_result_depth') from None
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError('result_fields_mismatch')
    for number in value.values():
        if type(number) is bool:
            continue
        if type(number) not in (int, float) or not math.isfinite(number) or abs(number) > 1e100:
            raise ValueError('result_must_be_finite_scalars')
    return value



FAILURE_PHASES = frozenset({'source_import', 'probe_import', 'probe_execution',
                            'result_serialization', 'result_write'})
FAILURE_TYPES = frozenset({'IndexError', 'ValueError', 'TypeError', 'KeyError',
    'NameError', 'AttributeError', 'ImportError', 'ModuleNotFoundError',
    'RuntimeError', 'OSError', 'PermissionError', 'FileNotFoundError',
    'MemoryError', 'ZeroDivisionError', 'OverflowError', 'AssertionError',
    'RecursionError', 'OtherError'})


def failure_diagnostic(path, *, source, probe_code):
    """Read bounded error labels and file-relative lines, never arbitrary text.

    Selected source shares the bootstrap interpreter, so even a valid record
    is a diagnostic hint rather than independent proof of the reported cause.
    """
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= ceiling(MAX_RESULT_BYTES):
        raise ValueError('invalid_failure_diagnostic_file')

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate_failure_diagnostic_field')
            result[key] = value
        return result

    try:
        value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique_pairs)
    except RecursionError:
        raise ValueError('invalid_failure_diagnostic_depth') from None
    if (not isinstance(value, dict)
            or set(value) != {'schema', 'phase', 'exception_type', 'frames'}
            or value['schema'] != 'bioalgo-source-probe-failure-v1'
            or not isinstance(value['phase'], str) or value['phase'] not in FAILURE_PHASES
            or not isinstance(value['exception_type'], str) or value['exception_type'] not in FAILURE_TYPES):
        raise ValueError('invalid_failure_diagnostic_schema')
    frames = value['frames']
    if not isinstance(frames, list) or len(frames) > 8:
        raise ValueError('invalid_failure_diagnostic_frames')
    line_limits = {'source': len(source.splitlines()), 'probe': len(probe_code.splitlines()),
                   'bootstrap': len(BOOTSTRAP.splitlines())}
    for frame in frames:
        if (not isinstance(frame, dict) or set(frame) != {'source', 'line'}
                or not isinstance(frame['source'], str) or frame['source'] not in line_limits
                or type(frame['line']) is not int
                or not 1 <= frame['line'] <= line_limits[frame['source']]):
            raise ValueError('invalid_failure_diagnostic_frame')
    return value


def run_source_probe(source, probe_code, fields, output, *, image):
    """Execute a minimal source copy and one synthetic probe, in Docker only."""
    if not isinstance(image, str) or not re.fullmatch(r'sha256:[0-9a-f]{64}', image):
        raise ValueError('pinned_probe_image_required')
    if not isinstance(source, str) or not 0 < len(source.encode('utf-8')) <= ceiling(256000):
        raise ValueError('invalid_source_size')
    validate_probe(probe_code, fields)
    compile(source, '<bound_probe_source>', 'exec', dont_inherit=True)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / 'input'
    workspace.mkdir()
    (workspace / 'source.py').write_text(source, encoding='utf-8')
    (workspace / 'model_probe.py').write_text(probe_code, encoding='utf-8')
    (workspace / 'bootstrap.py').write_text(BOOTSTRAP, encoding='utf-8')
    registry = EnvironmentRegistry(output / 'environments.json')
    registry.register(EnvironmentSpec('synthetic-source-probe', kind='docker', image=image,
                                      memory_limit='1g', cpu_limit=1))
    runner = JobRunner(output / 'jobs', registry)
    job = runner.submit_job('synthetic-source-probe', workspace, 'bootstrap.py',
                            args=['{output_file}'], expected_artifacts=['probe_result.json'],
                            job_id='probe', timeout=TIMEOUT_SECONDS, single_output_file='probe_result.json')
    job = runner.wait_until_terminal(job['id'], observation_seconds=10)
    evidence = {'status': 'failed', 'job_status': job['status'], 'exit_code': job.get('exit_code'),
                'source_sha256': _digest(source), 'probe_sha256': _digest(probe_code),
                'image': image, 'job_fingerprint': job['fingerprint'],
                'expected_fields': fields, 'limitations': LIMITATIONS}
    if job['status'] == 'completed':
        result_file = safe_path(Path(job['output_dir']), 'probe_result.json')
        try:
            evidence['scalars'] = scalar_result(result_file, fields)
        except (ValueError, UnicodeError, OSError, OverflowError):
            evidence['category'] = 'invalid_scalar_result'
        else:
            evidence.update(status='completed', result_sha256=sha256(result_file))
    else:
        evidence['category'] = 'probe_execution_failed'
        # Keep failed jobs failed. Optional diagnostics cannot become scalars,
        # a successful probe, or scientific evidence; missing/invalid data is ignored.
        if job['status'] == 'failed' and job.get('exit_code') == 1:
            result_file = safe_path(Path(job['output_dir']), 'probe_result.json')
            try:
                diagnostic = failure_diagnostic(result_file, source=source, probe_code=probe_code)
            except (ValueError, UnicodeError, OSError, OverflowError):
                pass
            else:
                evidence['failure_diagnostic'] = diagnostic
                evidence['failure_diagnostic_sha256'] = sha256(result_file)
                evidence['failure_diagnostic_limits'] = (
                    'Bootstrap-reported diagnostic hint, not independent proof: source shares '
                    'the interpreter. No arbitrary error messages, source text or locals are returned.')
    write_json(output / 'evidence.json', evidence)
    return evidence


def make_source_probe(directory, initial_files, image, audit=None):
    """Only immutable initial Python files can be selected; at most two jobs.

    Evidence lives outside the worker's virtual filesystem but inside its
    enclosing journal stage. The worker cannot rewrite persisted probe records.
    Model-written probes cannot see siblings: Docker mounts the three input
    Python files only. Generic execute and subprocess tools remain disabled.
    """
    from langchain_core.tools import tool
    from pydantic import BaseModel, ConfigDict, Field

    directory = Path(directory).resolve()
    allowed = {}
    for name, content in initial_files.items():
        if (isinstance(name, str) and name.endswith('.py') and isinstance(content, str)
                and not Path(name).is_absolute() and '..' not in Path(name).parts
                and 0 < len(content.encode('utf-8')) <= ceiling(256000)):
            allowed[name] = content
    evidence_root = directory.parent / 'source-probe-evidence' / directory.name
    attempts = 0
    run_lock = threading.Lock()
    unresolved = False

    def reject(category, **metadata):
        result = {'accepted': False, 'category': category, **metadata}
        if audit:
            audit[-1].setdefault('source_probe_rejections', []).append(result)
        return json.dumps(result)

    class ProbeArguments(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        source_name: str = Field(min_length=1, max_length=180)
        source_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
        probe_code: str = Field(min_length=1, max_length=maximum(12000))
        expected_fields: list[str] = Field(min_length=1, max_length=maximum(24))

    @tool(args_schema=ProbeArguments)
    def probe_source(source_name: str, source_sha256: str, probe_code: str, expected_fields: list[str]) -> str:
        """Check a source claim with one bounded synthetic example in isolated Docker.

        Select a read-only initial Python file and its exact SHA256. Supply only
        def probe(module): ... returning a flat dictionary with the requested
        field names and finite numerical/bool scalars. Import numpy inside that
        function if needed; module is the unmodified selected source. Use small
        synthetic arrays, explicit controls and counterexamples, never private
        data or benchmark scores. At most 2 probes, each 30 seconds/1 GiB/1 CPU.
        Results do not prove general invariance, biological validity or gates.
        Failed jobs may include bounded exception/line diagnostic hints; these do
        not establish whether a source defect or probe mistake caused the failure.
        """
        nonlocal attempts, unresolved
        name = source_name[1:] if source_name.startswith('/') else source_name
        source = allowed.get(name)
        if source is None:
            return reject('unknown_initial_source')
        path = safe_path(directory, name)
        expected_sha256 = _digest(source)
        if path.is_symlink() or not path.is_file() or sha256(path) != expected_sha256:
            return reject('initial_source_changed')
        if expected_sha256 != source_sha256:
            return reject('source_identity_mismatch', source_name=name, expected_source_sha256=expected_sha256)
        compile_target = 'probe'
        try:
            validate_probe(probe_code, expected_fields)
            compile_target = 'source'
            compile(source, '<bound_probe_source>', 'exec', dont_inherit=True)
        except SyntaxError as exc:
            return reject('compile_error', compile_target=compile_target, line=exc.lineno)
        except RecursionError:
            return reject('compile_depth_exceeded', compile_target=compile_target)
        except ValueError:
            return reject('invalid_probe_contract')
        # Serialize tool calls within a worker. An unresolved first job must
        # prevent any queued second probe, not merely prevent its own retry.
        with run_lock:
            if unresolved:
                return reject('prior_probe_unresolved')
            if not unrestricted() and attempts >= MAX_PROBES:
                return reject('probe_budget_exhausted', max_probes=MAX_PROBES)
            attempts += 1
            probe_number = attempts
            output = evidence_root / f'probe-{probe_number:03d}'
            unresolved = True
            # Infrastructure/unresolved states propagate, keeping the latch set.
            result = run_source_probe(source, probe_code, expected_fields, output, image=image)
            response = {**result, 'accepted': True, 'probe_number': probe_number,
                        'remaining_probes': None if unrestricted() else MAX_PROBES - attempts, 'source_name': name,
                        'evidence_sha256': sha256(output / 'evidence.json')}
            if audit:
                audit[-1].setdefault('source_probes', []).append(dict(response, evidence_path=str(output / 'evidence.json')))
            unresolved = False
            return json.dumps(response, ensure_ascii=False, allow_nan=False)

    if unrestricted():
        probe_source.description = probe_source.description.replace('At most 2 probes, each', 'Each probe uses')
    probe_source.handle_validation_error = lambda _: json.dumps({'accepted': False, 'category': 'invalid_probe_arguments'})
    probe_source.description += '\nController initial source bindings (copy the exact SHA, never a placeholder): ' + json.dumps(
        [{'source_name': name, 'source_sha256': _digest(source)} for name, source in allowed.items()])
    return probe_source
