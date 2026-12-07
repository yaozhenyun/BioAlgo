"""Approved environments and durable jobs. Local mode is explicitly NOT a sandbox."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from .paths import resolve_artifact, artifact_ref


ACTIVE_JOB_STATES = frozenset({'queued', 'pending', 'running', 'submitted'})
UNRESOLVED_JOB_STATES = ACTIVE_JOB_STATES | {'unknown', 'unknown_after_restart'}
TERMINAL_JOB_STATES = frozenset({'completed', 'failed', 'timed_out', 'cancelled', 'artifact_missing', 'artifact_invalid'})


class UnresolvedJobError(RuntimeError):
    """A job lacks a verified terminal state; never convert this to a failure."""
    def __init__(self, job, reason):
        self.job = job
        super().__init__(reason)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path escapes its assigned directory")
    return path


def candidate_environment() -> dict[str, str]:
    """Allowlist, rather than copying the parent's credential-bearing environment."""
    result = {key: os.environ[key] for key in ("SystemRoot", "WINDIR", "TEMP", "TMP") if key in os.environ}
    result.update({"PATH": os.defpath, "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1",
                   "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg"})
    return result


class _WindowsJob:
    """Kernel-owned descendant cleanup, including the Windows venv launcher tree."""
    def __init__(self, process):
        import ctypes
        from ctypes import wintypes
        class BasicLimits(ctypes.Structure):
            _fields_ = [("ProcessTime", ctypes.c_longlong), ("JobTime", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD), ("MinWorkingSet", ctypes.c_size_t),
                        ("MaxWorkingSet", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in ("ReadOperations", "WriteOperations", "OtherOperations", "ReadBytes", "WriteBytes", "OtherBytes")]
        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("Basic", BasicLimits), ("IO", IO), ("ProcessMemory", ctypes.c_size_t),
                        ("JobMemory", ctypes.c_size_t), ("PeakProcessMemory", ctypes.c_size_t), ("PeakJobMemory", ctypes.c_size_t)]
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError("Unable to create descendant cleanup job")
        limits = ExtendedLimits()
        limits.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            self.close()
            raise OSError("Unable to configure descendant cleanup job")
        if not self.kernel.AssignProcessToJobObject(self.handle, wintypes.HANDLE(int(process._handle))):
            self.close()
            raise OSError("Unable to assign process to descendant cleanup job")

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def _process_identity(pid: int) -> str | None:
    """Read process start identity, never signal a possibly reused external PID."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:
                return None
            created, exited, kerneltime, usertime = (wintypes.FILETIME() for _ in range(4))
            if not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kerneltime), ctypes.byref(usertime)):
                return None
            return str((created.dwHighDateTime << 32) | created.dwLowDateTime)
        finally:
            kernel.CloseHandle(handle)
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def validate_execution_limits(value: dict | None = None) -> dict:
    """Validate only bounded Docker resource options, never arbitrary CLI flags."""
    limits = {} if value is None else value
    if not isinstance(limits, dict) or set(limits) - {'memory_limit', 'cpu_limit'}:
        raise ValueError('Execution limits allow only memory_limit and cpu_limit')
    memory = limits.get('memory_limit', '1g')
    if not isinstance(memory, str) or not re.fullmatch(r'[1-9][0-9]{0,11}[kKmMgG]', memory):
        raise ValueError('Memory limit must be a positive integer with k, m or g suffix')
    memory = memory.lower()
    memory_bytes = int(memory[:-1]) * {'k': 1024, 'm': 1024**2, 'g': 1024**3}[memory[-1]]
    if memory_bytes > 16 * 1024**3:
        raise ValueError('Memory limit must not exceed 16g')
    cpu = limits.get('cpu_limit', 1)
    if type(cpu) not in {int, float} or not 0 < cpu <= 16 or not math.isfinite(cpu):
        raise ValueError('CPU limit must be a finite number greater than zero and at most 16')
    return {'memory_limit': memory, 'cpu_limit': cpu}


@dataclass(frozen=True)
class EnvironmentSpec:
    id: str
    kind: str = "docker"
    interpreter: str | None = None
    image: str | None = None
    description: str = ""
    conda_executable: str | None = None
    conda_prefix: str | None = None
    memory_limit: str = '1g'
    cpu_limit: float = 1

    def __post_init__(self):
        limits = validate_execution_limits({'memory_limit': self.memory_limit, 'cpu_limit': self.cpu_limit})
        object.__setattr__(self, 'memory_limit', limits['memory_limit'])


def active_host_environment(environment_id: str) -> EnvironmentSpec:
    """Explicit host selection; Conda does not provide execution isolation."""
    prefix = Path(sys.prefix)
    if (prefix / 'conda-meta').is_dir():
        conda = os.environ.get('CONDA_EXE') or str(prefix.parent.parent / 'bin/conda')
        # The approved server runtime is a relocated conda-pack environment,
        # with its interpreter already activated and no base conda launcher.
        # Only the explicit project runtime marker authorizes this direct form.
        if (not os.environ.get('CONDA_EXE') and not Path(conda).is_file()
                and (prefix / '.bioalgo-project').is_file()
                and Path(sys.executable).resolve().is_relative_to(prefix.resolve())):
            return EnvironmentSpec(environment_id, 'local', interpreter=sys.executable)
        return EnvironmentSpec(environment_id, 'local', interpreter=sys.executable,
                               conda_executable=conda, conda_prefix=str(prefix))
    return EnvironmentSpec(environment_id, 'local', interpreter=sys.executable)


class EnvironmentRegistry:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else None
        self.environments: dict[str, EnvironmentSpec] = {}
        if self.path and self.path.exists():
            self.environments = {item["id"]: EnvironmentSpec(**item) for item in json.loads(self.path.read_text())}

    def register(self, spec: EnvironmentSpec):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", spec.id) or spec.kind not in {"local", "docker"}:
            raise ValueError("Invalid approved environment")
        if spec.kind == "local" and (not spec.interpreter or not Path(spec.interpreter).is_file()):
            raise ValueError("Approved local interpreter must exist")
        if spec.conda_prefix or spec.conda_executable:
            if spec.kind != 'local' or not spec.conda_prefix or not spec.conda_executable:
                raise ValueError('Conda host selection requires both executable and prefix')
            prefix = Path(spec.conda_prefix).resolve()
            if not (prefix / 'conda-meta').is_dir() or not Path(spec.conda_executable).is_file():
                raise ValueError('Approved Linux Conda environment must exist')
            if os.name == 'nt' or not Path(spec.interpreter).resolve().is_relative_to(prefix):
                raise ValueError('Host interpreter must belong to the approved Linux Conda prefix')
        if spec.kind == "docker" and not spec.image:
            raise ValueError("Approved Docker image required; installation is a separate step")
        self.environments[spec.id] = spec
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps([asdict(item) for item in self.environments.values()], indent=2), encoding="utf-8")

    def resolve(self, environment_id: str) -> EnvironmentSpec:
        if environment_id not in self.environments:
            raise ValueError("Unknown environment ID")
        return self.environments[environment_id]

    def inspect(self) -> list[dict]:
        return [asdict(item) | {"available": bool(shutil.which("docker")) if item.kind == "docker" else Path(item.interpreter or "").is_file(),
                               "isolation": "container" if item.kind == "docker" else "none; explicit opt-in required"}
                for item in self.environments.values()]


class JobRunner:
    def __init__(self, root: Path | str, registry: EnvironmentRegistry, allow_local_execution: bool = False):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry, self.allow_local_execution = registry, allow_local_execution
        self._processes: dict[str, subprocess.Popen] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._windows_jobs: dict[str, _WindowsJob] = {}
        self._cancelled: set[str] = set()
        self._lock = threading.RLock()

    def _path(self, job_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", job_id):
            raise ValueError("Invalid job ID")
        return self.root / job_id / "job.json"

    def _container_identity(self, job_id: str, fingerprint: str) -> dict:
        # Job IDs such as "candidate" are local to a runner, whereas Docker
        # names share a daemon-wide namespace. Bind the name to this record
        # location as well as the specification without changing its fingerprint.
        record_path = str(self._path(job_id))
        identity = hashlib.sha256(json.dumps({
            'job_record_path': record_path, 'fingerprint': fingerprint,
        }, sort_keys=True).encode()).hexdigest()
        return {'identity_version': 1, 'job_record_path': record_path,
                'identity_sha256': identity, 'name': 'bioalgo-' + identity}

    def _owned_container_name(self, job: dict) -> str | None:
        recorded = job.get('container')
        if not isinstance(recorded, dict) or not isinstance(job.get('fingerprint'), str):
            return None
        expected = self._container_identity(job['id'], job['fingerprint'])
        # A copied/moved record is inspectable but must not cancel the original
        # runner's container. Legacy generic names do not prove ownership either.
        if recorded != expected:
            return None
        return recorded['name']

    def _save(self, job: dict):
        target = self._path(job["id"])
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name("job_" + uuid.uuid4().hex + ".tmp")
        temporary.write_text(json.dumps(job, indent=2), encoding="utf-8")
        for attempt in range(6):
            try:
                os.replace(temporary, target)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                # Windows readers/antivirus may briefly hold a non-share-delete handle.
                time.sleep(0.02 * (2 ** attempt))

    def get_job_status(self, job_id: str) -> dict:
        with self._lock:
            job = json.loads(self._path(job_id).read_text(encoding="utf-8"))
            if job["status"] in {"queued", "running"} and job_id not in self._threads:
                owner = job.get("supervisor_identity")
                if not owner or _process_identity(job.get("supervisor_pid", -1)) != owner:
                    # An earlier external job cannot be assumed dead or rerun safely.
                    job["status"] = "unknown_after_restart"
                    job["recovery"] = "Inspect persisted PID/container and artifacts; no automatic relaunch"
            if job["status"] == "completed":
                for artifact in job.get("artifacts", []):
                    path = resolve_artifact(artifact["path"])
                    if not path.is_file() or sha256(path) != artifact["sha256"]:
                        job["status"] = "artifact_invalid"
                        break
            return job

    def submit_job(self, environment_id: str, workspace: Path | str, script: str, args: list[str] | None = None,
                   expected_artifacts: list[str] | None = None, job_id: str | None = None, timeout: float = 120,
                   measure_resources: bool = False, single_output_file: str | None = None) -> dict:
        environment = self.registry.resolve(environment_id)
        if environment.kind == "local" and not self.allow_local_execution:
            raise PermissionError("Local execution requires explicit --allow-local-execution; local processes are not a security sandbox")
        workspace = Path(workspace).resolve()
        code = safe_path(workspace, script)
        if not code.is_file() or code.suffix != ".py":
            raise ValueError("A Python script in the approved workspace is required")
        # Defense in depth only; the orchestrator must export the minimal allowed inputs.
        forbidden = {"truth", "sealed", "evaluator", "evaluator_only", "evaluation_truth", "private_truth"}
        source_files = []
        for path in sorted(workspace.rglob("*")):
            if path.is_symlink():
                raise ValueError("Candidate workspaces cannot contain symbolic links")
            if any(part.lower() in forbidden for part in path.relative_to(workspace).parts):
                raise ValueError("Candidate workspace contains private evaluation resources")
            if path.is_file():
                source_files.append({"path": path.relative_to(workspace).as_posix(), "sha256": sha256(path)})
        if timeout <= 0 or timeout > 3600:
            raise ValueError("Job timeout must be between zero and 3600 seconds")
        args, expected_artifacts = list(args or []), list(expected_artifacts or [])
        if single_output_file is not None:
            if (environment.kind != 'docker' or measure_resources
                    or not isinstance(single_output_file, str)
                    or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', single_output_file)
                    or expected_artifacts != [single_output_file]):
                raise ValueError('Single-file output requires Docker, one simple artifact and no resource sidecar')
        spec = {"environment": asdict(environment), "workspace": str(workspace), "script": script,
                "args": args, "expected_artifacts": expected_artifacts, "timeout": timeout, "source_files": source_files}
        if single_output_file is not None:
            spec['single_output_file'] = single_output_file
        # With all capabilities dropped, image-root cannot write an ordinary
        # Linux output directory owned by the submitting user (mode 0755).
        # Bind-mount ownership must match; broad chmod or restored DAC_OVERRIDE
        # would unnecessarily weaken the existing sandbox.
        docker_user = f'{os.getuid()}:{os.getgid()}' if environment.kind == 'docker' and os.name != 'nt' else None
        if docker_user is not None:
            spec['docker_user'] = docker_user
        if measure_resources:
            if environment.kind == 'local' and (sys.platform != 'linux' or not Path('/usr/bin/time').is_file()):
                raise RuntimeError('Resource measurement requires Linux GNU /usr/bin/time')
            if 'resource_usage.perf' in expected_artifacts:
                raise ValueError('resource_usage.perf is reserved for runner measurements')
            spec['resource_measurement'] = {'tool': 'GNU time -v', 'scope': 'algorithm_process_tree'}
        fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        job_id = job_id or "job_" + fingerprint[:20]
        with self._lock:
            state_path = self._path(job_id)
            if state_path.exists():
                old = self.get_job_status(job_id)
                if old["fingerprint"] != fingerprint:
                    raise ValueError("Stable job ID already refers to a different specification")
                return old
            output = state_path.parent / "output"
            for artifact in expected_artifacts:
                safe_path(output, artifact)
            container = None
            if environment.kind == "docker":
                docker = shutil.which("docker")
                if not docker:
                    raise RuntimeError("Docker unavailable; refusing silent local fallback")
                container = self._container_identity(job_id, fingerprint)
                # --pull=never prevents candidate jobs from doing dependency/network setup.
                command = [docker, "run", "--pull=never", "--rm", "--name", container['name'],
                           "--label", 'bioalgo.job-identity=' + container['identity_sha256'],
                           "--network", "none", "--read-only", "--cpus", str(environment.cpu_limit),
                           "--memory", environment.memory_limit, "--pids-limit", "64",
                           "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--tmpfs", "/tmp:rw,nosuid,size=128m",
                           *(['--user', docker_user] if docker_user is not None else []),
                           "--mount", f"type=bind,source={workspace},target=/work,readonly",
                           "--mount", (f"type=bind,source={output / single_output_file},target=/probe-output.json"
                                       if single_output_file is not None else
                                       f"type=bind,source={output},target=/output"), "--workdir", "/work",
                           *(['--env', 'LC_ALL=C'] if measure_resources else []),
                           environment.image,
                           *(['/usr/bin/time', '-v', '-o', '/output/resource_usage.perf', '--'] if measure_resources else []),
                           "python", "/work/" + code.relative_to(workspace).as_posix()]
                command += [value.replace("{workspace}", "/work").replace("{output}", "/output")
                            .replace('{output_file}', '/probe-output.json' if single_output_file is not None else '{output_file}')
                            for value in args]
            else:
                command = [environment.interpreter, "-I", str(code)]
                if measure_resources:
                    command = ['/usr/bin/env', 'LC_ALL=C', '/usr/bin/time', '-v', '-o',
                               str(output / 'resource_usage.perf'), '--', *command]
                if environment.conda_prefix:
                    command = [environment.conda_executable, 'run', '--no-capture-output',
                               '-p', environment.conda_prefix, '--', *command]
                command += [value.replace("{workspace}", str(workspace)).replace("{output}", str(output)) for value in args]
            output.mkdir(parents=True)
            if single_output_file is not None:
                # Mount only this pre-created file; probes cannot create any
                # other host output. Other writes remain in bounded /tmp tmpfs.
                (output / single_output_file).touch(exist_ok=False)
            job = {"id": job_id, "fingerprint": fingerprint, "status": "queued", "spec": spec, "command": command,
                   "cwd": str(workspace), "output_dir": str(output), "log_path": str(state_path.parent / "process.log"),
                   "created_at": time.time(), "exit_code": None, "elapsed_seconds": None, "artifacts": [],
                   "supervisor_pid": os.getpid(), "supervisor_identity": _process_identity(os.getpid()),
                   "isolation": "container; no network; read-only source; no truth mount" if environment.kind == "docker" else "host process; credential-filtered environment; NOT a sandbox"}
            if container is not None:
                job['container'] = container
            self._save(job)
            thread = threading.Thread(target=self._run, args=(job,), name=job_id, daemon=True)
            self._threads[job_id] = thread
            thread.start()
            return job.copy()

    def _terminate(self, job_id: str, process: subprocess.Popen, job: dict):
        if job["spec"]["environment"]["kind"] == "docker":
            container_name = self._owned_container_name(job)
            if container_name is None:
                raise UnresolvedJobError(job, 'Docker container ownership is unverified; inspect legacy/moved record without cancelling a generic container name')
            docker = shutil.which("docker")
            if not docker:
                raise UnresolvedJobError(job, 'Docker CLI unavailable; container termination is unconfirmed')
            try:
                cleanup = subprocess.run([docker, "rm", "-f", container_name], stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL, timeout=20, env=candidate_environment())
            except (subprocess.TimeoutExpired, OSError) as exc:
                raise UnresolvedJobError(job, 'Docker termination is unconfirmed: ' + type(exc).__name__) from exc
            if cleanup.returncode != 0:
                # Even a raced auto-removal needs separate reconciliation.
                # A failed daemon command is not proof the container stopped.
                raise UnresolvedJobError(job, 'Docker termination command failed; container termination is unconfirmed')
            job['cancellation_confirmed'] = True
        if process.poll() is None:
            if os.name == "nt":
                cleanup_job = self._windows_jobs.get(job_id)
                if cleanup_job:
                    cleanup_job.close()
                else:
                    taskkill = str(Path(os.environ.get("SystemRoot", "C:\\Windows")) / "System32" / "taskkill.exe")
                    subprocess.run([taskkill, "/PID", str(process.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
            else:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                process.kill()
            except ProcessLookupError:
                pass

    def _run(self, job: dict):
        started = time.monotonic()
        process = None
        try:
            with open(job["log_path"], "wb") as log:
                options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
                process = subprocess.Popen(job["command"], cwd=job["cwd"], env=candidate_environment(),
                                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **options)
                if os.name == "nt":
                    self._windows_jobs[job["id"]] = _WindowsJob(process)
                with self._lock:
                    self._processes[job["id"]] = process
                    job.update(status="running", pid=process.pid)
                    self._save(job)
                while process.poll() is None:
                    if job["id"] in self._cancelled or (self._path(job["id"]).parent / "cancel.requested").exists():
                        self._terminate(job["id"], process, job)
                        job["status"] = "cancelled"
                        break
                    if time.monotonic() - started >= job["spec"]["timeout"]:
                        self._terminate(job["id"], process, job)
                        job["status"] = "timed_out"
                        break
                    time.sleep(0.05)
                process.wait(timeout=30)
            job["exit_code"] = process.returncode
            if job["status"] == "running":
                job["status"] = "completed" if process.returncode == 0 else "failed"
            for relative in job["spec"]["expected_artifacts"]:
                path = safe_path(Path(job["output_dir"]), relative)
                if path.is_file():
                    job["artifacts"].append({"path": artifact_ref(path), "sha256": sha256(path), "bytes": path.stat().st_size})
                elif job["status"] == "completed":
                    job["status"] = "artifact_missing"
        except UnresolvedJobError as exc:
            job.update(status='unknown_after_restart', error_type=type(exc).__name__,
                       cancellation_confirmed=False, recovery=str(exc))
        except Exception as exc:
            job.update(status="failed", error_type=type(exc).__name__)
            if process and process.poll() is None:
                try:
                    self._terminate(job["id"], process, job)
                except UnresolvedJobError as cleanup_error:
                    job.update(status='unknown_after_restart', cancellation_confirmed=False,
                               recovery=str(cleanup_error))
        finally:
            if job['spec'].get('resource_measurement'):
                perf = Path(job['output_dir']) / 'resource_usage.perf'
                job['resource_measurement'] = {
                    'tool': 'GNU time -v', 'memory_scope': 'algorithm_process_tree',
                    'status': 'unavailable',
                    'note': 'Killed jobs may have missing or incomplete logs; candidate-writable output is not tamper-proof'}
                try:
                    if perf.is_file() and not perf.is_symlink():
                        job['resource_measurement'].update(status='captured', path=artifact_ref(perf), sha256=sha256(perf), bytes=perf.stat().st_size)
                except OSError as exc:
                    job['resource_measurement']['error_type'] = type(exc).__name__
            cleanup_job = self._windows_jobs.pop(job["id"], None)
            if cleanup_job:
                cleanup_job.close()
            elif process and os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            job["elapsed_seconds"] = time.monotonic() - started
            with self._lock:
                self._save(job)
                self._processes.pop(job["id"], None)

    def read_job_log(self, job_id: str, max_bytes: int = 8192) -> str:
        max_bytes = max(0, min(max_bytes, 65536))
        path = resolve_artifact(self.get_job_status(job_id)["log_path"])
        if not path.exists() or max_bytes == 0:
            return ""
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - max_bytes))
            text = stream.read(max_bytes).decode("utf-8", errors="replace")
        return text

    def cancel_job(self, job_id: str) -> dict:
        with self._lock:
            job = self.get_job_status(job_id)
            if job["status"] in {"queued", "running", "unknown_after_restart"}:
                if job['spec']['environment']['kind'] == 'docker' and self._owned_container_name(job) is None:
                    # Do not even notify an old supervisor: it may still use the
                    # unsafe daemon-wide bioalgo-{job_id} cancellation fallback.
                    job.update(cancellation_requested=False, cancellation_confirmed=False,
                               recovery='Docker ownership unverified; legacy/moved record is read-only for cancellation')
                    return job
                self._cancelled.add(job_id)
                (self._path(job_id).parent / "cancel.requested").write_text("Cancellation requested by job API\n", encoding="utf-8")
                job["cancellation_requested"] = True
                if job["status"] == "unknown_after_restart":
                    job["cancellation_confirmed"] = False
                    job["recovery"] = "Supervisor unavailable; cancellation marker saved, inspect container/process before claiming termination"
        return job

    def wait(self, job_id: str, timeout: float = 180) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.get_job_status(job_id)
            if job["status"] not in {"queued", "running"}:
                return job
            time.sleep(0.05)
        raise TimeoutError("Job polling deadline exceeded; job remains tracked")

    def wait_until_terminal(self, job_id: str, observation_seconds: float = 30) -> dict:
        """Continue observing a verified supervisor; the job owns its deadline.

        A polling timeout is not an execution timeout. Unknown or orphaned
        states are preserved for reconciliation, never accepted or relaunched.
        """
        if not 0 < observation_seconds <= 60:
            raise ValueError('Observation interval must be positive and at most 60 seconds')
        while True:
            observation_expired = False
            try:
                job = self.wait(job_id, timeout=observation_seconds)
            except TimeoutError:
                observation_expired = True
                job = self.get_job_status(job_id)
            if job.get('status') in TERMINAL_JOB_STATES:
                return job
            thread = self._threads.get(job_id)
            owner = job.get('supervisor_identity')
            verified_owner = bool(owner and _process_identity(job.get('supervisor_pid', -1)) == owner)
            # A local thread is stronger evidence than its owning process: the
            # process can outlive a failed worker thread indefinitely.
            verified_supervisor = thread.is_alive() if thread is not None else verified_owner
            if job.get('status') not in ACTIVE_JOB_STATES or not verified_supervisor:
                raise UnresolvedJobError(job, 'Candidate job has no verified terminal state or live supervisor; no relaunch')
            if thread is None:
                # A process identity alone does not prove its worker is alive.
                # Observe it only within the recorded job deadline plus cleanup
                # allowance; expiry remains unresolved, never a terminal result.
                try:
                    remaining = float(job['created_at']) + float(job['spec']['timeout']) + 60 - time.time()
                except (KeyError, TypeError, ValueError):
                    remaining = -1
                if not 0 < remaining <= 3660:
                    raise UnresolvedJobError(job, 'External supervisor has no current bounded job deadline; no relaunch')
            if observation_expired:
                print(json.dumps({'job_id': job_id, 'status': job['status'],
                    'observation_timeout': True, 'supervisor_live_verified': True}), flush=True)
            else:
                # wait() returns immediately for unsupported transitional states.
                # Do not turn pending/submitted snapshots into a busy loop.
                time.sleep(min(observation_seconds, 0.05))


def isolation_status() -> dict:
    docker = shutil.which("docker")
    if not docker:
        return {"docker_cli": False, "docker_daemon": False, "docker_available": False, "local_requires_explicit_opt_in": True}
    try:
        probe = subprocess.run([docker, "info", "--format", "{{.ServerVersion}}"], capture_output=True, timeout=8, env=candidate_environment())
        return {"docker_cli": True, "docker_daemon": probe.returncode == 0, "docker_available": probe.returncode == 0, "local_requires_explicit_opt_in": True}
    except (OSError, subprocess.TimeoutExpired):
        return {"docker_cli": True, "docker_daemon": False, "docker_available": False, "local_requires_explicit_opt_in": True}
