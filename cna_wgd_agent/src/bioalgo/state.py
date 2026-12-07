"""Transactional task DAG and resumable stages, independent of worker SDKs."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable

from .contracts import Budget, ExecutionStatus, ScientificOutcome, TaskSpec
from .util import jsonable, redact, sha256, stable_hash, utcnow
from .paths import resolve_artifact, artifact_ref


class StateError(ValueError):
    pass


TRANSITIONS = {
    "pending": {"ready", "blocked", "cancelled"},
    "ready": {"running", "blocked", "cancelled"},
    "running": {"completed", "failed", "blocked", "cancelled"},
    "blocked": {"ready", "cancelled"},
    "failed": {"cancelled"},
    "completed": set(),
    "cancelled": set(),
}


def validate_graph(tasks: Iterable[TaskSpec], max_active_tasks: int = 8) -> list[TaskSpec]:
    tasks = list(tasks)
    ids = {task.id for task in tasks}
    if len(ids) != len(tasks):
        raise StateError("Duplicate task IDs; revisions require a new ID")
    active = sum(task.execution_status not in {"completed", "failed", "cancelled"} for task in tasks)
    if active > max_active_tasks:
        raise StateError("Active task budget exhausted")
    by_id = {task.id: task for task in tasks}
    for task in tasks:
        missing = set(task.dependencies) - ids
        if missing:
            raise StateError(f"Missing dependencies for {task.id}: {sorted(missing)}")
        if task.parent_task and task.parent_task not in ids:
            raise StateError(f"Missing parent task for {task.id}")
        if task.revision_of and task.revision_of not in ids:
            raise StateError(f"Missing revision predecessor for {task.id}")
        if task.revision_of and by_id[task.revision_of].revision >= task.revision:
            raise StateError("Task revision numbers must increase")
    # Dependency edges, ancestry and the outer research loop are distinct.
    order, visited, visiting = [], set(), set()

    def visit(task_id):
        if task_id in visiting:
            raise StateError("Task dependency cycle")
        if task_id in visited:
            return
        visiting.add(task_id)
        for parent in by_id[task_id].dependencies:
            visit(parent)
        visiting.remove(task_id)
        visited.add(task_id)
        order.append(by_id[task_id])

    for task in tasks:
        visit(task.id)
    return order


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS runs (
          id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
          status TEXT NOT NULL, mode TEXT NOT NULL, config TEXT NOT NULL,
          code_version TEXT NOT NULL, replans INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS records (
          run_id TEXT NOT NULL REFERENCES runs(id), kind TEXT NOT NULL,
          id TEXT NOT NULL, payload TEXT NOT NULL,
          PRIMARY KEY (run_id,kind,id));
        CREATE TABLE IF NOT EXISTS events (
          seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
          time TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS stages (
          run_id TEXT NOT NULL, id TEXT NOT NULL, status TEXT NOT NULL,
          fingerprint TEXT NOT NULL, outputs TEXT NOT NULL, result TEXT,
          started_at TEXT, finished_at TEXT, attempts INTEGER NOT NULL DEFAULT 0,
          PRIMARY KEY (run_id,id));
        CREATE TABLE IF NOT EXISTS stage_attempt_history (
          run_id TEXT NOT NULL, stage_id TEXT NOT NULL, attempt INTEGER NOT NULL,
          snapshot TEXT NOT NULL, PRIMARY KEY (run_id,stage_id,attempt));
        """)
        self.db.commit()

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def event(self, run_id: str, kind: str, payload: Any):
        self.db.execute("INSERT INTO events(run_id,time,kind,payload) VALUES(?,?,?,?)",
                        (run_id, utcnow(), kind, redact(json.dumps(jsonable(payload), allow_nan=False))))
        self.db.commit()

    def create_run(self, run_id: str, mode: str, config: dict, code_version: str):
        previous = self.db.execute("SELECT config,code_version FROM runs WHERE id=?", (run_id,)).fetchone()
        if previous:
            if json.loads(previous["config"]) != jsonable(config) or previous["code_version"] != code_version:
                raise StateError("Run configuration/code changed; create a new run version")
            return
        self.db.execute("INSERT INTO runs(id,created_at,updated_at,status,mode,config,code_version) VALUES(?,?,?,?,?,?,?)",
                        (run_id, utcnow(), utcnow(), "running", mode, json.dumps(jsonable(config)), code_version))
        self.db.commit()
        self.event(run_id, "run_created", {"mode": mode, "config": config, "code_version": code_version})

    def run(self, run_id: str) -> dict:
        row = self.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise StateError(f"Unknown run: {run_id}")
        result = dict(row)
        result["config"] = json.loads(result["config"])
        return result

    def finish_run(self, run_id: str, status: str):
        self.db.execute("UPDATE runs SET status=?,updated_at=? WHERE id=?", (status, utcnow(), run_id))
        self.db.commit()
        self.event(run_id, "run_checkpoint", {"status": status})

    def put(self, run_id: str, kind: str, record: Any, *, immutable: bool = True):
        record = jsonable(record)
        record_id = record["id"]
        if kind == "candidate" and record.get("revision_of"):
            ancestry = {item["id"]: item for item in self.records(run_id, "candidate")}
            parent = ancestry.get(record["revision_of"])
            if parent is None or parent["id"] == record_id:
                raise StateError("Candidate revision requires an existing different predecessor")
            if record["revision"] <= parent["revision"] or record["task_id"] != parent["task_id"]:
                raise StateError("Candidate revision must increase within the same development task")
        serialized = json.dumps(record, sort_keys=True, allow_nan=False)
        existing = self.db.execute("SELECT payload FROM records WHERE run_id=? AND kind=? AND id=?",
                                   (run_id, kind, record_id)).fetchone()
        if existing and existing[0] != serialized and immutable:
            raise StateError(f"Immutable {kind} changed; register a new revision: {record_id}")
        self.db.execute("INSERT INTO records VALUES(?,?,?,?) ON CONFLICT(run_id,kind,id) DO UPDATE SET payload=excluded.payload",
                        (run_id, kind, record_id, serialized))
        self.db.commit()
        if not existing or existing[0] != serialized:
            self.event(run_id, f"{kind}_registered", {"id": record_id})

    def records(self, run_id: str, kind: str) -> list[dict]:
        return [json.loads(row[0]) for row in self.db.execute(
            "SELECT payload FROM records WHERE run_id=? AND kind=? ORDER BY id", (run_id, kind))]

    def events(self, run_id: str) -> list[dict]:
        return [{**dict(row), "payload": json.loads(row["payload"])} for row in self.db.execute(
            "SELECT * FROM events WHERE run_id=? ORDER BY seq", (run_id,))]

    def register_graph(self, run_id: str, tasks: list[TaskSpec], budget: Budget):
        existing = {t["id"]: TaskSpec.model_validate(t) for t in self.records(run_id, "task")}
        for task in tasks:
            if task.id in existing:
                old = existing[task.id].model_dump(exclude={"execution_status", "scientific_outcome"})
                new = task.model_dump(exclude={"execution_status", "scientific_outcome"})
                if old != new:
                    raise StateError("Planner attempted to overwrite a task instead of creating a revision")
            else:
                if task.execution_status != "pending" or task.scientific_outcome != "not evaluated":
                    raise StateError("New task proposals must start pending and not evaluated; the orchestrator owns status")
                existing[task.id] = task
        ordered = validate_graph(existing.values(), budget.max_active_tasks)
        # Validate the entire proposal before any mutation.
        with self.db:
            for task in ordered:
                self.db.execute("INSERT OR IGNORE INTO records VALUES(?,?,?,?)",
                                (run_id, "task", task.id, task.model_dump_json()))
        self.event(run_id, "graph_validated", {"task_ids": [t.id for t in ordered]})

    def transition(self, run_id: str, task_id: str, status: str, *, outcome: str | None = None,
                   artifacts: list[Path] | None = None):
        tasks = {t["id"]: t for t in self.records(run_id, "task")}
        if task_id not in tasks:
            raise StateError("Unknown task")
        task = tasks[task_id]
        if status == task["execution_status"]:
            return
        if status not in TRANSITIONS[task["execution_status"]]:
            raise StateError(f"Invalid transition {task['execution_status']} -> {status}")
        if status in {"ready", "running", "completed"}:
            if any(tasks[d]["execution_status"] != "completed" for d in task["dependencies"]):
                raise StateError("Dependencies have not completed")
        if status == "running":
            for path in task["input_artifacts"]:
                if not resolve_artifact(path).is_file():
                    raise StateError(f"Missing input artifact: {path}")
        if status == "completed":
            required = [resolve_artifact(p) for p in task["output_contract"].get("required_paths", [])]
            for path in [*(artifacts or []), *required]:
                if not Path(path).is_file() or Path(path).stat().st_size == 0:
                    raise StateError(f"Missing or empty output artifact: {path}")
            if task["output_contract"].get("requires_artifacts") and not artifacts and not required:
                raise StateError("Artifact completion check requires actual files")
        task["execution_status"] = ExecutionStatus(status)
        if outcome is not None:
            task["scientific_outcome"] = ScientificOutcome(outcome)
        checked = TaskSpec.model_validate(task)
        self.put(run_id, "task", checked, immutable=False)
        self.event(run_id, "task_transition", {"task_id": task_id, "status": status, "outcome": outcome})

    def ready_tasks(self, run_id: str) -> list[dict]:
        tasks = self.records(run_id, "task")
        completed = {t["id"] for t in tasks if t["execution_status"] == "completed"}
        for task in tasks:
            if task["execution_status"] == "pending" and set(task["dependencies"]) <= completed:
                self.transition(run_id, task["id"], "ready")
        return [t for t in self.records(run_id, "task") if t["execution_status"] == "ready"]

    def start_task(self, run_id: str, task_id: str):
        """Persist actual worker start, preserving already completed work on resume."""
        self.ready_tasks(run_id)
        tasks = {t["id"]: t for t in self.records(run_id, "task")}
        status = tasks[task_id]["execution_status"]
        if status in {"completed", "running"}:
            return
        if status == "blocked":
            self.transition(run_id, task_id, "ready")
        self.transition(run_id, task_id, "running")

    def consume_replan(self, run_id: str, evidence: list[str], limit: int):
        if not evidence:
            raise StateError("Replanning requires evidence")
        with self.db:
            cursor = self.db.execute("UPDATE runs SET replans=replans+1 WHERE id=? AND replans<?", (run_id, limit))
            if cursor.rowcount != 1:
                raise StateError("Replanning budget exhausted")
        self.event(run_id, "replanning", {"evidence": evidence})

    def stage(self, run_id: str, stage_id: str, fingerprint: Any,
              operation: Callable[[], tuple[Any, list[Path]]], *, retry_failed_gateway: bool = False) -> Any:
        """Resume only after hash validation. Never blindly replay a possibly costly job."""
        fingerprint = stable_hash(fingerprint)
        old = self.db.execute("SELECT * FROM stages WHERE run_id=? AND id=?", (run_id, stage_id)).fetchone()
        if old:
            if old["fingerprint"] != fingerprint:
                raise StateError("Stage inputs/code changed; use a new run version")
            if old["status"] == "completed":
                for path, digest in json.loads(old["outputs"]).items():
                    if not resolve_artifact(path).is_file() or sha256(path) != digest:
                        self.event(run_id, "artifact_invalid", {"stage": stage_id, "path": path})
                        raise StateError("Completed-stage artifact missing or altered; explicit new revision required")
                self.event(run_id, "stage_resumed", {"stage": stage_id})
                return json.loads(old["result"])
            if old["status"] == "running":
                self.event(run_id, "interrupted_stage", {"stage": stage_id, "completion": "unknown"})
                raise StateError("Interrupted stage has unknown completion; reconcile saved job before retrying")
            failure = json.loads(old['result'] or '{}')
            eligible = old['status'] == 'failed' and (
                (failure.get('failure_category') == 'http_error' and failure.get('http_status') in {502, 503, 504})
                or (failure.get('failure_category') == 'protocol' and failure.get('stream_failure_kind') == 'connection_ended'))
            if not retry_failed_gateway or not eligible:
                raise StateError("Failed or blocked stage requires an explicit new stage/run revision")
        with self.db:
            if old:
                # Preserve the complete failed attempt before beginning an explicit revision.
                self.db.execute('INSERT INTO stage_attempt_history VALUES(?,?,?,?)',
                                (run_id, stage_id, old['attempts'], json.dumps(dict(old))))
                self.db.execute("UPDATE stages SET status='running', outputs='{}', result=NULL, started_at=?, finished_at=NULL, attempts=attempts+1 WHERE run_id=? AND id=?",
                                (utcnow(), run_id, stage_id))
                self.db.execute("UPDATE runs SET status='running',updated_at=? WHERE id=?", (utcnow(), run_id))
            else:
                self.db.execute("INSERT INTO stages(run_id,id,status,fingerprint,outputs,started_at,attempts) VALUES(?,?,?,?,?,?,1)",
                                (run_id, stage_id, "running", fingerprint, "{}", utcnow()))
        if old:
            self.event(run_id, 'stage_retry_authorized', {'stage': stage_id, 'previous_attempt': old['attempts'],
                       'reason': 'Explicit resume of transient gateway failure; shared request ledger retained'})
        self.event(run_id, "stage_started", {"stage": stage_id})
        try:
            result, outputs = operation()
            checksums = {}
            for path in outputs:
                path = Path(path).resolve()
                if not path.is_file() or path.stat().st_size == 0:
                    raise StateError(f"Stage did not produce required artifact: {path}")
                checksums[artifact_ref(path)] = sha256(path)
            with self.db:
                self.db.execute("UPDATE stages SET status='completed',outputs=?,result=?,finished_at=? WHERE run_id=? AND id=?",
                                (json.dumps(checksums), json.dumps(jsonable(result), allow_nan=False), utcnow(), run_id, stage_id))
            self.event(run_id, "stage_completed", {"stage": stage_id, "artifacts": checksums})
            return jsonable(result)
        except BaseException as exc:
            # KeyboardInterrupt/SystemExit are unknown rather than safely retryable failures.
            status = "failed" if isinstance(exc, Exception) else "running"
            diagnostic = getattr(exc, 'diagnostic', None) or {}
            failure = {'error': redact(exc), 'failure_category': getattr(exc, 'category', None),
                       'http_status': diagnostic.get('http_status'),
                       'stream_failure_kind': diagnostic.get('transport_observation', {}).get('stream_failure_kind')}
            self.db.execute("UPDATE stages SET status=?,result=?,finished_at=? WHERE run_id=? AND id=?",
                            (status, json.dumps(failure), utcnow(), run_id, stage_id))
            self.db.commit()
            self.event(run_id, "stage_failed", {"stage": stage_id, "status": status, "error": redact(exc)})
            raise

    def reconcile_stage(self, run_id: str, stage_id: str, result: dict, outputs: list[Path]):
        """Explicit artifact-checked recovery; callers first reconcile a stable job ID."""
        row = self.db.execute("SELECT status FROM stages WHERE run_id=? AND id=?", (run_id, stage_id)).fetchone()
        if row is None or row[0] != "running":
            raise StateError("Only interrupted running stages can be reconciled")
        if not outputs or any(not Path(p).is_file() or not Path(p).stat().st_size for p in outputs):
            raise StateError("Reconciliation requires nonempty validated artifacts")
        checksums = {artifact_ref(p): sha256(p) for p in outputs}
        self.db.execute("UPDATE stages SET status='completed',outputs=?,result=?,finished_at=? WHERE run_id=? AND id=?",
                        (json.dumps(checksums), json.dumps(jsonable(result)), utcnow(), run_id, stage_id))
        self.db.commit()
        self.event(run_id, "stage_reconciled", {"stage": stage_id, "artifacts": checksums})

    def stages(self, run_id: str) -> list[dict]:
        return [{**dict(row), "outputs": json.loads(row["outputs"])} for row in self.db.execute(
            "SELECT * FROM stages WHERE run_id=? ORDER BY rowid", (run_id,))]
