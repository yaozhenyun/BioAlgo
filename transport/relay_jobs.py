"""Short-lived, in-memory Responses delivery across the existing SSH tunnel."""

import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request


RESULT_CHUNK = 64 * 1024
UPSTREAM_SOCKET_TIMEOUT = 600
RESPONSE_LIMIT = 32 * 1024 * 1024
MAX_JOBS = 8
RESULT_TTL = 900
PATH = re.compile(r"/relay-jobs/([0-9a-f]{32})(?:\?offset=(\d{1,9}))?\Z")
FORWARDED_HEADERS = ("content-type", "x-request-id", "retry-after")


class Job:
    def __init__(self, identity, data):
        self.identity = identity
        self.request_digest = hashlib.sha256(data).digest()
        self.lock = threading.Lock()
        self.data = bytearray()
        self.status = None
        self.headers = {}
        self.state = "pending"
        self.finished_at = None

    def snapshot(self, offset):
        with self.lock:
            if offset < 0 or offset > len(self.data):
                raise ValueError("Unknown offset")
            return self.state, self.status, self.headers, bytes(self.data[offset:offset + RESULT_CHUNK])


class ResponseJobs:
    def __init__(self, recorder, opener=None):
        self.record = recorder
        self.open = opener or urllib.request.urlopen
        self.lock = threading.Lock()
        self.jobs = {}

    def submit(self, identity, auth, data):
        key = hashlib.sha256(auth.encode()).digest(), identity
        with self.lock:
            cutoff = time.monotonic() - RESULT_TTL
            expired = [k for k, job in self.jobs.items()
                       if job.finished_at is not None and job.finished_at < cutoff]
            for item in expired:
                del self.jobs[item]
            cached = self.jobs.get(key)
            if cached is not None:
                if cached.request_digest != hashlib.sha256(data).digest():
                    raise ValueError("Request identity mismatch")
                return
            if len(self.jobs) >= MAX_JOBS:
                # Evict only completed jobs. The bridge never resubmits a POST.
                completed = [(j.finished_at, k) for k, j in self.jobs.items() if j.finished_at is not None]
                if not completed:
                    raise OverflowError("Response capacity")
                del self.jobs[min(completed)[1]]
            job = self.jobs[key] = Job(identity, data)
            threading.Thread(target=self._run, args=(job, auth, data), daemon=True).start()

    def get(self, identity, auth):
        with self.lock:
            return self.jobs.get((hashlib.sha256(auth.encode()).digest(), identity))

    def _run(self, job, auth, data):
        start = time.monotonic()
        record = {
            "id": job.identity, "started_unix": time.time(), "method": "POST",
            "path": "/relay-jobs", "original_request_bytes": len(data), "phase": "upstream_request",
            "upstream_status": None, "body_bytes_forwarded": 0,
        }
        try:
            request = urllib.request.Request(
                "https://api.openai.com/v1/responses", data=data, method="POST",
                headers={"Authorization": auth, "Content-Type": "application/json"},
            )
            try:
                upstream = self.open(request, timeout=UPSTREAM_SOCKET_TIMEOUT)
            except urllib.error.HTTPError as error:
                upstream = error
            with upstream:
                record["upstream_status"] = upstream.status
                record["phase"] = "upstream_response"
                with job.lock:
                    job.status = upstream.status
                    job.headers = {
                        name: value for name in FORWARDED_HEADERS
                        if isinstance(value := upstream.headers.get(name), str)
                        and re.fullmatch(r"[A-Za-z0-9._:/ ;=+-]{1,200}", value)
                    }
                    job.state = "streaming"
                while chunk := upstream.read1(RESULT_CHUNK):
                    with job.lock:
                        if len(job.data) + len(chunk) > RESPONSE_LIMIT:
                            raise OverflowError("Response size")
                        job.data.extend(chunk)
                        record["body_bytes_forwarded"] += len(chunk)
            with job.lock:
                job.state = "complete"
            record["outcome"] = "response_retained"
        except Exception as error:
            with job.lock:
                job.state = "failed"
            record.update(outcome="relay_transport_error", error_type=type(error).__name__)
        finally:
            with job.lock:
                job.finished_at = time.monotonic()
            record["elapsed_seconds"] = round(time.monotonic() - start, 3)
            try:
                self.record(record)
            except OSError:
                pass


def handle_job(handler, jobs, decode, max_body):
    """Return true if this request belongs to the internal result protocol."""
    if not handler.path.startswith("/relay-jobs/"):
        return False
    match = PATH.fullmatch(handler.path)
    auth = handler.headers.get("Authorization", "")
    if match is None or not auth.startswith("Bearer "):
        handler.send_error(403)
        return True

    def send(code, payload, headers=()):
        handler.send_response(code)
        handler.send_header("Content-Length", str(len(payload)))
        handler.send_header("Connection", "close")
        for name, value in headers:
            handler.send_header(name, str(value))
        handler.end_headers()
        handler.close_connection = True
        if payload:
            handler.wfile.write(payload)

    identity, offset = match.groups()
    try:
        if handler.command == "POST" and offset is None:
            length = int(handler.headers.get("Content-Length", "0"))
            if not 0 < length <= max_body:
                raise ValueError("Request length")
            handler.connection.settimeout(20)
            wire = handler.rfile.read(length)
            if len(wire) != length:
                raise ValueError("Short request")
            jobs.submit(identity, auth, decode(wire, auth))
            send(202, b"")
        elif handler.command == "GET" and offset is not None:
            job = jobs.get(identity, auth)
            if job is None:
                send(404, b"")
            else:
                state, status, headers, chunk = job.snapshot(int(offset))
                info = [("X-Job-State", state), ("X-Job-Offset", offset)]
                if status is not None:
                    info.append(("X-Job-Status", status))
                info.extend(("X-Job-" + name, value) for name, value in headers.items())
                send(200, chunk, info)
        else:
            send(405, b"")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        send(409, b"")
    except OverflowError:
        send(503, b"")
    except OSError:
        handler.close_connection = True
    return True
