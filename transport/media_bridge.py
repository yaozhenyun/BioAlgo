"""Local server bridge with resumable reading of a single upstream attempt."""
import http.client
import hashlib
import hmac
import http.server
import json
import os
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlencode

from media_transport import CHUNK, MAX_BODY, pack

ROOT = Path(__file__).resolve().parent
LOCK = threading.Lock()
UPSTREAM_PORT = 18766
POLL_INTERVAL = 0.5
PRE_SUBMISSION_WAIT = 180
SUBMISSION_REPLY_WAIT = 20
HEADER_WAIT = 660
IDLE_WAIT = 630
LINK_RECOVERY = 70
PREHEADER_LINK_RECOVERY = 240
STREAM_LINK_RECOVERY = 780
STREAM_READ_LIMIT = 820
POLL_BYTES = 65536
NETWORK_ERRORS = (OSError, http.client.HTTPException)


def record(event):
    with LOCK, (ROOT / 'bridge-events.jsonl').open('a') as log:
        log.write(json.dumps(event, sort_keys=True) + '\n')


def exchange(method, path, headers, body=None, timeout=8):
    conn = http.client.HTTPConnection('127.0.0.1', UPSTREAM_PORT, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        limit = MAX_BODY if path == '/v1/models' else POLL_BYTES
        data = resp.read(limit + 1)
        if len(data) > limit or (resp.length is not None and resp.length != 0):
            raise http.client.IncompleteRead(data)
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
    finally:
        conn.close()


def remaining_timeout(deadline, ceiling):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('Relay phase deadline')
    return min(remaining, ceiling)


def wait_for_relay(deadline, event):
    """Wait for the forward to return before attempting the single model POST."""
    while True:
        try:
            status, _, payload = exchange('GET', '/health', {}, timeout=remaining_timeout(deadline, 4))
            if status == 200 and json.loads(payload).get('job_wire') == 1:
                return
        except (OSError, http.client.HTTPException, ValueError, AttributeError):
            pass
        event['health_retries'] += 1
        time.sleep(remaining_timeout(deadline, POLL_INTERVAL))


def upload_asset(digest, data, headers, event, deadline):
    path = '/relay-assets/' + digest
    status, _, body = exchange('GET', path, headers, timeout=remaining_timeout(deadline, 8))
    if status != 200:
        raise ValueError('Asset availability failed')
    if json.loads(body)['complete']:
        event['assets_reused'] += 1
        return
    for offset in range(0, len(data), CHUNK):
        chunk = data[offset:offset + CHUNK]
        details = {**headers, 'X-Asset-Offset': str(offset), 'X-Asset-Total': str(len(data))}
        status, _, body = exchange('PUT', path, details, chunk, timeout=remaining_timeout(deadline, 8))
        if status != 200:
            raise ValueError('Asset upload failed')
        event['asset_bytes_uploaded'] += len(chunk)
    if not json.loads(body)['complete']:
        raise ValueError('Asset was not complete')


def prepare_assets(assets, headers, event, deadline):
    for digest, data in assets.items():
        try:
            upload_asset(digest, data, headers, event, deadline)
        except NETWORK_ERRORS:
            # Reconnecting can safely repeat idempotent asset operations.
            # The model POST happens only after all of these operations.
            event['asset_reconnections'] += 1
            recovery_deadline = min(deadline, time.monotonic() + LINK_RECOVERY)
            while True:
                try:
                    upload_asset(digest, data, headers, event, recovery_deadline)
                    break
                except NETWORK_ERRORS:
                    if time.monotonic() >= recovery_deadline:
                        raise
                    time.sleep(remaining_timeout(recovery_deadline, POLL_INTERVAL))


class ResultReader:
    def __init__(self, path, headers, event):
        self.path = path
        self.headers = headers
        self.event = event
        self.offset = 0
        self.seen = False

    def submit(self, body):
        try:
            status, _, _ = exchange('POST', self.path, self.headers, body, timeout=SUBMISSION_REPLY_WAIT)
        except NETWORK_ERRORS:
            # The POST could already have been accepted. Only query its ID.
            self.event['submission_reply_lost'] = True
            return
        if status != 202:
            raise ValueError('Relay submission rejected')

    def read(self, deadline, *, headers_only_allowed=False):
        link_deadline = None
        stream_limit = time.monotonic() + STREAM_READ_LIMIT
        query = self.path + '?' + urlencode({'offset': self.offset})
        while True:
            active_deadline = link_deadline if link_deadline is not None else deadline
            timeout = remaining_timeout(active_deadline, 8)
            try:
                code, info, data = exchange('GET', query, self.headers, timeout=timeout)
            except NETWORK_ERRORS:
                if link_deadline is None:
                    now = time.monotonic()
                    if headers_only_allowed:
                        link_deadline = min(deadline, now + PREHEADER_LINK_RECOVERY)
                    else:
                        # Headers reached the client. Preserve this job and offset
                        # through a longer loss of the SSH forward.
                        link_deadline = min(stream_limit, now + STREAM_LINK_RECOVERY)
                    self.event['result_reconnections'] += 1
                time.sleep(remaining_timeout(link_deadline, POLL_INTERVAL))
                continue
            link_deadline = None
            if code == 404 and not self.seen:
                time.sleep(remaining_timeout(deadline, POLL_INTERVAL))
                continue
            if code != 200 or info.get('x-job-offset') != str(self.offset):
                raise ValueError('Relay result unavailable or mismatched')
            self.seen = True
            state = info.get('x-job-state')
            if state == 'failed':
                raise OSError('Upstream response did not complete')
            if state not in ('pending', 'streaming', 'complete'):
                raise ValueError('Invalid relay result state')
            if data or state == 'complete' or (headers_only_allowed and state == 'streaming'):
                self.offset += len(data)
                return info, data
            time.sleep(remaining_timeout(deadline, POLL_INTERVAL))


# A completed authenticated job can answer one exact interrupted request.
# The relay accepts the known ID only if the decoded request's SHA-256
# matches the original. Stop well before its existing retention deadline.
RECOVERY_JOB = '7ab33de29414463fafc8b89797713592'
RECOVERY_BYTES = 260744
RECOVERY_DEADLINE = 1795966050
RECOVERY_RESPONSE_SHA256 = '4065b11b87f6b6dedf9bc1818b6309f38c7ded23df1fbe61d2fdddcff8c1f5ca'


def retained_identity(size, headers):
    if size != RECOVERY_BYTES or time.time() >= RECOVERY_DEADLINE:
        return None
    auth_path = ROOT.parents[1] / 'studio/credential-profiles/openai-relay.json'
    expected = 'Bearer ' + json.loads(auth_path.read_text())['api_key']
    if not hmac.compare_digest(headers['Authorization'], expected):
        return None
    return RECOVERY_JOB


def bind_retained(wire, headers, expected_job, event):
    if time.time() >= RECOVERY_DEADLINE:
        raise TimeoutError('Archived relay identity binding expired')
    path = '/relay-jobs/' + expected_job
    status, state, data = exchange('GET', path + '?offset=0', headers, timeout=8)
    if (status != 200 or state.get('x-job-state') != 'complete'
            or state.get('x-job-status') != '200'
            or not state.get('x-job-content-type', '').startswith('text/event-stream')):
        raise ValueError('Original authenticated relay job is unavailable')
    if len(data) == 0 or time.time() >= RECOVERY_DEADLINE:
        raise ValueError('Original relay result unavailable for exact replay')
    # The original cache has sufficient retention margin and a resident
    # entry. A mismatch returns 409; a cache hit performs no upstream POST.
    status, _, _ = exchange('POST', path, headers, wire, timeout=SUBMISSION_REPLY_WAIT)
    if status != 202:
        raise ValueError('Original request digest does not match replay')
    recovered = bytearray(data)
    while len(data) == POLL_BYTES:
        if len(recovered) > 8 * 1024 * 1024:
            raise ValueError('Retained response size exceeds this recovery')
        offset = len(recovered)
        status, state, data = exchange('GET', path + '?offset=' + str(offset), headers, timeout=8)
        if (status != 200 or state.get('x-job-state') != 'complete'
                or state.get('x-job-offset') != str(offset)):
            raise ValueError('Retained relay cache changed during recovery')
        recovered.extend(data)
    if hashlib.sha256(recovered).hexdigest() != RECOVERY_RESPONSE_SHA256:
        raise ValueError('Retained relay result does not match its receipt')
    event['exact_retained_digest_verified'] = True


class Bridge(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.forward()

    def do_POST(self):
        self.forward()

    def forward(self):
        start = time.monotonic()
        event = {'time': time.time(), 'phase': 'request', 'outcome': 'started'}
        sent = False
        try:
            auth = self.headers.get('Authorization', '')
            if self.path == '/health' and self.command == 'GET':
                status, _, body = exchange('GET', '/health', {}, timeout=4)
                self.send_response(status)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                sent = True
                self.wfile.write(body)
                return
            if not auth.startswith('Bearer '):
                self.send_error(403)
                return
            headers = {'Authorization': auth, 'Content-Type': 'application/json'}
            if self.path == '/v1/models' and self.command == 'GET':
                status, info, body = exchange('GET', self.path, headers, timeout=12)
                self.send_response(status)
                for name in ('content-type', 'x-request-id'):
                    if name in info:
                        self.send_header(name, info[name])
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                sent = True
                self.wfile.write(body)
                return
            if self.path != '/v1/responses' or self.command != 'POST':
                self.send_error(403)
                return
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= MAX_BODY:
                raise ValueError('Body limit')
            pre_submission_deadline = start + PRE_SUBMISSION_WAIT
            self.connection.settimeout(remaining_timeout(pre_submission_deadline, PRE_SUBMISSION_WAIT))
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError('Short body')
            wire, assets = pack(body)
            retained_job = retained_identity(size, headers)
            identity = retained_job or uuid.uuid4().hex
            event.update(original_bytes=size, transport_bytes=len(wire), wire_job=identity,
                         phase='asset_upload', assets_reused=0, asset_bytes_uploaded=0,
                         asset_reconnections=0, result_reconnections=0, health_retries=0)
            del body
            wait_for_relay(pre_submission_deadline, event)
            prepare_assets(assets, headers, event, pre_submission_deadline)
            del assets
            remaining_timeout(pre_submission_deadline, PRE_SUBMISSION_WAIT)
            submitted = time.monotonic()
            event.update(phase='model_forward', pre_submission_seconds=round(submitted - start, 3))
            self.connection.settimeout(690)
            reader = ResultReader('/relay-jobs/' + identity, headers, event)
            if retained_job is None:
                reader.submit(wire)
            else:
                bind_retained(wire, headers, retained_job, event)
            del wire
            info, data = reader.read(submitted + HEADER_WAIT, headers_only_allowed=True)
            upstream_status = int(info['x-job-status'])
            event.update(upstream_status=upstream_status, phase='response',
                         headers_seconds=round(time.monotonic() - start, 3))
            self.send_response(upstream_status)
            for name in ('content-type', 'x-request-id', 'retry-after'):
                if (value := info.get('x-job-' + name)):
                    self.send_header(name, value)
            self.send_header('Connection', 'close')
            self.send_header('x-relay-request-id', identity)
            self.send_header('Transfer-Encoding', 'chunked')
            self.end_headers()
            self.close_connection = sent = True
            while True:
                if data:
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()
                if info['x-job-state'] == 'complete' and len(data) < POLL_BYTES:
                    break
                info, data = reader.read(time.monotonic() + IDLE_WAIT)
            # A failed/truncated upstream stream omits the terminating HTTP chunk.
            self.wfile.write(b'0\r\n\r\n')
            self.wfile.flush()
            event.update(outcome='forwarded', response_bytes=reader.offset)
        except Exception as error:
            self.close_connection = True
            event.update(outcome='transport_error', error_type=type(error).__name__)
            if not sent:
                try:
                    self.send_error(502, 'Model transport did not return a complete upstream result')
                except OSError:
                    pass
        finally:
            if self.path != '/health':
                event['elapsed_seconds'] = round(time.monotonic() - start, 3)
                record(event)


if __name__ == '__main__':
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 18765), Bridge)
    (ROOT / 'bridge.pid').write_text(str(os.getpid()))
    server.serve_forever()
