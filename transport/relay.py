import http.server, urllib.request, urllib.error, socket, threading, subprocess, time, os, json, uuid, re
from pathlib import Path
ROOT=Path(__file__).parent
PORT=28765
KEY=Path(os.environ.get("BIOALGO_RELAY_SSH_KEY", Path.home()/".ssh/bioalgo_relay_ed25519"))
from media_transport import AssetCache, CHUNK, MAX_BODY, unpack
from relay_jobs import ResponseJobs, handle_job
CACHE=AssetCache()
LOG_LOCK=threading.Lock()
def safe_header(value):
    return value if isinstance(value,str) and re.fullmatch(r'[A-Za-z0-9._:/ -]{1,200}',value) else None
def record_event(event):
    # Metadata only: never persist credentials, prompts, bodies or exception text.
    with LOG_LOCK:
        path=ROOT/'requests.jsonl'
        if path.exists() and path.stat().st_size>5*1024*1024:
            os.replace(path,ROOT/'requests.previous.jsonl')
        with path.open('a',encoding='utf-8') as f:
            f.write(json.dumps(event,sort_keys=True)+'\n')
JOBS = ResponseJobs(record_event)

def decode_job(wire, auth):
    return unpack(wire, lambda sha: CACHE.get(auth, sha))

class Relay(http.server.BaseHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    def log_message(self,*args): pass
    def do_GET(self): self.forward()
    def do_POST(self): self.forward()
    def do_PUT(self): self.forward()
    def asset(self):
        auth=self.headers.get('Authorization','')
        sha=self.path.removeprefix('/relay-assets/')
        try:
            if self.command=='GET':
                data=json.dumps({'complete':CACHE.status(auth,sha)}).encode()
            elif self.command=='PUT':
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=CHUNK:raise ValueError('Chunk length')
                self.connection.settimeout(90)
                chunk=self.rfile.read(length)
                if len(chunk)!=length:raise ValueError('Short chunk')
                done=CACHE.put(auth,sha,int(self.headers['X-Asset-Offset']),int(self.headers['X-Asset-Total']),chunk)
                data=json.dumps({'complete':done}).encode()
            else:raise ValueError('Method')
            self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        except Exception:
            self.close_connection=True;self.send_error(409,'Asset transfer rejected')
    def upstream_failure(self, request_id):
        self.close_connection = True
        data = b'{"error":{"type":"relay_transport_error","code":"upstream_completion_unknown","message":"Official API transport ended before response headers"}}'
        self.send_response(502)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.send_header("x-relay-request-id", request_id)
        self.end_headers()
        self.wfile.write(data)

    def forward(self):
        if handle_job(self, JOBS, decode_job, MAX_BODY):
            return
        if self.path.startswith("/relay-assets/"):
            self.asset();return
        if self.path=="/health":
            data=b'{"service":"openai-local-relay","upstream":"api.openai.com","job_wire":1}'
            self.send_response(200);self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data);return
        if self.path not in ("/v1/responses","/v1/models","/relay-responses") or not self.headers.get("Authorization","").startswith("Bearer "):
            self.send_error(403);return
        started=time.monotonic();headers_sent=False
        event={'id':uuid.uuid4().hex,'started_unix':time.time(),'method':self.command,'path':self.path,
               'upstream_status':None,'body_bytes_forwarded':0,'outcome':'started','phase':'reading_request'}
        try:
            length=int(self.headers.get("Content-Length","0"))
            if length<0 or length>32*1024*1024: self.send_error(413);return
            self.connection.settimeout(600)
            data=self.rfile.read(length) if self.command=="POST" else None
            if data is not None and len(data)!=length:raise ValueError('Short request')
            event['transport_request_bytes']=len(data or b'')
            if self.path=='/relay-responses':
                event['phase']='restoring_assets'
                try:data=unpack(data,lambda sha:CACHE.get(self.headers['Authorization'],sha))
                except (ValueError,KeyError,TypeError):
                    event['outcome']='asset_rejected';self.send_error(409,'Asset restoration rejected');return
            event['original_request_bytes']=len(data or b'')
            event['phase']='upstream_request'
            target='/v1/responses' if self.path=='/relay-responses' else self.path
            req=urllib.request.Request("https://api.openai.com"+target,data=data,method=self.command,headers={"Authorization":self.headers["Authorization"],"Content-Type":"application/json"})
            try: upstream=urllib.request.urlopen(req,timeout=600)
            except urllib.error.HTTPError as e: upstream=e
            with upstream:
                event['upstream_status']=upstream.status
                event['phase']='upstream_response'
                event['upstream_headers']={name:value for name in ('x-request-id','cf-ray','server','retry-after')
                    if (value:=safe_header(upstream.headers.get(name))) is not None}
                self.send_response(upstream.status)
                self.send_header("Content-Type",upstream.headers.get("Content-Type","application/json"))
                self.send_header("Connection","close")
                for name in ["x-request-id","retry-after"]:
                    if upstream.headers.get(name): self.send_header(name,upstream.headers[name])
                self.send_header('x-relay-request-id',event['id'])
                self.end_headers();headers_sent=True;self.close_connection=True
                while True:
                    chunk=upstream.read1(65536)
                    if not chunk:break
                    self.wfile.write(chunk);self.wfile.flush();event['body_bytes_forwarded']+=len(chunk)
                event['outcome']='forwarded' if upstream.status<400 else 'upstream_http_error'
        except Exception as exc:
            self.close_connection = True
            upstream_preheader = not headers_sent and event['phase'] == 'upstream_request'
            downstream_lost = isinstance(exc, (BrokenPipeError, ConnectionResetError)) and not upstream_preheader
            event.update(outcome='connection_lost' if downstream_lost else 'relay_transport_error',
                         error_type=type(exc).__name__)
            try:
                if upstream_preheader:
                    self.upstream_failure(event['id'])
                elif not downstream_lost and not headers_sent and event['phase'] != 'upstream_response':
                    self.send_error(502, "Official API connection failed")
            except OSError:
                pass
        finally:
            event['elapsed_seconds']=round(time.monotonic()-started,3)
            try:record_event(event)
            except OSError:pass
def tunnel():
    guard="bash /opt/bioalgo/runtime/python.sh -I -B /opt/bioalgo/transport/relay_session_guard.py --port 18766"
    target = os.environ.get("BIOALGO_SSH_TARGET", "bioalgo-server")
    cmd = ["ssh.exe", "-C", "-T", "-i", str(KEY), "-o", "IdentitiesOnly=yes",
           "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
           "-o", "ServerAliveCountMax=3", "-o", "ConnectTimeout=15",
           "-R", f"127.0.0.1:18766:127.0.0.1:{PORT}", target, guard]
    while True:
        with (ROOT/"tunnel.log").open("ab") as log:
            p=subprocess.Popen(cmd,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            (ROOT/"tunnel.pid").write_text(str(p.pid));p.wait()
        time.sleep(10)
if __name__=="__main__":
    server=http.server.ThreadingHTTPServer(("127.0.0.1",PORT),Relay)
    (ROOT/"relay.pid").write_text(str(os.getpid()))
    threading.Thread(target=tunnel,daemon=True).start()
    server.serve_forever()
