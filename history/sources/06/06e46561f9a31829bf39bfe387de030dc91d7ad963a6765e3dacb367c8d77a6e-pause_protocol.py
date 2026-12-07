"""Versioned sticky pause intent; no network, process creation, or model calls."""
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl, hashlib, json, os, re, stat, tempfile, uuid

UUID = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$')
OPAQUE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$')
MAX_JSON = 2 * 1024 * 1024

class PauseProtocolError(ValueError):
    def __init__(self, code, message):
        self.code=code
        super().__init__(message)

def require(condition, code, message):
    if not condition: raise PauseProtocolError(code,message)

def utc():return datetime.now(timezone.utc).isoformat()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def _safe(path):
    path=Path(path)
    require(path.is_absolute(),'unsafe_path','Pause path must be absolute')
    at=Path(path.anchor)
    for part in path.parts[1:]:
        at/=part
        require(not at.is_symlink(),'unsafe_path','Indirect pause paths are forbidden')
    return path

def read_json(path):
    path=_safe(path)
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as stream:
        before=os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode) and before.st_uid==os.getuid() and before.st_size<=MAX_JSON,
                'unsafe_file','Invalid pause record owner/type/size')
        raw=stream.read(MAX_JSON+1);after=os.fstat(stream.fileno())
    require(len(raw)<=MAX_JSON and (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns),
            'unstable_record','Pause record changed while reading')
    try:value=json.loads(raw)
    except (ValueError,UnicodeError) as exc:raise PauseProtocolError('invalid_pause_record','Malformed pause JSON') from exc
    require(type(value) is dict,'invalid_pause_record','Pause record must be an object')
    return value

def write_json(path,value):
    path=_safe(path);_safe(path.parent)
    raw=json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()+b'\n'
    require(len(raw)<=MAX_JSON,'pause_record_limit','Pause record exceeds its bound')
    fd,temp=tempfile.mkstemp(prefix='.pause-',dir=path.parent)
    try:
        os.fchmod(fd,0o600)
        with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        os.replace(temp,path)
        directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:os.fsync(directory)
        finally:os.close(directory)
    finally:
        if os.path.exists(temp):os.unlink(temp)

def state_for(folder):
    folder=_safe(folder)
    require(folder.parent.name=='invocations' and UUID.fullmatch(folder.name),'invalid_invocation','Invalid invocation directory')
    return folder.parent.parent

@contextmanager
def locked(folder, inherited_fd=None):
    state=state_for(folder);lock=_safe(state/'control.lock')
    borrowed=inherited_fd is not None
    fd=inherited_fd if borrowed else os.open(lock,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        observed=os.fstat(fd);target=lock.stat()
        require(stat.S_ISREG(observed.st_mode) and observed.st_uid==os.getuid()
                and (observed.st_dev,observed.st_ino)==(target.st_dev,target.st_ino),
                'invalid_control_lock','Inherited control lock does not match this state')
        # A borrowed fd has the same open-file description as the controller's
        # held lock. Never unlock it here; the controller owns its lifetime.
        if borrowed:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        else:fcntl.flock(fd,fcntl.LOCK_EX)
        yield fd
    finally:
        if not borrowed:os.close(fd)

def initial_desired(invocation_id,request_id):
    require(bool(UUID.fullmatch(invocation_id)) and bool(UUID.fullmatch(request_id)), 'invalid_request','Expected UUID v4 identities')
    return {'schema_version':2,'invocation_id':invocation_id,'mode':'run','request_id':request_id,
            'pause_revision':0,'pause_episode_id':None,'last_pause_episode_id':None,
            'holds':{},'resume_policy':'manual','resume_authorization':None,'applied_requests':{},'updated_at':utc()}

def validate_desired(value,invocation_id):
    require(value.get('schema_version')==2 and value.get('invocation_id')==invocation_id,
            'pause_protocol_required','This invocation is not managed by pause protocol v2')
    require(type(value.get('pause_revision')) is int and value['pause_revision']>=0
            and value.get('mode') in ('run','pause','discard') and value.get('resume_policy')=='manual'
            and type(value.get('holds')) is dict and type(value.get('applied_requests')) is dict,
            'invalid_pause_record','Malformed pause state')
    require(set(value['holds'])<={'manual','relay'},'invalid_pause_record','Unknown pause hold source')
    for kind,hold in value['holds'].items():
        require(type(hold) is dict and type(hold.get('generation')) is int and hold['generation']>=1
                and isinstance(hold.get('hold_id'),str) and UUID.fullmatch(hold['hold_id'])
                and isinstance(hold.get('request_id'),str) and UUID.fullmatch(hold['request_id'])
                and hold.get('reason') in ('manual','relay_unavailable') and type(hold.get('context')) is dict,
                'invalid_pause_record','Malformed pause hold')
    if value['mode']=='pause':
        require(bool(value['holds']) and isinstance(value.get('pause_episode_id'),str)
                and UUID.fullmatch(value['pause_episode_id']), 'invalid_pause_record','Paused state has no valid episode/hold')
    if value['mode']=='run':
        require(not value['holds'] and value.get('pause_episode_id') is None,'invalid_pause_record','Run cannot coexist with pause holds')
    return value

def read_desired(folder):
    folder=Path(folder);state_for(folder)
    return validate_desired(read_json(folder/'desired.json'),folder.name)

def _request(request_id):require(isinstance(request_id,str) and UUID.fullmatch(request_id),'invalid_request','Expected UUID v4 control request')

def _replay(value,request_id,payload):
    prior=value['applied_requests'].get(request_id)
    if prior is None:return False
    require(prior.get('sha256')==digest(payload),'request_conflict','Control request identity was reused for different input')
    return True

def _applied(value,request_id,payload):
    require(len(value['applied_requests'])<4096,'pause_record_limit','Pause command history is full')
    value['applied_requests'][request_id]={'sha256':digest(payload),'pause_revision':value['pause_revision']}
    value['request_id']=request_id;value['updated_at']=utc()

def _context(context):
    require(type(context) is dict,'invalid_context','Pause context must be an object')
    allowed={'lane','category','external_request_id','request_id','completion','event_id','source'}
    require(set(context)<=allowed,'invalid_context','Unrecognized pause context field')
    output={}
    for key,value in context.items():
        require(isinstance(value,str) and len(value)<=200 and bool(OPAQUE.fullmatch(value)),
                'invalid_context','Pause context contains invalid or unbounded text')
        output['external_request_id' if key=='request_id' else key]=value
    require(output.get('lane') in (None,'parent','denovo'),'invalid_context','Unknown lane')
    require(output.get('completion') in (None,'unknown','received','not_sent'),'invalid_context','Invalid completion category')
    return output

def add_hold(folder,kind,request_id,context=None,inherited_fd=None):
    folder=Path(folder);_request(request_id)
    require(kind in ('manual','relay'),'invalid_hold','Unknown hold kind')
    context=_context(context or {})
    payload={'action':'add_hold','kind':kind,'context':context}
    with locked(folder,inherited_fd):
        value=read_desired(folder)
        if _replay(value,request_id,payload):return value
        require(value['mode']!='discard','not_resumable','Discarded invocation cannot receive pause holds')
        old=value['holds'].get(kind)
        if not value['holds']:value['pause_episode_id']=str(uuid.uuid4())
        value['holds'][kind]={'hold_id':str(uuid.uuid4()),'generation':old['generation']+1 if old else 1,
            'request_id':request_id,'reason':'manual' if kind=='manual' else 'relay_unavailable',
            'created_at':utc(),'context':context}
        value['mode']='pause';value['pause_revision']+=1;value['resume_authorization']=None
        _applied(value,request_id,payload);write_json(folder/'desired.json',value)
        return value

def register_relay_hold(folder,lane,context):
    """Root PauseGate entry. Persistent only; no probing, retry, or resume."""
    require(lane in ('parent','denovo'),'invalid_context','Unknown lane')
    context=_context(context);context['lane']=lane
    # The same failure identity must be idempotent across handler re-entry.
    key=context.get('external_request_id') or context.get('event_id')
    request_id=str(uuid.UUID(hex=hashlib.sha256((str(Path(folder))+lane+str(key)+digest(context)).encode()).hexdigest()[:32],version=4)) if key else str(uuid.uuid4())
    return add_hold(folder,'relay',request_id,context)

def register_generation_hold(folder,lane,context):
    """Generation timeout uses a manual hold; relay health cannot resume it."""
    require(lane in ('parent','denovo'),'invalid_context','Unknown lane')
    context=_context(context);context['lane']=lane;context['source']='generation_timeout'
    key=context.get('external_request_id') or context.get('event_id')
    require(bool(key),'invalid_context','Generation timeout needs a durable failure identity')
    request_id=str(uuid.UUID(hex=hashlib.sha256(
        ('generation_timeout'+str(Path(folder))+lane+str(key)+digest(context)).encode()).hexdigest()[:32],version=4))
    return add_hold(folder,'manual',request_id,context)


def register_quota_hold(folder,lane,context):
    """Sticky manual hold: no automatic polling, billing probe or retry."""
    require(lane in ('parent','denovo'),'invalid_context','Unknown lane')
    context=_context(context);context['lane']=lane;context['source']='quota_exhausted'
    key=context.get('external_request_id')
    require(bool(key),'invalid_context','Quota pause needs a durable failure identity')
    request_id=str(uuid.UUID(hex=hashlib.sha256(
        ('quota_exhausted'+str(Path(folder))+lane+str(key)+digest(context)).encode()).hexdigest()[:32],version=4))
    return add_hold(folder,'manual',request_id,context)


def manual_resume(folder,request,unknown_requests,blockers=None,inherited_fd=None):
    folder=Path(folder);request_id=request.get('request_id');_request(request_id)
    with locked(folder,inherited_fd):
        value=read_desired(folder)
        payload={'action':'resume','expected_pause_revision':request.get('expected_pause_revision'),
            'expected_pause_episode_id':request.get('expected_pause_episode_id'),
            'ack_unknown_request_ids':request.get('ack_unknown_request_ids',[])}
        if _replay(value,request_id,payload):return value
        require(value['mode']=='pause','not_resumable','Invocation is not paused')
        require(type(payload['expected_pause_revision']) is int and isinstance(payload['expected_pause_episode_id'],str),
                'pause_revision_required','Continue requires the observed pause revision and episode')
        require(payload['expected_pause_revision']==value['pause_revision']
                and payload['expected_pause_episode_id']==value['pause_episode_id'],
                'pause_revision_conflict','Pause changed; refresh and explicitly continue again')
        require(not blockers,'resume_blocked','Fresh resume admission found unresolved work or identity evidence')
        ack=payload['ack_unknown_request_ids']
        require(type(ack) is list and all(isinstance(x,str) and OPAQUE.fullmatch(x) for x in ack)
                and len(ack)==len(set(ack)),'invalid_unknown_ack','Unknown confirmations must be unique request IDs')
        unknown_ids=[x['request_id'] for x in unknown_requests]
        require(len(unknown_ids)==len(set(unknown_ids)),'invalid_ledger','Ambiguous request identities across lanes')
        require(set(ack)==set(unknown_ids),'unknown_confirmation_required','Confirm exactly the current unknown request IDs')
        old_revision=value['pause_revision'];episode=value['pause_episode_id']
        authorization={'pause_episode_id':episode,'expected_pause_revision':old_revision,'resumed_revision':old_revision+1,
            'ack_unknown_request_ids':sorted(ack),'request_id':request_id}
        receipt={'kind':'explicit_user_acceptance_not_completion_proof','invocation_id':folder.name,
            'authorization':authorization,'unknown_requests':unknown_requests,'created_at':utc(),
            'original_ledger_modified':False,'request_budget_refunded':False}
        receipts=folder/'unknown-acknowledgements';receipts.mkdir(mode=0o700,exist_ok=True)
        record=receipts/(request_id+'.json')
        if record.exists():
            previous=read_json(record)
            require(previous.get('authorization')==authorization and previous.get('unknown_requests')==unknown_requests,
                    'request_conflict','Resume acknowledgement identity changed')
        else:write_json(record,receipt)
        value['holds']={};value['mode']='run';value['pause_revision']+=1
        value['last_pause_episode_id']=episode;value['pause_episode_id']=None;value['resume_authorization']=authorization
        _applied(value,request_id,payload);write_json(folder/'desired.json',value)
        return value

def discard(folder,request_id,inherited_fd=None):
    _request(request_id)
    with locked(folder,inherited_fd):
        value=read_desired(folder);payload={'action':'discard'}
        if _replay(value,request_id,payload):return value
        value['mode']='discard';value['pause_revision']+=1;value['resume_authorization']=None
        _applied(value,request_id,payload);write_json(Path(folder)/'desired.json',value);return value

def public(value):
    return {'protocol_version':2,**{k:value[k] for k in ['mode','pause_revision','pause_episode_id','holds','resume_policy']}}

def strict_ledger_status(run_paths):
    pending=[];unknown=[];errors=[];hashes={};presence={};seen_global={}
    for run in map(Path,run_paths):
        path=_safe(run/'model_requests.jsonl');run_id=run.name;presence[run_id]=path.exists()
        if not path.exists():continue
        try:
            fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
            with os.fdopen(fd,'rb') as stream:
                before=os.fstat(stream.fileno())
                require(stat.S_ISREG(before.st_mode) and before.st_uid==os.getuid() and before.st_size<=64*1024*1024,
                        'invalid_ledger','Invalid ledger owner/type/size')
                raw=stream.read(64*1024*1024+1);after=os.fstat(stream.fileno())
            require((before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns),
                    'ledger_unstable','Ledger changed during reading')
            hashes[run_id]=hashlib.sha256(raw).hexdigest()
            require(not raw or raw.endswith(b'\n'),'invalid_ledger','Truncated ledger tail')
            starts={};ends={}
            for number,line in enumerate(raw.splitlines(),1):
                require(bool(line.strip()),'invalid_ledger','Blank ledger record')
                row=json.loads(line);require(type(row) is dict,'invalid_ledger','Ledger entry is not an object')
                event=row.get('event')
                if event not in ('request_start','request_end'):continue
                ident=row.get('request_id')
                require(isinstance(ident,str) and OPAQUE.fullmatch(ident),'invalid_ledger','Invalid request ID')
                if event=='request_start':
                    require(ident not in starts and ident not in ends,'invalid_ledger','Duplicate or reordered request start')
                    starts[ident]=row
                    require(ident not in seen_global,'invalid_ledger','Request ID occurs in multiple ledgers')
                    seen_global[ident]=run_id
                else:
                    require(ident in starts and ident not in ends,'invalid_ledger','Missing start or duplicate request end')
                    require(row.get('completion') in ('received','not_sent','unknown'),'invalid_ledger','Missing completion classification')
                    ends[ident]=(row,hashlib.sha256(line).hexdigest())
            pending.extend({'run_id':run_id,'request_id':i} for i in starts if i not in ends)
            unknown.extend({'run_id':run_id,'request_id':i,'completion':'unknown','end_record_sha256':entry[1]}
                           for i,entry in ends.items() if entry[0]['completion']=='unknown')
        except (OSError,ValueError,TypeError,UnicodeError) as exc:
            errors.append({'run_id':run_id,'code':getattr(exc,'code','invalid_ledger')})
    return {'pending_external_calls':pending,'unknown_external_calls':unknown,'ledger_errors':errors,
            'ledger_sha256':hashes,'ledger_presence':presence}
