"""Route installed Studio versions without upgrading an already paused process."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,re,stat,subprocess,sys,fcntl,tempfile,time
from contextlib import contextmanager

ROOT=Path('/opt/bioalgo')
CONFIG=ROOT/'runtime/studio-control-config.json'
UUID=re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$')
MAX_BYTES=2*1024*1024

def utc():return datetime.now(timezone.utc).isoformat()
def reject(action,code,message):
    return {'schema_version':1,'action':action,'status':'rejected','observed_at':utc(),'error':{'code':code,'message':message}}

def checked_path(path):
    path=Path(path)
    if not path.is_absolute() or path!=path.resolve() or not path.is_relative_to(ROOT):raise ValueError('Unowned dispatcher path')
    cursor=Path(path.anchor)
    for part in path.parts[1:]:
        cursor/=part
        if cursor.is_symlink():raise ValueError('Indirect dispatcher path')
    return path

def unique_registry_fields(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Duplicate registry field')
        result[key]=value
    return result

def load_config():
    path=checked_path(CONFIG);info=path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_size>64*1024:raise ValueError('Invalid dispatcher registry')
    value=json.loads(path.read_text(),object_pairs_hook=unique_registry_fields)
    releases=value.get('releases',{});active=value.get('active_release')
    if value.get('schema_version')==1:
        if active!='relay_pause' or set(releases)!={'legacy','relay_pause'}:raise ValueError('Invalid legacy release registry')
    elif value.get('schema_version')==2:
        if (not isinstance(releases,dict) or len(releases)<2 or 'legacy' not in releases
                or active not in releases or active=='legacy'
                or any(not re.fullmatch(r'[a-z][a-z0-9_]{0,47}',label) for label in releases)):
            raise ValueError('Invalid versioned release registry')
    else:raise ValueError('Invalid release registry version')
    # The existing owned regular-file byte bound limits registry input size.
    # Do not discard retained versions or reject valid histories at an unrelated count.
    roots=[entry.get('state_root') for entry in releases.values()]
    if len(set(roots))!=len(roots):raise ValueError('Release state roots must be unique')
    checked_path(value['dispatch_state'])
    for label,entry in value['releases'].items():
        if set(entry)!={'controller','controller_sha256','state_root'}:raise ValueError('Invalid release entry')
        controller=checked_path(entry['controller']);checked_path(entry['state_root'])
        if hashlib.sha256(controller.read_bytes()).hexdigest()!=entry['controller_sha256']:raise ValueError('Controller source binding differs')
    return value

class Dispatcher:
    def __init__(self,config,caller=None):self.config=config;self.caller=caller or self._call
    def _call(self,label,request):
        entry=self.config['releases'][label]
        # One call only. A timeout can hide a completed mutation; never replay.
        try:
            response=subprocess.run(['bash',str(ROOT/'runtime/python.sh'),'-I','-B',entry['controller']],
                input=json.dumps(request,ensure_ascii=False),text=True,capture_output=True,timeout=120 if request.get('action')=='start' else 35,check=False)
            if response.returncode or len(response.stdout)>MAX_BYTES:raise ValueError('Incomplete controller reply')
            result=json.loads(response.stdout)
            if result.get('ok') is not True or not isinstance(result.get('result'),dict):raise ValueError('Invalid controller envelope')
            return result['result']
        except (OSError,ValueError,subprocess.TimeoutExpired):
            return {'schema_version':1,'action':request.get('action'),'status':'unknown','request_id':request.get('request_id'),
                    'error':{'code':'controller_reply_unknown','message':'Control outcome is unverified. Query this request ID; do not replay it.'}}
    def _owners(self,subdir,key):
        return [name for name,entry in self.config['releases'].items() if (Path(entry['state_root'])/subdir/key).exists()]
    def _claim_path(self,request_id):
        return Path(self.config['dispatch_state'])/(hashlib.sha256(request_id.encode()).hexdigest()+'.json')
    @contextmanager
    def serialized(self):
        state=Path(self.config['dispatch_state'])
        fd=os.open(state/'dispatch.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
        try:
            if os.fstat(fd).st_uid!=os.getuid():raise ValueError('Dispatcher lock owner differs')
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('dispatcher_busy') from None
            yield
        finally:os.close(fd)
    def _claimed_call(self,label,request):
        path=self._claim_path(request['request_id'])
        digest=hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        claim={'schema_version':1,'request_id':request['request_id'],'request_sha256':digest,'release':label,'action':request['action']}
        if path.exists():
            prior=json.loads(path.read_text())
            if prior!=claim:return reject(request['action'],'request_conflict','This request ID is already bound to different input.')
        else:
            fd,temp=tempfile.mkstemp(prefix='.claim-',dir=path.parent)
            try:
                os.fchmod(fd,0o600)
                with os.fdopen(fd,'w') as f:json.dump(claim,f,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
                os.replace(temp,path)
                directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(directory)
                finally:os.close(directory)
            finally:
                if os.path.exists(temp):os.unlink(temp)
        return self.caller(label,request)
    def _request_owner(self,request_id):
        key=hashlib.sha256(request_id.encode()).hexdigest()+'.json'
        owners=self._owners('requests',key)+self._owners('tombstones',key)
        claim=self._claim_path(request_id)
        if claim.exists():
            value=json.loads(claim.read_text());label=value.get('release')
            if value.get('request_id')!=request_id or label not in self.config['releases']:raise ValueError('Invalid dispatcher command claim')
            owners.append(label)
        return sorted(set(owners))
    def status(self):
        responses={}
        for name in self.config['releases']:
            reply=self.caller(name,{'action':'status'})
            if reply.get('status')=='rejected' and reply.get('error',{}).get('code')=='controller_busy':
                time.sleep(.2)
                reply=self.caller(name,{'action':'status'})
            responses[name]=reply
        active=responses[self.config['active_release']];base={k:v for k,v in active.items() if k not in ('invocations','external_active','error','observation_warning')}
        base.update(schema_version=1,action='status',status='succeeded',observed_at=utc(),invocations=[],external_active=[],runtime_releases=[])
        warnings=[]
        for name,result in responses.items():
            verified=result.get('status')=='succeeded' and not result.get('observation_warning')
            base['runtime_releases'].append({'id':name,'verified':verified,'relay_pause_supported':name!='legacy'})
            if not verified:warnings.append(name)
            for row in result.get('invocations',[]):
                value={**row,'runtime_release':name,'relay_pause_supported':name!='legacy'}
                if not verified:value.update(can_stop=False,can_resume=False,can_reset=False)
                base['invocations'].append(value)
            base['external_active'].extend(result.get('external_active',[]))
        ids=[r.get('invocation_id') for r in base['invocations']]
        if len(ids)!=len(set(ids)):return reject('status','ambiguous_invocation','Invocation identity occurs in multiple installed versions.')
        base['invocations'].sort(key=lambda r:r.get('created_at',''),reverse=True)
        caps=dict(active.get('capabilities') or {})
        for action in ('stop','resume','reset'):
            caps[action]=any(v.get('capabilities',{}).get(action) is True for v in responses.values())
        caps['start']=bool(caps.get('start')) and not warnings
        base['capabilities']=caps
        if warnings:base['observation_warning']='Unable to verify installed version(s): '+', '.join(warnings)
        return base
    def handle(self,request):
        if isinstance(request,dict) and request.get('action') in ('start','stop','resume','reset'):
            try:
                with self.serialized():return self._handle(request)
            except RuntimeError as exc:
                if str(exc)=='dispatcher_busy':return reject(request.get('action'),'dispatcher_busy','Another control request is in progress. Query its result before sending another.')
                raise
        return self._handle(request)
    def _handle(self,request):
        if not isinstance(request,dict):return reject(None,'invalid_request','Control request must be an object.')
        action=request.get('action')
        if action=='status':
            if set(request)!={'action'}:return reject(action,'invalid_request','Unexpected status fields.')
            return self.status()
        if action=='model_catalog':return self.caller(self.config['active_release'],request)
        if action not in ('start','stop','resume','reset','command_status'):
            return reject(action,'invalid_request','Unsupported control action.')
        request_id=request.get('request_id')
        if not isinstance(request_id,str) or not UUID.fullmatch(request_id):return reject(action,'invalid_request','Invalid command identity.')
        prior=self._request_owner(request_id)
        if len(prior)>1:return reject(action,'ambiguous_request','Command identity occurs in multiple installed versions.')
        if action=='command_status':return self.caller(prior[0] if prior else self.config['active_release'],request)
        if prior:
            # A reused command ID always returns to its original controller,
            # whose immutable request hash rejects conflicting payloads.
            return self._claimed_call(prior[0],request)
        if action=='start':
            observation=self.status()
            if observation.get('status')!='succeeded' or observation.get('observation_warning'):
                return reject(action,'state_unverified','Installed runtime status must be verified before starting.')
            if any(row.get('state') not in ('completed','failed') for row in observation['invocations']):
                return reject(action,'invocation_exists','Finish the existing invocation before starting another.')
            return self._claimed_call(self.config['active_release'],request)
        invocation_id=request.get('invocation_id')
        if not isinstance(invocation_id,str) or not UUID.fullmatch(invocation_id):return reject(action,'invalid_request','Invalid invocation identity.')
        owners=self._owners('invocations',invocation_id)
        if len(owners)!=1:return reject(action,'invocation_not_owned','Invocation is absent or ambiguous across installed versions.')
        return self._claimed_call(owners[0],request)

def main():
    raw=sys.stdin.buffer.read(32769)
    if len(raw)>32768:raise ValueError('Request too large')
    return Dispatcher(load_config()).handle(json.loads(raw))
if __name__=='__main__':
    try:print(json.dumps({'ok':True,'result':main()},ensure_ascii=False,allow_nan=False))
    except Exception:print(json.dumps({'ok':False,'error':'The versioned Studio control request could not be verified.'}))
