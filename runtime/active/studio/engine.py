"""Bounded Studio process supervisor and cooperative-stage control adapter."""
from pathlib import Path
from datetime import datetime, timezone
import os, sys, json, time, hashlib, subprocess, signal, fcntl, tempfile, re, runpy
ROOT=Path('/opt/bioalgo')
CODE=Path(__file__).resolve().parent
PATHS=json.loads((CODE/'runtime-paths.json').read_text()) if (CODE/'runtime-paths.json').exists() else {}
ROOT=Path(PATHS.get('root',str(ROOT)))
STATE=Path(PATHS.get('state_root',str(CODE/'state')))
RUNS=Path(PATHS.get('runs_root',str(ROOT/'external_runs/cna_wgd_agent')))
PROJECT=Path(PATHS.get('project_root',str(CODE/'project')))
BASE_CONFIG=Path(PATHS.get('base_config',str(ROOT/'runtime/launches/astra-research-repair-20261029/dual.yaml')))
sys.path.insert(0,str(PROJECT/'src'))
def verify_bound_sources(loader_name, bindings):
    # Control requests need source integrity, never scientific worker imports.
    # Lane processes still install/execute the exact sealed modules themselves.
    if not bindings:return None
    loader=runpy.run_path(str(CODE/loader_name))
    if not isinstance(bindings,dict) or set(bindings)!=set(loader['NAMES']):raise ValueError('Invalid bound module inventory')
    for name,row in bindings.items():
        if not isinstance(row,dict) or set(row)!={'path','sha256'}:raise ValueError('Invalid bound source record')
        path,raw=loader['_bytes'](row['path'])
        if hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('Bound control source changed')
    return {'modules':bindings}

EFFECTIVE_TRANSPORT=verify_bound_sources('transport_bootstrap.py',PATHS.get('transport_overrides'))
EFFECTIVE_WORKFLOW=verify_bound_sources('workflow_bootstrap.py',PATHS.get('workflow_sources'))

def protocol():
    return runpy.run_path(str(CODE/'pause_protocol.py'))

LOCKS=[ROOT/'runtime/releases/deployment.lock',ROOT/'runtime/launches/active-campaign.lock']
UUID_RE=re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$')

def utc():return datetime.now(timezone.utc).isoformat()
def read(p,default=None):
    try:return json.loads(p.read_text())
    except FileNotFoundError:return default
def write(p,v):
    fd,tmp=tempfile.mkstemp(prefix='.engine-',dir=p.parent)
    try:
        with os.fdopen(fd,'w') as f:json.dump(v,f,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def identity(pid):
    try:
        p=Path('/proc')/str(pid);a=(p/'stat').read_text().rsplit(')',1)[1].split()
        if a[0] in ('Z','X','x'):return None
        return {'pid':int(pid),'uid':p.stat().st_uid,'start_ticks':a[19],
            'argv_sha256':hashlib.sha256((p/'cmdline').read_bytes()).hexdigest(),'cwd':os.readlink(p/'cwd')}
    except (OSError,ValueError,IndexError):return None
def alive(expected):return bool(expected) and identity(expected['pid'])==expected
def wait_lane_identity(child):
    until=time.monotonic()+5
    while time.monotonic()<until:
        if child.poll() is not None:raise RuntimeError('Lane exited before identity registration')
        try:
            args=(Path('/proc')/str(child.pid)/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
            if args and Path(args[0].decode()).name.startswith('python') and str(CODE/'lane.py').encode() in args:
                found=identity(child.pid)
                if found:return found
        except OSError:pass
        time.sleep(.02)
    raise RuntimeError('Lane process identity unconfirmed')
def folder_for(i):
    if not isinstance(i,str) or not UUID_RE.fullmatch(i):raise ValueError('Invalid invocation identity')
    p=STATE/'invocations'/i
    if p.is_symlink() or p.resolve().parent!=(STATE/'invocations').resolve():raise ValueError('Indirect invocation')
    return p
def locks():
    fds=[]
    try:
        for p in LOCKS:
            fd=os.open(p,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
            fds.append(fd);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return fds
    except BaseException:
        for fd in fds:os.close(fd)
        raise
def model_api():
    import runpy
    return runpy.run_path(str(CODE/'model_config.py'))
def credentials(options=None):
    return model_api()['credentials'](options)
def external_active():
    active=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid!=os.getuid():continue
            args=(p/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
            text=[x.decode('utf-8','replace') for x in args]
            if 'run' in text and 'bioalgo' in text and '-m' in text:
                active.append({'pid':int(p.name),'kind':'bioalgo_campaign'})
            elif str(CODE/'lane.py') in text or str(CODE/'supervisor.py') in text or str(CODE/'engine.py') in text and '--supervise' in text:
                active.append({'pid':int(p.name),'kind':'studio_supervisor'})
        except (OSError,ValueError):pass
    return active

def pending_calls(row):
    result=protocol()['strict_ledger_status']([RUNS/run_id for run_id in row['run_ids']])
    return result['pending_external_calls'],len(result['unknown_external_calls'])

def owned_containers(row):
    result=subprocess.run(['docker','ps','-a','--filter','label=bioalgo.job-identity','--format','{{.ID}}'],text=True,capture_output=True,timeout=8)
    if result.returncode:raise RuntimeError('Docker state unavailable')
    own=[]
    prefixes=[str(RUNS/x)+'/' for x in row['run_ids']]
    for cid in result.stdout.split():
        r=subprocess.run(['docker','inspect','--type','container',cid],text=True,capture_output=True,timeout=8)
        if r.returncode:raise RuntimeError('Container inspection failed')
        c=json.loads(r.stdout)[0]
        sources=[x.get('Source','')+'/' for x in c.get('Mounts',[])]
        if any(source.startswith(prefix) for prefix in prefixes for source in sources):
            own.append({'id':c['Id'],'running':c.get('State',{}).get('Running',False)})
    return own

def verified_parent_preflight_exit(row, route, entry, lane, folder):
    if route != 'parent' or row.get('route') != 'dual':
        return False
    if (type(entry.get('exit_code')) is not int or entry['exit_code'] != 1
            or not entry.get('exited_at') or entry.get('run_id') != row['run_prefix'] + '-parent'
            or lane.get('lane') != route or lane.get('state') != 'failed'
            or lane.get('stage') != 'initializing' or lane.get('boundary_phase') != 'before'
            or lane.get('at_boundary') is not True or lane.get('model_ledger_initialized') is not False
            or lane.get('error_type') != 'LiteratureIdentityError'):
        return False
    identity_record = entry.get('identity') or {}
    pid = identity_record.get('pid')
    if (type(pid) is not int or pid <= 1 or lane.get('pid') != pid
            or Path('/proc', str(pid)).exists() or os.path.lexists(RUNS / entry['run_id'])):
        return False
    try:
        detail = read(folder / 'parent-failure-location.json', {})
        return (detail.get('error_type') == 'LiteratureIdentityError'
                and any(frame.get('file') == 'literature_catalog.py'
                        and frame.get('function') == 'freeze_literature_catalog'
                        for frame in detail.get('frames', [])))
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def observe(row):
    """A pause is resumable only with fresh identities and every expected lane."""
    folder=folder_for(row['invocation_id']);pp=protocol()
    runtime=read(folder/'runtime.json',{})
    terminal=read(folder/'terminal.json')
    supervisor=runtime.get('supervisor')
    supervisor_live=alive(supervisor)
    expected=('parent','denovo') if row['route']=='dual' else (row['route'],)
    entries=runtime.get('lanes',{})
    blockers=[];lanes={};process_ids=[]
    if supervisor:process_ids.append(supervisor)
    if set(entries)-set(expected):blockers.append('unexpected_lane')
    try:desired=pp['read_desired'](folder)
    except (OSError,ValueError,TypeError) as exc:
        desired=None;blockers.append(getattr(exc,'code','invalid_pause_record'))
    live_count=0;safe_count=0;finished_count=0
    for route in expected:
        entry=entries.get(route)
        if not entry:
            lanes[route]={'state':'starting','live':False,'stage':'initializing'}
            blockers.append('missing_lane:'+route);continue
        ident=entry.get('identity');is_live=alive(ident)
        if ident:process_ids.append(ident)
        try:value=read(folder/(route+'-state.json'),{})
        except (OSError,ValueError,TypeError):value={};blockers.append('invalid_lane_state:'+route)
        lanes[route]={**value,'live':is_live,'exit_code':entry.get('exit_code')}
        if entry.get('run_id')!=row['run_prefix']+'-'+route:
            blockers.append('lane_run_identity_mismatch:'+route)
        if not value:
            blockers.append('missing_lane_state:'+route)
        elif value.get('lane')!=route or not ident or value.get('pid')!=ident.get('pid'):
            blockers.append('lane_state_identity_mismatch:'+route)
        if is_live:
            live_count+=1
            paused=(desired and desired['mode']=='pause' and value.get('state')=='paused'
                    and value.get('at_boundary') is True and value.get('pause_safe') is True
                    and value.get('pause_episode_id')==desired['pause_episode_id']
                    and type(value.get('observed_pause_revision')) is int
                    and value['observed_pause_revision']==desired['pause_revision'])
            if paused:safe_count+=1
            else:blockers.append('lane_not_at_pause_revision:'+route)
        elif type(entry.get('exit_code')) is int and entry['exit_code']==0 and value.get('state')=='completed':
            finished_count+=1
        elif verified_parent_preflight_exit(row, route, entry, value, folder):
            finished_count+=1
        else:blockers.append('lane_exit_unverified:'+route)
    ledger=pp['strict_ledger_status']([RUNS/run_id for run_id in row['run_ids']])
    if ledger['pending_external_calls']:blockers.append('pending_external_call')
    if ledger['ledger_errors']:blockers.append('invalid_request_ledger')
    # StudioSeal initializes an empty journal before any scientific/model stage.
    # Its explicit marker distinguishes a legitimate pre-seal pause from deletion.
    hold_contexts=[hold.get('context',{}) for hold in (desired or {}).get('holds',{}).values()]
    for route,entry in entries.items():
        run_id=entry.get('run_id');lane=lanes.get(route,{})
        initialized=lane.get('model_ledger_initialized')
        path=str(RUNS/(row['run_prefix']+'-'+route)/'model_requests.jsonl')
        request_evidence=any(context.get('lane')==route and context.get('external_request_id')
                             for context in hold_contexts)
        if initialized is True:
            if lane.get('model_ledger_path')!=path:blockers.append('invalid_request_ledger_state:'+route)
            if not ledger['ledger_presence'].get(run_id):blockers.append('missing_request_ledger:'+route)
        elif initialized is False and lane.get('stage') in (None,'initializing') and not request_evidence:
            pass
        elif lane.get('pid') is not None:
            blockers.append('invalid_request_ledger_state:'+route)
        if request_evidence and not ledger['ledger_presence'].get(run_id):
            blockers.append('missing_request_ledger:'+route)
    if not supervisor_live and not terminal:blockers.append('supervisor_identity_unverified')
    fatal=any(x.startswith(('lane_exit_unverified:','lane_state_identity_mismatch:','lane_run_identity_mismatch:')) for x in blockers)
    resumable=bool(desired and desired['mode']=='pause' and supervisor_live and live_count
                   and safe_count+finished_count==len(expected) and not blockers and not terminal)
    if terminal:
        state=terminal['state'] if terminal.get('state') in ('completed','failed') else 'failed'
        resumable=False
    elif not supervisor_live:state='failed'
    elif fatal:state='failed'
    elif desired and desired['mode']=='pause':
        state='stopped' if safe_count+finished_count==len(expected) and live_count else 'stopping'
    elif desired and desired['mode']=='discard':state='stopping'
    elif not entries or any(x.startswith(('missing_lane:','missing_lane_state:')) for x in blockers):state='starting'
    elif desired and desired.get('resume_authorization') and any(
            x.get('live') and x.get('observed_resume_revision')!=desired['pause_revision'] for x in lanes.values()):
        state='resuming'
    else:state='running'
    stages={route:v.get('stage') for route,v in lanes.items()}
    rounds=[int(m.group(1)) for stage in stages.values() if (m:=re.match(r'round-(\d+)',stage or ''))]
    pause=pp['public'](desired) if desired else {'protocol_version':2,'mode':'invalid','holds':{},'resume_policy':'manual'}
    pause.update(resume_blockers=[{'code':code} for code in sorted(set(blockers))],unknown_requests=ledger['unknown_external_calls'],
                 pending_external_calls=ledger['pending_external_calls'],ledger_errors=ledger['ledger_errors'],
                 explicit_unknown_confirmation_required=bool(ledger['unknown_external_calls']),
                 automatic_resume=False)
    return {'schema_version':1,'status':'succeeded','invocation_id':row['invocation_id'],
        'state':state,'resumable':resumable,'pending_external_calls':ledger['pending_external_calls'],
        'historical_unknown_calls':len(ledger['unknown_external_calls']),
        'unknown_external_calls':ledger['unknown_external_calls'],'resume_blockers':pause['resume_blockers'],
        'pause':pause,'pause_control':pause,'pause_revision':pause.get('pause_revision'),'pause_episode_id':pause.get('pause_episode_id'),
        'process_identities':process_ids,'current_stage':stages,'round':max(rounds) if rounds else None,
        'lanes':lanes,'stop_semantics':'cooperative_checkpoint_same_process'}

def configured_lanes(config, route):
    from bioalgo.dual_campaign import lane_configurations
    from bioalgo.literature_catalog import load_literature_catalog

    config = dict(config)
    parent_catalog = config.pop('parent_literature_catalog', None)
    lanes = lane_configurations(config)
    if route in ('parent', 'dual') and parent_catalog is not None:
        if not isinstance(parent_catalog, dict) or set(parent_catalog) != {'path', 'sha256'}:
            raise ValueError('Invalid parent literature catalog binding')
        path = Path(parent_catalog['path'])
        if not path.is_absolute():
            raise ValueError('Parent literature catalog must use an absolute path')
        context, _ = load_literature_catalog(path)
        if not context['identity_verified'] or context['catalog_manifest_sha256'] != parent_catalog['sha256']:
            raise ValueError('Parent literature catalog identity or manifest hash mismatch')
        lanes['parent']['literature_catalog'] = str(path)
    return lanes


def launch(row,request):
    if row.get('model_config',{}).get('api_profile')=='openai-relay' and EFFECTIVE_TRANSPORT is None:
        raise ValueError('Relay pause transport adapter is not installed')
    folder=folder_for(row['invocation_id'])
    claim=folder/'launch-claim.json'
    with claim.open('x') as f:json.dump({'request_id':request['request_id'],'created_at':utc()},f);f.flush();os.fsync(f.fileno())
    fds=locks()
    try:
        if external_active():raise RuntimeError('Another campaign is active')
        auth=credentials(row['model_config'])
        import yaml
        config=yaml.safe_load(BASE_CONFIG.read_text())
        config['max_rounds']=row['max_rounds']
        config['model_selection']={k:auth[k] for k in ('api_profile','model','base_url')}
        if (auth['api_profile'] == 'openai-relay'
                and auth['base_url'].rstrip('/') == 'http://127.0.0.1:18765/v1'
                and config.get('engineering_limits', {}).get('mode') == 'unrestricted'):
            config['provider']['socket_timeout_seconds'] = 900
        if 'secondary_model' in auth:
            config['role_models']={'primary':auth['model'],'secondary':auth['secondary_model']}
            config['provider'].setdefault('reasoning_effort', 'max')
        if not 1<=config['max_rounds']<=5:raise ValueError('Maximum rounds must be 1..5')
        # WGD qualification panels bind the seeds declared in the base config.
        # CNA still reserves fresh per-invocation seeds retained across stop/resume.
        frozen_wgd_seeds = config.get('qualification_seeds') if config.get('wgd_assets') else None
        if config.get('wgd_assets') and (
            not isinstance(frozen_wgd_seeds, dict)
            or set(frozen_wgd_seeds) != {'parent', 'denovo'}
            or any(type(seed) is not int or seed < 0 for seed in frozen_wgd_seeds.values())
            or frozen_wgd_seeds['parent'] == frozen_wgd_seeds['denovo']
        ):
            raise ValueError('Frozen WGD requires distinct configured qualification seeds')
        config['qualification_seeds']={'parent':int.from_bytes(os.urandom(4),'big')+10000000000,'denovo':int.from_bytes(os.urandom(4),'big')+20000000000}
        lanes=configured_lanes(config, row['route'])
        if frozen_wgd_seeds is not None:
            for route, lane in lanes.items():
                lane['wgd_qualification_seed'] = frozen_wgd_seeds[route]
        chosen=('parent','denovo') if row['route']=='dual' else (row['route'],)
        for route in chosen:write(folder/(route+'.json'),lanes[route])
        write(folder/'desired.json',protocol()['initial_desired'](row['invocation_id'],request['request_id']))
        session_deadline=os.environ.get('BIOALGO_SESSION_DEADLINE_EPOCH')
        if session_deadline is not None:
            deadline_epoch=float(session_deadline)
            if not time.time()<deadline_epoch<=time.time()+86400:raise ValueError('Session deadline must be within the next 24 hours')
            write(folder/'session-deadline.json',{'epoch':deadline_epoch,'source':'explicit_user_session_deadline','scope':'all owned lanes and candidate containers'})
        env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ['KEY','TOKEN','SECRET','PASSWORD'])}
        env.update(LLM_API_KEY=auth['api_key'],LLM_MODEL=auth['model'],LLM_BASE_URL=auth['base_url'])
        env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
        command=['bash',str(ROOT/'runtime/python.sh'),'-B',str(CODE/'engine.py'),'--supervise',row['invocation_id'],*map(str,fds)]
        with (folder/'supervisor.log').open('x') as log:
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                env=env,cwd=str(PROJECT),start_new_session=True,pass_fds=tuple(fds))
        started=identity(child.pid)
        if not started:raise RuntimeError('Supervisor identity unavailable')
        write(folder/'spawn.json',{'supervisor':started,'request_id':request['request_id']})
        until=time.monotonic()+8
        while time.monotonic()<until:
            if (folder/'runtime.json').exists():break
            if child.poll() is not None:raise RuntimeError('Supervisor failed to initialize')
            time.sleep(.1)
        result=observe(row)
        if not (folder/'runtime.json').exists():raise RuntimeError('Supervisor startup unconfirmed')
        return result
    finally:
        for fd in fds:os.close(fd)

def supervise(invocation_id,fds):
    folder=folder_for(invocation_id);row=read(folder/'manifest.json')
    for fd in fds:os.fstat(fd)  # fail before lane spawn if ownership locks were not inherited
    runtime={'schema_version':1,'supervisor':identity(os.getpid()),'lanes':{},'started_at':utc()}
    write(folder/'runtime.json',runtime)
    processes={};logs={}
    try:
        chosen=('parent','denovo') if row['route']=='dual' else (row['route'],)
        for route in chosen:
            log=(folder/(route+'.log')).open('x');logs[route]=log
            command=['bash',str(ROOT/'runtime/python.sh'),'-B',str(CODE/'lane.py'),invocation_id,route]
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                cwd=str(PROJECT),start_new_session=True)
            processes[route]=child
            runtime['lanes'][route]={'identity':wait_lane_identity(child),'run_id':row['run_prefix']+'-'+route}
            write(folder/'runtime.json',runtime)
        # No automatic retry or next batch. The campaign retains its own finite limits.
        while True:
            changed=False
            for route,child in processes.items():
                code=child.poll()
                if code is not None and 'exit_code' not in runtime['lanes'][route]:
                    runtime['lanes'][route].update(exit_code=code,exited_at=utc())
                    changed=True
            if changed:write(folder/'runtime.json',runtime)
            if all(child.returncode is not None for child in processes.values()):break
            deadline_record=read(folder/'session-deadline.json',{})
            if deadline_record and time.time()>=deadline_record['epoch']:
                from bioalgo.dual_campaign import _stop_children
                stopped={}
                for route,child in processes.items():
                    ident=runtime['lanes'][route]['identity']
                    stopped[route]=_stop_children({route:child},{route:{'pid':child.pid,'process_start_ticks':ident['start_ticks'],'folder':str(RUNS/(row['run_prefix']+'-'+route))}},grace_seconds=2,terminate_seconds=2)
                write(folder/'deadline-stop.json',{'at':utc(),'deadline':deadline_record,'cleanup':stopped,'automatic_next_batch':False})
                break
            time.sleep(.2)
        cleanup={}
        from bioalgo.dual_campaign import _stop_children
        for route,child in processes.items():
            entry=runtime['lanes'][route];ident=entry['identity']
            lane={'pid':child.pid,'process_start_ticks':ident['start_ticks'],
                  'folder':str(RUNS/entry['run_id'])}
            cleanup[route]=_stop_children({route:child},{route:lane},grace_seconds=0,terminate_seconds=2)
        clean=all(x.get('status')=='confirmed' for x in cleanup.values())
        desired=read(folder/'desired.json',{})
        final='completed' if clean and all(p.returncode==0 for p in processes.values()) else 'failed'
        write(folder/'terminal.json',{'state':final,'finished_at':utc(),'exit_codes':{r:p.returncode for r,p in processes.items()},'cleanup':cleanup,'discarded':desired.get('mode')=='discard','automatic_next_batch':False})
    except BaseException as exc:
        write(folder/'supervisor-error.json',{'error_type':type(exc).__name__,'at':utc()})
        cleanup={}
        try:
            from bioalgo.dual_campaign import _stop_children
            for route,child in processes.items():
                ident=runtime.get('lanes',{}).get(route,{}).get('identity')
                if not ident:ident=identity(child.pid)
                lane={'pid':child.pid,'process_start_ticks':ident['start_ticks'] if ident else None,
                      'folder':str(RUNS/(row['run_prefix']+'-'+route))}
                cleanup[route]=_stop_children({route:child},{route:lane},grace_seconds=5,terminate_seconds=2)
        except Exception as cleanup_error:cleanup={'unresolved':type(cleanup_error).__name__}
        write(folder/'terminal.json',{'state':'failed','finished_at':utc(),'error_type':type(exc).__name__,'cleanup':cleanup})
        return 1
    finally:
        for log in logs.values():log.close()
    return 0

def main(payload):
    action=payload['action'];row=payload.get('invocation');request=payload.get('request') or {}
    if action=='model_catalog':
        return model_api()['catalog'](request.get('api_profile'))
    if action=='preflight':
        ready=True;reason=None;held=[]
        try:
            held=locks()
            selected=model_api()['public'](credentials(request.get('options')))
            if external_active():raise RuntimeError('active_campaign')
            # Docker and fixed image availability are checked without executing candidates.
            import yaml
            config=yaml.safe_load(BASE_CONFIG.read_text())
            from bioalgo.model_selection import validate_model_selection
            from types import SimpleNamespace
            validate_model_selection({**config,'model_selection':{k:selected[k] for k in ('api_profile','model','base_url')}},SimpleNamespace(**selected))
            r=subprocess.run(['docker','image','inspect',config['candidate_image']],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10)
            if r.returncode:raise RuntimeError('candidate_image_unavailable')
            if config.get('wgd_task'):
                assets=subprocess.run(['bash',str(ROOT/'runtime/python.sh'),'-I','-B',str(CODE/'check_wgd_assets.py')],capture_output=True,text=True,timeout=120)
                if assets.returncode:raise RuntimeError('frozen_wgd_assets_unavailable')
        except Exception as exc:ready=False;reason=type(exc).__name__
        finally:
            for fd in held:os.close(fd)
        return {'schema_version':1,'ready':ready,'reason':reason,'external_active':external_active(),'model_config':selected if ready else None}
    if action=='status':
        values=[]
        for p in (STATE/'invocations').glob('*/manifest.json'):
            manifest=read(p)
            values.append(observe(manifest))
        return {'schema_version':1,'external_active':external_active(),'invocations':values}
    folder=folder_for(row['invocation_id'])
    if action=='observe':return observe(row)
    if action=='start':result=launch(row,request)
    elif action in ('stop','resume'):
        pp=protocol()
        try:
            with pp['locked'](folder,payload.get('control_lock_fd')) as control_fd:
                current=observe(row)
                if action=='stop':
                    pp['require'](current['state'] in ('running','starting','stopping','stopped','resuming'),
                                  'not_running','Invocation has no resumable live execution')
                    pp['add_hold'](folder,'manual',request['request_id'],inherited_fd=control_fd)
                else:
                    pp['require'](current['resumable'],'not_resumable','Every expected lane must acknowledge this pause')
                    pp['manual_resume'](folder,request,current['unknown_external_calls'],
                                        blockers=current['resume_blockers'],inherited_fd=control_fd)
                result=observe(row)
                if action=='resume':result['state']='resuming';result['resumable']=False
        except pp['PauseProtocolError'] as exc:
            return {**observe(row),'status':'rejected','error':{'code':exc.code,'message':str(exc)}}
    elif action=='reset_prepare':
        current=observe(row)
        if current['state'] not in ('stopped','completed','failed'):raise RuntimeError('not_stopped')
        unsafe_ledger=[x for x in current['resume_blockers'] if x['code']=='invalid_request_ledger'
                       or x['code'].startswith(('missing_request_ledger:','invalid_request_ledger_state:'))]
        if current['pending_external_calls'] or unsafe_ledger:
            return {**current,'status':'rejected','error':{
                'code':'pending_external_call' if current['pending_external_calls'] else 'invalid_request_ledger',
                'message':'Request ledger must be complete and stable before reset'}}
        if owned_containers(row):raise RuntimeError('owned_containers_remain')
        # Cooperative discard only at an acknowledged stage boundary.
        if current['state']=='stopped':
            protocol()['discard'](folder,request['request_id'],inherited_fd=payload.get('control_lock_fd'))
        until=time.monotonic()+10
        while any(alive(x) for x in current['process_identities']) and time.monotonic()<until:time.sleep(.1)
        if any(alive(x) for x in current['process_identities']):raise RuntimeError('owned_processes_remain')
        result={**observe(row),'quiescent':True,'containers':owned_containers(row)}
    elif action=='command_status':
        receipt=read(folder/('command-'+request['request_id']+'.json'))
        if receipt:result=observe(row)
        elif read(folder/'launch-claim.json',{}).get('request_id')==request['request_id'] and (folder/'runtime.json').exists():result=observe(row)
        elif request['request_id'] in read(folder/'desired.json',{}).get('applied_requests',{}):result=observe(row)
        else:return {'schema_version':1,'status':'unknown'}
    else:raise ValueError('Unsupported engine action')
    if action not in ('command_status','reset_prepare'):
        write(folder/('command-'+request['request_id']+'.json'),{'action':action,'accepted_at':utc()})
    return result

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--supervise':
        sys.exit(supervise(sys.argv[2],[int(v) for v in sys.argv[3:]]))
    else:
        print(json.dumps(main(REQUEST),ensure_ascii=False,allow_nan=False))
