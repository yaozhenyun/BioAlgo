"""Studio cooperative pause adapter; runs only on the BioAlgo server.

The canonical campaign source and science gates are unchanged. This adapter is
included in every launch seal. It pauses at whole-stage or serial provider request checkpoints. A transport
pause preserves the active model role and excludes only the waiting interval.
Resume is manual and continues the same process; scientific jobs are unchanged.
"""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from datetime import datetime, timezone
import json, os, sys, time, weakref, signal, hashlib, tempfile, stat

ROOT = Path('/opt/bioalgo')
CODE=Path(__file__).resolve().parent
PATHS=json.loads((CODE/'runtime-paths.json').read_text()) if (CODE/'runtime-paths.json').exists() else {}
ROOT=Path(PATHS.get('root',str(ROOT)))
STATE=Path(PATHS.get('state_root',str(CODE/'state')))
PROJECT=Path(PATHS.get('project_root',str(CODE/'project')))
RAW_MONOTONIC = time.monotonic

def write(path, value):
    raw=json.dumps(value, ensure_ascii=False, allow_nan=False).encode()+b'\n'
    fd,tmp=tempfile.mkstemp(prefix='.state-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f: f.write(raw); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

class DiscardInvocation(BaseException):
    pass

class PauseGate:
    """Serial lane checkpoint; preserve the current stack and its finite budgets."""
    def __init__(self, folder, lane, deadlines=None, *, relay_enabled=False,
                 register_relay_hold=None, clock=None, sleeper=None, refresh_credentials=None):
        self.folder=Path(folder); self.lane=lane; self.path=self.folder/(lane+'-state.json')
        self._active_role_scopes=0
        self._provider_log_paths=[]
        self.deadlines=deadlines if deadlines is not None else weakref.WeakSet()
        self.relay_enabled=relay_enabled
        self.refresh_credentials=refresh_credentials
        self._register_relay_hold=register_relay_hold
        self.clock=clock or RAW_MONOTONIC
        self.sleep=sleeper or time.sleep
        self.value={'lane':lane,'state':'starting','stage':None,'at_boundary':True,'pid':os.getpid(),
                    'relay_pause_enabled':relay_enabled,'pause_safe':False,'model_ledger_initialized':False}
    def update(self, **values):
        self.value.update(values,updated_at=datetime.now(timezone.utc).isoformat())
        write(self.path,self.value)
    def desired(self):
        value=json.loads((self.folder/'desired.json').read_text())
        if value.get('mode') not in ('run','pause','discard'):
            raise RuntimeError('Invalid Studio desired state')
        return value
    def _resume_authorized(self, desired, episode, revision, failure):
        # Legacy fixtures without the new protocol retain stage-boundary behavior.
        if episode is None:
            return False
        auth=desired.get('resume_authorization') or {}
        if (auth.get('pause_episode_id')!=episode or
                auth.get('expected_pause_revision')!=revision or
                auth.get('resumed_revision')!=desired.get('pause_revision')):
            raise RuntimeError('Pause resume authorization does not match the observed episode')
        if (failure and failure.get('completion')=='unknown' and
                failure.get('request_id') not in auth.get('ack_unknown_request_ids',[])):
            raise RuntimeError('Unknown request completion was not acknowledged for this pause')
        return True

    def _wait(self, stage, phase, *, provider=None, failure=None):
        desired=self.desired()
        if desired['mode']=='discard':
            raise DiscardInvocation()
        self.update(stage=stage,at_boundary=True,boundary_phase=phase,boundary_deferred=False)
        resumed = False
        if desired['mode']=='pause':
            scope=provider.suspend_role_budget() if provider is not None else nullcontext()
            with scope:
                start=self.clock();episode=None;revision=None
                try:
                    while desired['mode']=='pause':
                        episode=desired.get('pause_episode_id')
                        revision=desired.get('pause_revision')
                        self.update(state='paused',pause_safe=True,pause_request_id=desired.get('request_id'),
                                    pause_episode_id=episode,observed_pause_revision=revision)
                        self.sleep(.2)
                        desired=self.desired()
                    if desired['mode']=='discard':
                        raise DiscardInvocation()
                    resumed = self._resume_authorized(desired,episode,revision,failure)
                finally:
                    duration=max(0.0,self.clock()-start)
                    for deadline in list(self.deadlines):
                        deadline.started+=duration
                    self.update(total_pause_seconds=self.value.get('total_pause_seconds',0)+duration,
                                pause_safe=False)
        self.update(state='running',at_boundary=False,boundary_deferred=False,pause_safe=False,
                    observed_resume_revision=desired.get('pause_revision'))
        return resumed

    def _transport_checkpoint(self, provider, context):
        event=context.get('event')
        failure=None
        if event=='request_failed':
            quota=context.get('is_quota_exhausted') is True
            if not self.relay_enabled and not quota:
                return
            generation=context.get('generation_pause_eligible') is True
            if not quota and not generation and not context.get('is_relay_outage'):
                return
            register=self._register_relay_hold if not generation and not quota else None
            if register is None:
                import runpy
                name='register_quota_hold' if quota else 'register_generation_hold' if generation else 'register_relay_hold'
                register=runpy.run_path(str(CODE/'pause_protocol.py'))[name]
            safe_context={key:context[key] for key in ('category','request_id','completion') if context.get(key) is not None}
            safe_context['source']='provider'
            registered=register(self.folder,self.lane,safe_context)
            # A durable request-specific receipt lets the error watcher defer to
            # the existing pause protocol without hiding unrelated errors.
            ends=[row for row in provider.records if row.get('event')=='request_end'
                  and row.get('request_id')==context.get('request_id')]
            if len(ends)!=1:
                raise RuntimeError('Managed pause lacks its unique completed request record')
            end=ends[0]
            if end.get('category')!=context.get('category') or end.get('completion')!=context.get('completion'):
                raise RuntimeError('Managed pause request identity mismatch')
            kind='manual' if quota or generation else 'relay'
            held=(registered or self.desired())
            hold=held['holds'][kind]
            reason='quota_exhausted' if quota else 'generation_timeout' if generation else 'relay_unavailable'
            provider._record({'event':'transport_pause_registered','source':'studio_pause_gate','schema_version':1,
                'request_id':context['request_id'],'lane':self.lane,'reason':reason,
                'category':context['category'],'completion':context['completion'],
                'request_end_sha256':hashlib.sha256(json.dumps(end,sort_keys=True).encode()).hexdigest(),
                'pause_episode_id':held['pause_episode_id'],'pause_revision':held['pause_revision'],
                'hold_id':hold['hold_id'],'pause_request_id':hold['request_id']})
            failure=context
        elif event!='before_physical_request':
            raise RuntimeError('Unknown provider checkpoint event')
        resumed=self._wait(self.value.get('stage'), 'transport_failure' if failure else 'before_request',
                           provider=provider, failure=failure)
        revision=self.value.get('observed_resume_revision')
        if self.refresh_credentials is not None and (
                resumed or revision != getattr(provider,'_studio_credential_revision',None)):
            self.refresh_credentials(provider)
            provider._studio_credential_revision=revision
        return resumed
    def initialize_ledger(self, run_folder):
        path=Path(run_folder)/'model_requests.jsonl'
        if not self._provider_log_paths or any(p is None or Path(p).absolute()!=path.absolute() for p in self._provider_log_paths):
            raise RuntimeError('Provider ledger does not match this owned run')
        if path.parent.is_symlink() or path.is_symlink():
            raise RuntimeError('Indirect request ledger is not allowed')
        fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
        try:os.fsync(fd)
        finally:os.close(fd)
        directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:os.fsync(directory)
        finally:os.close(directory)
        self.update(model_ledger_initialized=True,model_ledger_path=str(path))
    def wrap_provider(self, provider):
        self._provider_log_paths.append(getattr(provider,'log_path',None))
        original_role_budget=provider.role_budget
        provider._studio_credential_revision=self.desired().get('pause_revision')
        # All profiles support quota holds; relay recovery remains profile-scoped.
        if provider.transport_pause_handler is not None:
            raise RuntimeError('Provider already owns a transport pause handler')
        provider.transport_pause_handler=lambda context:self._transport_checkpoint(provider,context)
        @contextmanager
        def role_budget(*args, **kwargs):
            self.boundary(self.value.get('stage'),'before_role')
            self._active_role_scopes+=1
            try:
                with original_role_budget(*args,**kwargs) as budget:
                    yield budget
            finally:
                self._active_role_scopes-=1
            self.boundary(self.value.get('stage'),'after_role')
        provider.role_budget=role_budget
        return provider
    def boundary(self, stage=None, phase='before'):
        if self._active_role_scopes:
            self.update(stage=stage,state='running',at_boundary=False,pause_safe=False,
                        boundary_phase=phase,boundary_deferred=True)
            return
        self._wait(stage,phase)

def run(invocation_id, route):
    import re
    if not re.fullmatch(r'[0-9a-f-]{36}',invocation_id) or route not in ('parent','denovo'): raise ValueError('Invalid lane identity')
    folder=STATE/'invocations'/invocation_id
    manifest=json.loads((folder/'manifest.json').read_text())
    if manifest['invocation_id']!=invocation_id or route not in manifest['options']['route'] and manifest['options']['route']!='dual':
        raise ValueError('Lane is not owned by this invocation')
    sys.path.insert(0,str(PROJECT/'src'))
    import runpy
    bootstrap=runpy.run_path(str(CODE/'transport_bootstrap.py')) if PATHS.get('transport_overrides') else None
    effective=bootstrap['install'](PROJECT,PATHS['transport_overrides']) if bootstrap else None
    workflow_bootstrap=runpy.run_path(str(CODE/'workflow_bootstrap.py')) if PATHS.get('workflow_sources') else None
    workflow=workflow_bootstrap['install'](PROJECT,PATHS['workflow_sources']) if workflow_bootstrap else None
    from bioalgo import copykat_campaign
    from bioalgo.campaign_limits import RoundDeadline
    from bioalgo.autonomy_seal import CampaignSeal
    deadlines=weakref.WeakSet()
    selected=manifest.get('model_config',{})
    relay_enabled=(selected.get('api_profile')=='openai-relay' and
                   selected.get('base_url')=='http://127.0.0.1:18765/v1')
    if relay_enabled and effective is None:raise RuntimeError('Relay pause transport adapter is not installed')
    def refresh_credentials(provider):
        auth=runpy.run_path(str(CODE/'model_config.py'))['credentials'](selected)
        if auth['base_url'].rstrip('/')!=provider.base_url or auth['model']!=selected.get('model'):
            raise RuntimeError('Pinned provider destination/model changed during credential refresh')
        provider._key=auth['api_key']
        os.environ['LLM_API_KEY']=auth['api_key']
    gate=PauseGate(folder,route,deadlines,relay_enabled=relay_enabled,refresh_credentials=refresh_credentials)
    class StudioDeadline(RoundDeadline):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);deadlines.add(self)
    class StudioSeal(CampaignSeal):
        def create(self,config,files):
            gate.initialize_ledger(self.folder)
            overrides=bootstrap['archive'](self.folder,effective) if effective else []
            if workflow:
                overrides += workflow_bootstrap['archive'](self.folder,workflow)
                files=[*files,CODE/'workflow_bootstrap.py',*[Path(v['path']) for v in workflow['modules'].values()]]
            write(self.folder/'studio-owner.json',{'invocation_id':invocation_id,'ownership_token':manifest['ownership_token']})
            files=[*files,*overrides,*([CODE/'transport_bootstrap.py',*[Path(v['path']) for v in effective['modules'].values()]] if effective else []),CODE/'lane.py',CODE/'engine.py',CODE/'engine-profile.json',CODE/'pause_protocol.py',CODE/'runtime-paths.json',CODE/'planning_guidance.py',CODE/'failure_policy.py',folder/(route+'.json')]
            return super().create({**config,'effective_workflow_sources':workflow,'effective_transport_overrides':effective,'studio_control':{'invocation_id':invocation_id,
                'pause_semantics':'cooperative_stage_and_request_boundary_same_process',
                'relay_outage_pause':relay_enabled,'generation_timeout_manual_pause':relay_enabled,
                'quota_exhaustion_pause':True,'credential_refresh_on_resume':True,
                'resume_policy':'manual',
                'paused_time_excluded_from_role_budget':True,
                'paused_time_excluded_from_round_budget':True,'automatic_next_batch':False}},files)
        def append(self,event,payload):
            stage=payload.get('name') if isinstance(payload,dict) else None
            if event=='stage_started':
                gate.boundary(stage,'before')
            result=super().append(event,payload)
            if event=='stage_completed':
                gate.boundary(stage,'after')
            return result
    original_provider_for=copykat_campaign.provider_for
    def studio_provider_for(folder, config):
        provider = original_provider_for(folder, config)
        provider.role_models = config.get('role_models')
        return gate.wrap_provider(provider)
    copykat_campaign.provider_for=studio_provider_for
    copykat_campaign.RoundDeadline=StudioDeadline
    copykat_campaign.CampaignSeal=StudioSeal
    try:
        # Early checkpoint permits stop before any scientific/model operation.
        gate.boundary('initializing','before')
        config=json.loads((folder/(route+'.json')).read_text())
        guidance = runpy.run_path(str(CODE/'planning_guidance.py'))
        failure_policy = runpy.run_path(str(CODE/'failure_policy.py'))
        independent = route == 'denovo' and config.get('dual_development_guidance') is True
        with guidance['install'](copykat_campaign, candidate_image=config.get('candidate_image'), source_free=independent), \
                failure_policy['install'](copykat_campaign):
            result=copykat_campaign.run_campaign(PROJECT,config,manifest['run_prefix']+'-'+route)
        gate.update(state='completed',at_boundary=True,boundary_deferred=False,pause_safe=False,result_status=result.get('status'),
                    scientific_qualification=result.get('status')=='qualified')
        return 0
    except DiscardInvocation:
        gate.update(state='discarded',at_boundary=True,boundary_deferred=False,pause_safe=False)
        return 0
    except BaseException as exc:
        import traceback
        frames=[{'file':Path(f.filename).name,'function':f.name,'line':f.lineno} for f in traceback.extract_tb(exc.__traceback__)]
        write(folder/(route+'-failure-location.json'),{'error_type':type(exc).__name__,'frames':frames})
        gate.update(state='failed',at_boundary=True,boundary_deferred=False,pause_safe=False,error_type=type(exc).__name__)
        # No exception string: a provider or config may contain credentials.
        return 1
    finally:
        copykat_campaign.provider_for=original_provider_for

if __name__=='__main__':
    sys.exit(run(sys.argv[1],sys.argv[2]))
