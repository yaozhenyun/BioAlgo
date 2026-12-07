"""One traceable, timeout-only retry of the failed HCC-3T official job."""
from pathlib import Path
from datetime import datetime, timezone
import copy
import json
import shutil

from .util import read_json, write_json, sha256

KIND = 'bounded_supplemental_copykat_retry_v1'
REGION = 'HCC-3T'
TIMEOUT = 43200
ORIGINAL_NAME = 'supplemental-hra000437-v1-20261014'
ATTEMPT_NAME = 'supplemental-hra000437-v1-retry1-20261015'
POPULATION = ['HCC-1L','HCC-1T','CHC-1L','CHC-1T','HCC-3L','HCC-3T','HCC-4L','HCC-4T','ICC-1L']
CONTROL_FILES = ('source-frozen.json','preparation.json','acceptance-policy.json',
                 'source-code-change-approval.json','execution.json','freeze-status.json')
REGION_FILES = ('protocol.json','container-terminal.json','execution.json',
                'container-image-binding.json','container-id.txt','command.json')


def canonical(path):
    path=Path(path).absolute()
    if path != path.resolve() or any(p.is_symlink() for p in (path,*path.parents)):
        raise ValueError('Retry paths must not contain symlinks')
    return path


def binding(path):
    path=canonical(path)
    return {'path':str(path),'sha256':sha256(path)}


def checked(value):
    if not isinstance(value,dict) or value != binding(value['path']):
        raise ValueError('Retry lineage binding changed')
    return Path(value['path'])


def _original_inventory(old):
    names=list(CONTROL_FILES)+[region+'/'+name for region in POPULATION for name in REGION_FILES]
    names += [REGION+'/inference.log']
    return {name:sha256(canonical(old/name)) for name in names}


def _original_state(old):
    # Import locally: the normal execution checker never needs retry validation.
    from .supplemental_copykat import _checked_official_execution
    from .copykat_image_identity import checked_terminal_image
    from .copykat_native import IMAGE
    prep=read_json(old/'preparation.json');frozen=read_json(old/'source-frozen.json')
    if prep['cases'] != [{'id':r,'run':str(old/r)} for r in POPULATION]:
        raise ValueError('Original case selection differs')
    if [c['id'] for c in frozen['protocol']['datasets']] != POPULATION:
        raise ValueError('Original source population differs')
    if (prep['frozen_source_sha256']!=sha256(old/'source-frozen.json')
            or prep['acceptance_policy_sha256']!=sha256(old/'acceptance-policy.json')
            or prep['source_protocol_sha256']!=sha256(prep['source_protocol'])):
        raise ValueError('Original preparation binding changed')
    queue=read_json(old/'execution.json')
    rows=queue.get('results',[])
    if queue.get('status')!='partial' or len(rows)!=9 or {r['dataset_id'] for r in rows}!=set(POPULATION):
        raise ValueError('Expected original eight successes and one timeout')
    for region in POPULATION:
        run=canonical(old/region);protocol=read_json(run/'protocol.json')
        if 'retry_plan' in protocol:raise ValueError('A retry cannot itself be retried')
        terminal=read_json(run/'container-terminal.json')
        if len(terminal)!=1:raise ValueError('Ambiguous original terminal record')
        terminal=terminal[0];state=terminal['State'];execution=read_json(run/'execution.json')
        queued=next(r for r in rows if r['dataset_id']==region)
        cid=(run/'container-id.txt').read_text().strip()
        if (terminal['Id']!=cid or execution['container_id']!=cid or execution!=queued
                or execution['state']!=state or protocol['dataset_id']!=region
                or state.get('Status')!='exited' or state.get('Running') is not False
                or state.get('OOMKilled') is not False):
            raise ValueError('Original execution identity/state differs')
        _checked_official_execution(run,protocol,terminal)
        checked_terminal_image(run,protocol,terminal['Image'],IMAGE)
        if region==REGION:
            if state['ExitCode']!=124 or execution['status']!='failed' or (run/'output/inference_completed.txt').exists():
                raise ValueError('Only the unsuccessful non-OOM timeout can be retried')
            elapsed=(datetime.fromisoformat(state['FinishedAt'].replace('Z','+00:00'))-
                     datetime.fromisoformat(state['StartedAt'].replace('Z','+00:00'))).total_seconds()
            if elapsed<21600:raise ValueError('Original exit 124 was not the full wallclock timeout')
        elif (state['ExitCode']!=0 or execution['status']!='completed'
              or (run/'output/inference_completed.txt').read_text().strip()!='completed'):
            raise ValueError('Every reused region must have completed successfully')
    return prep


def validate_retry_plan(path, *, verify_inputs=True):
    path=canonical(path);new=path.parent;plan=read_json(path)
    expected_keys={'kind','original_root','attempt_root','retry_region','retry_index','original_timeout_seconds',
                   'timeout_seconds','original_files','selected_runs','created_at'}
    if (set(plan)!=expected_keys or plan['kind']!=KIND or plan['retry_region']!=REGION
            or type(plan['retry_index']) is not int or plan['retry_index']!=1
            or plan['original_timeout_seconds']!=21600 or type(plan['timeout_seconds']) is not int
            or plan['timeout_seconds']!=TIMEOUT or path.name!='retry-plan.json'):
        raise ValueError('Unsupported or unbounded retry plan')
    old=canonical(plan['original_root'])
    if (canonical(plan['attempt_root'])!=new or old.name!=ORIGINAL_NAME or new.name!=ATTEMPT_NAME
            or old==new or old.parent!=new.parent
            or (old/'retry-plan.json').exists()):raise ValueError('Retry must use a new sibling root')
    if plan['original_files']!=_original_inventory(old):raise ValueError('Original retry lineage changed')
    prep=_original_state(old)
    selected=[{'id':r,'run':str(new/r if r==REGION else old/r)} for r in POPULATION]
    if plan['selected_runs']!=selected:raise ValueError('Retry selection must be exactly eight reused and one new region')
    for name in ('source-frozen.json','acceptance-policy.json'):
        if sha256(canonical(new/name))!=plan['original_files'][name]:raise ValueError('Retry source or policy copy changed')
    expected=read_json(old/REGION/'protocol.json')
    expected['resource_limits']['timeout_seconds']=TIMEOUT
    expected['retry_plan']=binding(path)
    run=canonical(new/REGION)
    if read_json(run/'protocol.json')!=expected:raise ValueError('Retry protocol may change only bound wallclock timeout')
    if verify_inputs:
        names=set(expected['input_files'])
        for folder in (old/REGION/'input',run/'input'):
            canonical(folder)
            if {p.name for p in folder.iterdir()}!=names:raise ValueError('Retry input file set differs')
            for name,digest in expected['input_files'].items():
                if sha256(canonical(folder/name))!=digest:raise ValueError('Retry input content changed')
    return plan


def checked_retry_timeout(run,protocol):
    if 'retry_plan' not in protocol:return 21600
    plan=validate_retry_plan(checked(protocol['retry_plan']))
    if canonical(run)!=Path(plan['attempt_root'])/REGION or protocol['dataset_id']!=REGION:
        raise ValueError('Retry exception is restricted to the selected HCC-3T attempt')
    return TIMEOUT


def normalized_environment(entries):
    if not isinstance(entries,list) or any(not isinstance(x,str) or '=' not in x for x in entries):
        raise ValueError('Invalid retry environment entries')
    pairs=[x.split('=',1) for x in entries]
    if any(not key for key,value in pairs) or len({key for key,value in pairs})!=len(pairs):
        raise ValueError('Duplicate or empty retry environment key')
    return dict(pairs)


def normalized_binds(entries):
    if not isinstance(entries,list) or any(not isinstance(x,str) for x in entries) or len(set(entries))!=len(entries):
        raise ValueError('Invalid or duplicate bind mount entries')
    return sorted(entries)


def normalized_effective_mounts(entries):
    if (not isinstance(entries,list) or any(not isinstance(x,dict) or not isinstance(x.get('Destination'),str) for x in entries)
            or len({x['Destination'] for x in entries})!=len(entries)):
        raise ValueError('Invalid or duplicate effective mount destination')
    return sorted(entries,key=lambda x:x['Destination'])


def normalized_oom_disable(value):
    # Docker's omitted/default OOM-killer-disable flag leaves the killer enabled.
    # Do not coerce 0, strings, or an explicitly disabled OOM killer.
    if value is None or value is False:return False
    raise ValueError('Retry OOM killer must remain enabled')


def check_retry_runtime_equivalence(run,protocol,terminal):
    if 'retry_plan' not in protocol:return
    plan=read_json(checked(protocol['retry_plan']))
    original=read_json(Path(plan['original_root'])/REGION/'container-terminal.json')[0]
    if terminal['Id']==original['Id'] or terminal.get('Name')==original.get('Name'):
        raise ValueError('Retry must have a distinct container identity')
    expected=copy.deepcopy(original['Config']);actual=copy.deepcopy(terminal['Config'])
    expected.pop('Hostname',None);actual.pop('Hostname',None)
    expected['Cmd'][3]=str(TIMEOUT)+'s'
    expected['Env']=normalized_environment(expected['Env']);actual['Env']=normalized_environment(actual['Env'])
    if expected!=actual:raise ValueError('Retry actual container configuration changed beyond timeout')
    expected=copy.deepcopy(original['HostConfig']);expected['Binds']=[str(run/'input')+':/input:ro',str(run/'output')+':/work']
    actual=copy.deepcopy(terminal['HostConfig'])
    expected['Binds']=normalized_binds(expected['Binds']);actual['Binds']=normalized_binds(actual['Binds'])
    if 'OomKillDisable' not in expected or 'OomKillDisable' not in actual:
        raise ValueError('Retry OOM killer configuration is missing')
    expected['OomKillDisable']=normalized_oom_disable(expected['OomKillDisable'])
    actual['OomKillDisable']=normalized_oom_disable(actual['OomKillDisable'])
    if expected!=actual:raise ValueError('Retry host configuration changed beyond new paths')
    expected=copy.deepcopy(original['Mounts']);actual=copy.deepcopy(terminal['Mounts'])
    for item in expected:
        if item['Destination']=='/input':item['Source']=str(run/'input')
        elif item['Destination']=='/work':item['Source']=str(run/'output')
        else:raise ValueError('Unexpected predecessor effective mount')
    if normalized_effective_mounts(expected)!=normalized_effective_mounts(actual):
        raise ValueError('Retry effective mount semantics changed')


def selected_runs(run_root,preparation):
    run_root=canonical(run_root)
    if 'retry_plan' not in preparation:
        expected=[{'id':r,'run':str(run_root/r)} for r in POPULATION]
        if preparation['cases']!=expected:raise ValueError('Unbound original case selection')
        return expected,None
    path=checked(preparation['retry_plan'])
    if path!=run_root/'retry-plan.json':raise ValueError('Retry preparation references another plan')
    plan=validate_retry_plan(path)
    oldprep=read_json(Path(plan['original_root'])/'preparation.json')
    for key in ('source_protocol','source_protocol_sha256','frozen_source_sha256','acceptance_policy_sha256'):
        if preparation.get(key)!=oldprep[key]:raise ValueError('Retry preparation source binding differs')
    if preparation['cases']!=plan['selected_runs']:raise ValueError('Retry preparation selection differs')
    return plan['selected_runs'],binding(path)


def prepare_retry(old,new):
    old,new=canonical(old),canonical(new)
    if new.exists():raise FileExistsError('Retry root must be new and empty')
    if old.parent!=new.parent or old==new or old.name!=ORIGINAL_NAME or new.name!=ATTEMPT_NAME:
        raise ValueError('Retry requires the single authorized sibling root')
    if (old/'retry-plan.json').exists():raise ValueError('Only one retry is allowed')
    prep=_original_state(old);inventory=_original_inventory(old)
    original=read_json(old/REGION/'protocol.json')
    for name,digest in original['input_files'].items():
        if sha256(canonical(old/REGION/'input'/name))!=digest:raise ValueError('Original retry input changed')
    new.mkdir();(new/REGION/'input').mkdir(parents=True)
    for name in ('source-frozen.json','acceptance-policy.json'):shutil.copyfile(old/name,new/name)
    for name in original['input_files']:shutil.copyfile(old/REGION/'input'/name,new/REGION/'input'/name)
    plan={'kind':KIND,'original_root':str(old),'attempt_root':str(new),'retry_region':REGION,'retry_index':1,
          'original_timeout_seconds':21600,'timeout_seconds':TIMEOUT,'original_files':inventory,
          'selected_runs':[{'id':r,'run':str(new/r if r==REGION else old/r)} for r in POPULATION],
          'created_at':datetime.now(timezone.utc).isoformat()}
    write_json(new/'retry-plan.json',plan)
    original['resource_limits']['timeout_seconds']=TIMEOUT;original['retry_plan']=binding(new/'retry-plan.json')
    write_json(new/REGION/'protocol.json',original)
    result={**prep,'cases':plan['selected_runs'],'retry_plan':binding(new/'retry-plan.json'),
            'prepared_at':datetime.now(timezone.utc).isoformat()}
    write_json(new/'preparation.json',result)
    validate_retry_plan(new/'retry-plan.json')
    return result
