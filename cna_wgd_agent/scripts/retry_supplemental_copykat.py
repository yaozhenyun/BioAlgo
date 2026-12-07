"""Prepare or execute one bounded HCC-3T retry; never rerun the eight successes."""
import argparse
from copy import deepcopy
from pathlib import Path
from datetime import datetime, timezone
import fcntl
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.supplemental_copykat_retry import (REGION,TIMEOUT,POPULATION,canonical,binding,
    prepare_retry,validate_retry_plan,selected_runs,normalized_environment,normalized_binds,
    normalized_oom_disable,normalized_effective_mounts)
from bioalgo.supplemental_copykat import _checked_official_execution
from bioalgo.copykat_image_identity import bind_launch,checked_terminal_image
from bioalgo.copykat_native import IMAGE
from bioalgo.util import read_json,write_json,sha256

CONTROL=ROOT.parent/'runtime/revisions/copykat-timeout-recovery-20261015-v1'
AUTHORIZED_ROOT=ROOT/'benchmarks/copykat/supplemental-hra000437-v1-retry1-20261015'
RECONCILIATION_CONTROL=ROOT.parent/'runtime/revisions/copykat-timeout-recovery-20261015-v2'


def now():return datetime.now(timezone.utc).isoformat()


def atomic(path,value):
    path=Path(path);pending=path.with_suffix('.pending');write_json(pending,value);os.replace(pending,path)


def checked_run_root(path):
    path=canonical(path)
    if path!=canonical(AUTHORIZED_ROOT):raise ValueError('Only the authorized absolute retry root is allowed')
    return path


def claim(path,value):
    with path.open('x') as fh:
        json.dump(value,fh,indent=2);fh.flush();os.fsync(fh.fileno())
    descriptor=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def _inspect(cid):
    records=json.loads(subprocess.check_output(['docker','inspect',cid],text=True,timeout=30))
    if len(records)!=1 or records[0]['Id']!=cid:raise ValueError('Container identity differs')
    return records[0]


def _checked_retry_container(run,protocol,cid,name):
    item=_inspect(cid)
    if item['Name']!='/'+name:raise ValueError('Retry container name differs')
    _checked_official_execution(run,protocol,item)
    checked_terminal_image(run,protocol,item['Image'],IMAGE)
    return item


def _stable_container_fields(item):
    result=deepcopy({key:item.get(key) for key in ('Id','Name','Image','State','Config','HostConfig','Mounts','RestartCount')})
    result['Config']['Env']=normalized_environment(result['Config']['Env'])
    result['HostConfig']['Binds']=normalized_binds(result['HostConfig']['Binds'])
    if 'OomKillDisable' not in result['HostConfig']:raise ValueError('Missing OOM setting in created inspection')
    result['HostConfig']['OomKillDisable']=normalized_oom_disable(result['HostConfig']['OomKillDisable'])
    result['Mounts']=normalized_effective_mounts(result['Mounts'])
    return result


def check_created_reconciliation(run_root,*,current=None):
    """Read-only proof that the already-created, lineage-bound CID has never run."""
    run_root=checked_run_root(run_root);run=canonical(run_root/REGION)
    selections,plan_binding=selected_runs(run_root,read_json(run_root/'preparation.json'))
    if plan_binding is None:raise ValueError('Created reconciliation requires a retry plan')
    protocol=read_json(run/'protocol.json');cid=canonical(run/'container-id.txt').read_text().strip()
    name='bioalgo-hcc-copykat-hcc-3t-retry1-'+plan_binding['sha256'][:12]
    control=canonical(CONTROL);new_control=canonical(RECONCILIATION_CONTROL)
    global_claim=canonical(control/'retry-launch-claim.json');local_claim=canonical(run/'launch-claim.json')
    receipt=read_json(global_claim)
    if (read_json(local_claim)!=receipt or receipt.get('retry_plan')!=plan_binding
            or receipt.get('container_name')!=name or read_json(run/'command.json').get('container_id')!=cid):
        raise ValueError('Created reconciliation launch identity differs')
    lineage_path=canonical(new_control/'evidence/prestart-failure-lineage.json');lineage=read_json(lineage_path)
    if (lineage.get('kind')!='preserved_unstarted_retry_preparation_v1'
            or lineage.get('status')!='confirmed_prestart_framework_failure'
            or lineage.get('retry_container_id')!=cid or lineage.get('retry_output_empty') is not True
            or type(lineage.get('retry_restart_count')) is not int or lineage['retry_restart_count']!=0):
        raise ValueError('Created reconciliation is not authorized by preserved failure lineage')
    required={str(run_root/'retry-plan.json'),str(run_root/'preparation.json'),str(global_claim),
              str(control/'evidence/retry-created-container-inspect.json')}
    if not required.issubset(lineage.get('files',{})):raise ValueError('Incomplete prestart failure lineage')
    for name,saved in lineage['files'].items():
        path=canonical(name)
        if sha256(path)!=saved['sha256'] or path.stat().st_size!=saved['bytes']:
            raise ValueError('Preserved prestart failure evidence changed')
    saved=read_json(control/'evidence/retry-created-container-inspect.json')
    if isinstance(saved,list):
        if len(saved)!=1:raise ValueError('Ambiguous preserved created inspection')
        saved=saved[0]
    current=_checked_retry_container(run,protocol,cid,name='bioalgo-hcc-copykat-hcc-3t-retry1-'+plan_binding['sha256'][:12]) if current is None else current
    if current['Id']!=cid:raise ValueError('Created reconciliation CID differs')
    if _stable_container_fields(current)!=_stable_container_fields(saved):
        raise ValueError('Created container changed since preserved failure')
    state=current['State']
    if (state!=lineage.get('retry_state_at_failure') or state.get('Status')!='created' or state.get('Running') is not False
            or state.get('StartedAt')!='0001-01-01T00:00:00Z' or state.get('FinishedAt')!='0001-01-01T00:00:00Z'
            or type(current.get('RestartCount')) is not int or current['RestartCount']!=0):
        raise ValueError('Reconciliation can start only the never-started created container')
    output=canonical(run/'output')
    if not output.is_dir() or any(output.iterdir()):raise ValueError('Created retry output must be empty')
    if any((run/name).exists() for name in ('container-start.json','inference.log','container-terminal.json','execution.json')):
        raise FileExistsError('Created retry already has execution evidence')
    if any((new_control/name).exists() for name in ('created-container-start-claim.json','created-container-prestart-inspect.json','created-container-start-result.json')):
        raise FileExistsError('Created container start reconciliation was already claimed')
    return {'status':'verified_created_not_started','container_id':cid,'retry_plan':plan_binding,
            'prestart_lineage':binding(lineage_path),'global_launch_claim':binding(global_claim),'inspect':current}


def execute_retry(run_root,*,resume=False,reconcile_created=False):
    if resume and reconcile_created:raise ValueError("Use observation resume or explicit created reconciliation, not both")
    run_root=checked_run_root(run_root);prep=read_json(run_root/'preparation.json')
    selections,plan_binding=selected_runs(run_root,prep)
    if plan_binding is None:raise ValueError('Execution requires a bound retry plan')
    plan=read_json(plan_binding['path']);old=Path(plan['original_root']);run=canonical(run_root/REGION)
    protocol=read_json(run/'protocol.json');name='bioalgo-hcc-copykat-hcc-3t-retry1-'+plan_binding['sha256'][:12]
    # Single observer/writer; acquired before any launch mutation.
    control=canonical(CONTROL);global_claim=canonical(control/'retry-launch-claim.json')
    with canonical(control/'retry-launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        existing=global_claim.exists() or (run/'container-id.txt').exists() or (run/'output').exists() or (run/'launch-claim.json').exists()
        if existing:
            if not resume and not reconcile_created:raise FileExistsError('Existing retry requires explicit observation-only resume')
            if not all((run/name).exists() for name in ('container-id.txt','output','launch-claim.json')):
                raise FileExistsError('Partially created retry requires explicit reconciliation')
            canonical(run/'output');canonical(run/'container-id.txt');canonical(run/'launch-claim.json')
            if not global_claim.exists():raise ValueError('Existing retry has no global launch claim')
            receipt=read_json(run/'launch-claim.json')
            if read_json(global_claim)!=receipt:raise ValueError('Global retry launch claim differs')
            if receipt.get('retry_plan')!=plan_binding or receipt.get('container_name')!=name:raise ValueError('Retry launch claim differs')
            cid=(run/'container-id.txt').read_text().strip()
            current=_checked_retry_container(run,protocol,cid,name)
            if current['State']['Status']=='created':
                if not reconcile_created:raise RuntimeError('Never-started retry requires explicit reconciliation')
                verified=check_created_reconciliation(run_root,current=current)
                recovery=canonical(RECONCILIATION_CONTROL)
                claim(recovery/'created-container-prestart-inspect.json',[current])
                claim(recovery/'created-container-start-claim.json',{'container_id':cid,'retry_plan':plan_binding,
                    'prestart_lineage':verified['prestart_lineage'],'prestart_inspect':binding(recovery/'created-container-prestart-inspect.json'),
                    'claimed_at':now(),'host_pid':os.getpid(),'new_container_created':False})
                observed=_checked_retry_container(run,protocol,cid,name)
                if _stable_container_fields(observed)!=_stable_container_fields(current):
                    raise ValueError('Created container changed immediately before start')
                with (run/'inference.log').open('xb') as log:
                    subprocess.run(['docker','start',cid],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
                started=_checked_retry_container(run,protocol,cid,name)
                write_json(run/'container-start.json',[started])
                claim(recovery/'created-container-start-result.json',{'container_id':cid,'observed_at':now(),
                    'state':started['State'],'new_container_created':False,'restart':False})
            elif reconcile_created:raise ValueError('Explicit created reconciliation cannot restart an existing execution')
            atomic(run/'observer-resume.json',{'container_id':cid,'observed_at':now(),'restarted':False,'host_pid':os.getpid()})
        else:
            if resume or reconcile_created:raise FileNotFoundError('No existing retry to observe or reconcile')
            original=read_json(old/REGION/'container-terminal.json')[0]
            observed=_inspect(original['Id'])
            if _stable_container_fields(observed)!=_stable_container_fields(original):
                raise ValueError('Original container changed after timeout')
            write_json(run/'predecessor-live-inspection.json',[observed])
            receipt={'retry_plan':plan_binding,'container_name':name,'claimed_at':now(),'host_pid':os.getpid()}
            claim(global_claim,receipt);claim(run/'launch-claim.json',receipt)
            image=bind_launch(run,IMAGE)
            if image!=original['Image']:raise ValueError('Retry resolved image differs from predecessor')
            (run/'output').mkdir()
            cmd=['docker','create','--pull=never','--name',name,'--network','none','--read-only',
                '--user',original['Config']['User'],'--cpus','2','--memory','24g','--memory-swap','24g',
                '--pids-limit','256','--cap-drop','ALL','--security-opt','no-new-privileges',
                '--tmpfs','/tmp:rw,nosuid,nodev,size=512m','-e','HOME=/tmp','-e','OPENBLAS_NUM_THREADS=1',
                '-e','OMP_NUM_THREADS=1','-e','R_GC_MEM_GROW=0',
                '-v',str(run/'input')+':/input:ro','-v',str(run/'output')+':/work','-w','/work',image,
                'timeout','--signal=TERM','--kill-after=30s',str(TIMEOUT)+'s','Rscript','/input/run.R']
            cid=subprocess.check_output(cmd,text=True,timeout=60).strip()
            with (run/'container-id.txt').open('x') as fh:fh.write(cid+'\n')
            write_json(run/'command.json',{'argv':cmd,'container_id':cid,'host_launcher_pid':os.getpid(),'created_at':now()})
            _checked_retry_container(run,protocol,cid,name)
            with (run/'inference.log').open('xb') as log:
                subprocess.run(['docker','start',cid],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
            write_json(run/'container-start.json',[_checked_retry_container(run,protocol,cid,name)])
        reused=[read_json(old/r/'execution.json') for r in POPULATION if r!=REGION]
        atomic(run_root/'execution.json',{'status':'running','workers':1,'results':reused,'retry_plan':plan_binding,'updated_at':now()})
        errors=0
        while True:
            try:
                item=_inspect(cid);state=item['State']
                atomic(run/'progress.json',{'dataset_id':REGION,'container_id':cid,'state':state,'observed_at':now(),'host_launcher_pid':os.getpid()})
                if not state['Running']:break
                elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(state['StartedAt'].replace('Z','+00:00'))).total_seconds()
                if elapsed>TIMEOUT+100:
                    atomic(run/'observer-wallclock-stop.json',{'container_id':cid,'elapsed_seconds':elapsed,'maximum_seconds':TIMEOUT+100,'observed_at':now()})
                    subprocess.run(['docker','stop','--time','30',cid],timeout=50,check=False)
                errors=0
            except (subprocess.SubprocessError,ValueError,KeyError) as exc:
                errors+=1
                atomic(run/'observation-error.json',{'container_id':cid,'error':str(exc),'failures':errors,'relaunch':False,'observed_at':now()})
                if errors>=10:raise RuntimeError('Retry observation lost; inspect same CID without relaunch') from exc
            time.sleep(15)
        _checked_official_execution(run,protocol,item);checked_terminal_image(run,protocol,item['Image'],IMAGE)
        atomic(run/'container-terminal.json',[item])
        with (run/'inference.log').open('ab') as log:subprocess.run(['docker','logs',cid],stdout=log,stderr=subprocess.STDOUT,timeout=60)
        marker=run/'output/inference_completed.txt'
        passed=(state['Status']=='exited' and state['ExitCode']==0 and not state['OOMKilled']
                and marker.exists() and marker.read_text().strip()=='completed')
        result={'dataset_id':REGION,'status':'completed' if passed else 'failed','state':state,'container_id':cid,'completed_at':now(),'retry_plan':plan_binding}
        atomic(run/'execution.json',result)
        atomic(run_root/'execution.json',{'status':'completed' if passed else 'partial','workers':1,'results':reused+[result],'retry_plan':plan_binding,'completed_at':now()})
        return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();commands=parser.add_subparsers(dest='action',required=True)
    prep=commands.add_parser('prepare');prep.add_argument('--original-root',type=Path,required=True);prep.add_argument('--output',type=Path,required=True)
    check=commands.add_parser('check');check.add_argument('--run-root',type=Path,required=True)
    created=commands.add_parser('check-created');created.add_argument('--run-root',type=Path,required=True)
    execute=commands.add_parser('execute');execute.add_argument('--run-root',type=Path,required=True);execute.add_argument('--resume',action='store_true');execute.add_argument('--reconcile-created',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare':print(json.dumps(prepare_retry(args.original_root,checked_run_root(args.output))),flush=True)
    elif args.action=='check':
        run=checked_run_root(args.run_root);print(json.dumps(selected_runs(run,read_json(run/'preparation.json'))),flush=True)
    elif args.action=='check-created':print(json.dumps(check_created_reconciliation(args.run_root)),flush=True)
    else:print(json.dumps(execute_retry(args.run_root,resume=args.resume,reconcile_created=args.reconcile_created)),flush=True)
