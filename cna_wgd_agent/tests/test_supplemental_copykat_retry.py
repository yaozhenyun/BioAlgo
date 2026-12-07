"""A wallclock-only recovery must preserve all original evidence and launch once."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import pytest

import bioalgo.supplemental_copykat as baseline
import bioalgo.supplemental_copykat_retry as retry
import bioalgo.copykat_image_identity as image_identity
from bioalgo.util import read_json,write_json,sha256


@pytest.fixture
def original(tmp_path,monkeypatch):
    old=tmp_path/retry.ORIGINAL_NAME;old.mkdir();new=tmp_path/retry.ATTEMPT_NAME
    source=tmp_path/'source.json';write_json(source,{'datasets':[{'id':r} for r in retry.POPULATION]})
    write_json(old/'source-frozen.json',{'protocol':read_json(source)})
    write_json(old/'acceptance-policy.json',{'unchanged':True});write_json(old/'source-code-change-approval.json',{'review_revision':3})
    write_json(old/'freeze-status.json',{'status':'failed'})
    monkeypatch.setattr(baseline,'_official_environment',lambda run:{'HOME':'/tmp','OMP_NUM_THREADS':'1'})
    monkeypatch.setattr(image_identity,'checked_terminal_image',lambda *a,**k:None)
    rows=[]
    for region in retry.POPULATION:
        run=old/region;(run/'input').mkdir(parents=True);(run/'output').mkdir()
        (run/'input/run.R').write_text('# same official script\n');(run/'input/counts.mtx').write_text('same counts\n')
        monkeypatch.setattr(baseline,'OFFICIAL_R_SHA256',sha256(run/'input/run.R'))
        protocol={'dataset_id':region,'parameters':deepcopy(baseline.OFFICIAL_PARAMETERS),'copykat_version':'1.2.5',
            'coordinate_policy':baseline.COORDINATE_POLICY,'input_genome_build':'GRCh37','genome_argument':'hg20',
            'reference_mode':'official_auto','image':baseline.IMAGE,'resource_limits':{'cpus':2,'memory':'24g','memory_swap':'24g','timeout_seconds':21600},
            'input_files':{p.name:sha256(p) for p in (run/'input').iterdir()}}
        write_json(run/'protocol.json',protocol)
        state={'Status':'exited','Running':False,'ExitCode':124 if region==retry.REGION else 0,'OOMKilled':False,
               'StartedAt':'2026-10-14T00:00:00Z','FinishedAt':'2026-10-14T06:00:01Z'}
        cid='original-'+region
        terminal={'Id':cid,'Name':'/'+cid,'Image':'pinned','State':state,'RestartCount':0,
            'Config':{'Hostname':cid,'User':'1025:1025','Cmd':list(baseline.OFFICIAL_ARGV),'Entrypoint':None,'WorkingDir':'/work','Env':['HOME=/tmp','OMP_NUM_THREADS=1']},
            'HostConfig':{'Binds':[str(run/'input')+':/input:ro',str(run/'output')+':/work'],
                'NetworkMode':'none','ReadonlyRootfs':True,'Privileged':False,'Memory':24*1024**3,'MemorySwap':24*1024**3,'NanoCpus':2*10**9,
                'OomKillDisable':None,'PidsLimit':256,'CapDrop':['ALL'],'SecurityOpt':['no-new-privileges'],'Tmpfs':{'/tmp':'rw,nosuid,nodev,size=512m'}},
            'Mounts':[{'Type':'bind','Source':str(run/'input'),'Destination':'/input','RW':False},
                      {'Type':'bind','Source':str(run/'output'),'Destination':'/work','RW':True}]}
        write_json(run/'container-terminal.json',[terminal]);(run/'container-id.txt').write_text(cid+'\n')
        write_json(run/'container-image-binding.json',{'pinned':True});write_json(run/'command.json',{'argv':['fixed']})
        (run/'inference.log').write_text('original log\n')
        if region!=retry.REGION:(run/'output/inference_completed.txt').write_text('completed\n')
        else:(run/'output/partial.txt').write_text('retained failed output\n')
        record={'dataset_id':region,'status':'failed' if region==retry.REGION else 'completed','state':state,'container_id':cid}
        write_json(run/'execution.json',record);rows.append(record)
    write_json(old/'execution.json',{'status':'partial','results':rows})
    write_json(old/'preparation.json',{'source_protocol':str(source),'source_protocol_sha256':sha256(source),
        'frozen_source_sha256':sha256(old/'source-frozen.json'),'acceptance_policy_sha256':sha256(old/'acceptance-policy.json'),
        'cases':[{'id':r,'run':str(old/r)} for r in retry.POPULATION]})
    return old,new


@pytest.fixture
def prepared(original):
    old,new=original;retry.prepare_retry(old,new);return old,new


def hashes(root):return {str(p.relative_to(root)):sha256(p) for p in root.rglob('*') if p.is_file()}


def test_prepare_preserves_old_bytes_and_reuses_eight_without_output(original):
    old,new=original;before=hashes(old);prep=retry.prepare_retry(old,new)
    selections,bind=retry.selected_runs(new,prep)
    assert len(selections)==9 and sum(Path(row['run']).parent==old for row in selections)==8
    assert hashes(old)==before and not (new/retry.REGION/'output').exists()
    assert (new/retry.REGION/'input/counts.mtx').read_bytes()==(old/retry.REGION/'input/counts.mtx').read_bytes()
    snapshot=hashes(new);retry.selected_runs(new,read_json(new/'preparation.json'));assert hashes(new)==snapshot


@pytest.mark.parametrize('mutation',['wrong_root','existing_empty','symlink'])
def test_prepare_refuses_second_root_existing_or_symlink(original,mutation):
    old,new=original
    if mutation=='wrong_root':new=new.with_name('another-retry')
    elif mutation=='existing_empty':new.mkdir()
    else:new.symlink_to(old,target_is_directory=True)
    with pytest.raises((ValueError,FileExistsError)):retry.prepare_retry(old,new)


@pytest.mark.parametrize('mutation',['success','oom','short_timeout','missing_success'])
def test_prepare_requires_actual_timeout_and_eight_successes(original,mutation):
    old,new=original;region=retry.REGION if mutation!='missing_success' else retry.POPULATION[0]
    run=old/region;terminal=read_json(run/'container-terminal.json');state=terminal[0]['State']
    if mutation=='success':state['ExitCode']=0
    elif mutation=='oom':state['OOMKilled']=True
    elif mutation=='short_timeout':state['FinishedAt']='2026-10-14T01:00:00Z'
    else:state['ExitCode']=1
    write_json(run/'container-terminal.json',terminal)
    execution=read_json(run/'execution.json');execution['state']=state;write_json(run/'execution.json',execution)
    queue=read_json(old/'execution.json');queue['results']=[execution if x['dataset_id']==region else x for x in queue['results']];write_json(old/'execution.json',queue)
    with pytest.raises(ValueError):retry.prepare_retry(old,new)
    assert not new.exists()


@pytest.mark.parametrize('mutation',['timeout','seed','memory','image','extra_key','input','r_script','input_symlink','selection','region','old_record'])
def test_retry_plan_rejects_any_unapproved_drift(prepared,mutation):
    old,new=prepared;run=new/retry.REGION
    if mutation in {'timeout','seed','memory','image','extra_key'}:
        protocol=read_json(run/'protocol.json')
        if mutation=='timeout':protocol['resource_limits']['timeout_seconds']=86400
        elif mutation=='seed':protocol['parameters']['seed']+=1
        elif mutation=='memory':protocol['resource_limits']['memory']='48g'
        elif mutation=='image':protocol['image']='other'
        else:protocol['unreviewed']=True
        write_json(run/'protocol.json',protocol)
    elif mutation in {'input','r_script'}:(run/'input'/('counts.mtx' if mutation=='input' else 'run.R')).write_text('changed')
    elif mutation=='input_symlink':
        p=run/'input/counts.mtx';p.unlink();p.symlink_to(old/retry.REGION/'input/counts.mtx')
    elif mutation=='old_record':(old/retry.REGION/'inference.log').write_text('changed')
    else:
        plan=read_json(new/'retry-plan.json')
        if mutation=='selection':plan['selected_runs'][0]['run']=str(new/retry.POPULATION[0])
        else:plan['retry_region']=retry.POPULATION[0]
        write_json(new/'retry-plan.json',plan)
    with pytest.raises(ValueError):retry.validate_retry_plan(new/'retry-plan.json')


def retry_terminal(old,new):
    result=deepcopy(read_json(old/retry.REGION/'container-terminal.json')[0]);run=new/retry.REGION
    result.update(Id='new-container',Name='/new-name');result['Config']['Hostname']='new-container';result['Config']['Cmd'][3]='43200s'
    result['HostConfig']['Binds']=[str(run/'input')+':/input:ro',str(run/'output')+':/work']
    for item in result['Mounts']:item['Source']=str(run/('input' if item['Destination']=='/input' else 'output'))
    return result


@pytest.mark.parametrize('mutation',[None,'same_cid','same_name','user','env','pids','cap','security','tmpfs','argv','mount'])
def test_retry_actual_runtime_must_match_predecessor(prepared,mutation):
    old,new=prepared;run=new/retry.REGION;terminal=retry_terminal(old,new)
    if mutation=='same_cid':terminal['Id']='original-'+retry.REGION
    elif mutation=='same_name':terminal['Name']='/original-'+retry.REGION
    elif mutation=='user':terminal['Config']['User']='0:0'
    elif mutation=='env':terminal['Config']['Env'].append('EXTRA=1')
    elif mutation=='pids':terminal['HostConfig']['PidsLimit']=512
    elif mutation=='cap':terminal['HostConfig']['CapDrop']=[]
    elif mutation=='security':terminal['HostConfig']['SecurityOpt']=[]
    elif mutation=='tmpfs':terminal['HostConfig']['Tmpfs']={}
    elif mutation=='argv':terminal['Config']['Cmd'][3]='86400s'
    elif mutation=='mount':terminal['Mounts'][0]['RW']=True
    if mutation:
        with pytest.raises(ValueError):baseline._checked_official_execution(run,read_json(run/'protocol.json'),terminal)
    else:baseline._checked_official_execution(run,read_json(run/'protocol.json'),terminal)


def test_timeout_without_bound_lineage_is_not_accepted(original):
    old,_=original;run=old/retry.REGION;protocol=read_json(run/'protocol.json');protocol['resource_limits']['timeout_seconds']=43200
    with pytest.raises(ValueError):baseline._checked_official_execution(run,protocol,read_json(run/'container-terminal.json')[0])


@pytest.fixture
def launcher(prepared,monkeypatch):
    old,new=prepared;path=Path(__file__).resolve().parents[1]/'scripts/retry_supplemental_copykat.py'
    spec=importlib.util.spec_from_file_location('retry_launcher_test',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    control=new.parent/'control';control.mkdir();monkeypatch.setattr(module,'CONTROL',control)
    monkeypatch.setattr(module,'AUTHORIZED_ROOT',new)
    monkeypatch.setattr(module,'checked_terminal_image',lambda *a,**k:None)
    monkeypatch.setattr(module,'bind_launch',lambda *a:'pinned')
    monkeypatch.setattr(module.time,'sleep',lambda _:None)
    commands=[];item=retry_terminal(old,new);plan_binding=retry.binding(new/'retry-plan.json')
    item['Name']='/bioalgo-hcc-copykat-hcc-3t-retry1-'+plan_binding['sha256'][:12]
    item['State'].update(Status='created',Running=False,ExitCode=0)
    def inspect(cid):
        commands.append(['docker','inspect',cid])
        return deepcopy(read_json(old/retry.REGION/'container-terminal.json')[0] if cid.startswith('original-') else item)
    def output(argv,**kwargs):
        commands.append(argv);assert argv[:2]==['docker','create'];return item['Id']
    def command(argv,**kwargs):
        commands.append(argv)
        assert argv[:2] in (['docker','start'],['docker','logs'])
        if argv[1]=='start':
            item['State']['Status']='exited';(new/retry.REGION/'output/inference_completed.txt').write_text('completed')
        return subprocess.CompletedProcess(argv,0)
    monkeypatch.setattr(module,'_inspect',inspect);monkeypatch.setattr(module.subprocess,'check_output',output);monkeypatch.setattr(module.subprocess,'run',command)
    return module,old,new,commands,item,control


def test_retry_launches_only_one_new_container_and_never_mutates_old(launcher):
    module,old,new,commands,item,control=launcher;before=hashes(old)
    result=module.execute_retry(new)
    assert result['status']=='completed' and hashes(old)==before
    queue=read_json(new/'execution.json');assert queue['status']=='completed' and len(queue['results'])==9
    create=[cmd for cmd in commands if cmd[:2]==['docker','create']];assert len(create)==1 and '43200s' in create[0]
    with pytest.raises(FileExistsError):module.execute_retry(new)
    module.execute_retry(new,resume=True)
    assert len([cmd for cmd in commands if cmd[:2]==['docker','create']])==1


@pytest.mark.parametrize('partial',['output','claim','global_claim'])
def test_retry_partial_preexisting_state_never_creates_container(launcher,partial):
    module,old,new,commands,item,control=launcher;run=new/retry.REGION
    if partial=='output':(run/'output').mkdir()
    elif partial=='claim':write_json(run/'launch-claim.json',{})
    else:write_json(control/'retry-launch-claim.json',{})
    with pytest.raises(FileExistsError):module.execute_retry(new,resume=True)
    assert commands==[]


def test_launcher_rejects_same_basename_outside_authorized_absolute_root(launcher,tmp_path):
    module,old,new,commands,item,control=launcher
    foreign=tmp_path/'foreign'/new.name
    with pytest.raises(ValueError,match='authorized absolute'):module.execute_retry(foreign)
    assert commands==[] and not (control/'retry-launch.lock').exists()


def test_repeated_invalid_started_at_is_bounded_without_relaunch(launcher,monkeypatch):
    module,old,new,commands,item,control=launcher;original_command=module.subprocess.run
    def command(argv,**kwargs):
        result=original_command(argv,**kwargs)
        if argv[1]=='start':item['State'].update(Status='running',Running=True,StartedAt='invalid-time')
        return result
    monkeypatch.setattr(module.subprocess,'run',command)
    with pytest.raises(RuntimeError,match='observation lost'):module.execute_retry(new)
    assert read_json(new/retry.REGION/'observation-error.json')['failures']==10
    assert len([cmd for cmd in commands if cmd[:2]==['docker','create']])==1
    with pytest.raises(FileExistsError):module.execute_retry(new)
    assert len([cmd for cmd in commands if cmd[:2]==['docker','create']])==1


def test_frozen_validation_rejects_retry_helper_source_drift(tmp_path,monkeypatch):
    from bioalgo.autonomous_release import bound_file
    from bioalgo.util import stable_hash
    monkeypatch.setattr(baseline,'__file__',str(tmp_path/'supplemental_copykat.py'))
    monkeypatch.setattr(baseline,'BASELINE_SCIENTIFIC_DEPENDENCIES',())
    monkeypatch.setattr(baseline,'SOURCE_SCIENTIFIC_SYMBOLS',{})
    monkeypatch.setattr(baseline,'_validate_frozen_upstream',lambda _:None)
    producer=tmp_path/'supplemental_copykat.py';producer.write_text('# producer')
    helper=tmp_path/'supplemental_copykat_retry.py';helper.write_text('# approved helper')
    (tmp_path/'artifact_storage.py').write_text('# approved reader')
    (tmp_path/'autonomous_release.py').write_text('def arrays_path(x): return x')
    policy=write_json(tmp_path/'policy.json',baseline.POLICY)
    source=write_json(tmp_path/'source.json',{})
    frozen=write_json(tmp_path/'frozen.json',{})
    approval=write_json(tmp_path/'approval.json',{})
    meta={'kind':baseline.KIND,'status':'frozen','policy':baseline.POLICY,'policy_file':bound_file(policy),
        'source_protocol':bound_file(source),'frozen_source':bound_file(frozen),'producer':bound_file(producer),
        'source_code_change_approval':bound_file(approval),'scientific_runtime':baseline._scientific_runtime(),
        'source_verification':{'upstream':{},'scoring_input_dependencies':baseline._scoring_input_dependencies()},'regions':[]}
    meta['baseline_digest']=stable_hash(meta);path=write_json(tmp_path/'manifest.json',meta)
    with pytest.raises(ValueError,match='patient/region population'):baseline.validate_supplemental_copykat(path)
    helper.write_text('# altered validation logic')
    with pytest.raises(ValueError,match='reader dependency changed'):baseline.validate_supplemental_copykat(path)


@pytest.mark.parametrize('mutation',['order','duplicate_env','duplicate_binds','duplicate_destination','oom_true','oom_zero','oom_string','mount_mode','mount_propagation'])
def test_runtime_semantics_allow_only_observed_serialization_differences(prepared,mutation):
    old,new=prepared;run=new/retry.REGION;terminal=retry_terminal(old,new)
    terminal['Config']['Env'].reverse();terminal['HostConfig']['Binds'].reverse();terminal['Mounts'].reverse()
    terminal['HostConfig']['OomKillDisable']=False
    if mutation=='duplicate_env':terminal['Config']['Env'].append(terminal['Config']['Env'][0])
    elif mutation=='duplicate_binds':terminal['HostConfig']['Binds'].append(terminal['HostConfig']['Binds'][0])
    elif mutation=='duplicate_destination':terminal['Mounts'].append(deepcopy(terminal['Mounts'][0]))
    elif mutation=='oom_true':terminal['HostConfig']['OomKillDisable']=True
    elif mutation=='oom_zero':terminal['HostConfig']['OomKillDisable']=0
    elif mutation=='oom_string':terminal['HostConfig']['OomKillDisable']='false'
    elif mutation=='mount_mode':terminal['Mounts'][0]['Mode']='rw'
    elif mutation=='mount_propagation':terminal['Mounts'][0]['Propagation']='shared'
    if mutation=='order':baseline._checked_official_execution(run,read_json(run/'protocol.json'),terminal)
    else:
        with pytest.raises(ValueError):baseline._checked_official_execution(run,read_json(run/'protocol.json'),terminal)


def test_observed_docker_created_inspection_regression(prepared):
    old,new=prepared;fixtures=Path(__file__).parent/'fixtures'
    previous=read_json(fixtures/'copykat_retry_timeout_inspect.json')[0]
    observed=read_json(fixtures/'copykat_retry_prestart_inspect.json')
    run=new/retry.REGION
    observed['HostConfig']['Binds']=[str(run/'output')+':/work',str(run/'input')+':/input:ro']
    for item in observed['Mounts']:item['Source']=str(run/('input' if item['Destination']=='/input' else 'output'))
    write_json(old/retry.REGION/'container-terminal.json',[previous])
    retry.check_retry_runtime_equivalence(run,read_json(run/'protocol.json'),observed)
    observed['Mounts'][0]['Propagation']='shared'
    with pytest.raises(ValueError,match='mount semantics'):retry.check_retry_runtime_equivalence(run,read_json(run/'protocol.json'),observed)


@pytest.fixture
def created_retry(launcher,monkeypatch):
    module,old,new,commands,item,control=launcher;run=new/retry.REGION
    recovery=new.parent/'control-v2';(recovery/'evidence').mkdir(parents=True)
    monkeypatch.setattr(module,'RECONCILIATION_CONTROL',recovery)
    item['State'].update(Status='created',Running=False,StartedAt='0001-01-01T00:00:00Z',FinishedAt='0001-01-01T00:00:00Z')
    (run/'output').mkdir();(run/'container-id.txt').write_text(item['Id'])
    write_json(run/'command.json',{'container_id':item['Id']})
    receipt={'retry_plan':retry.binding(new/'retry-plan.json'),'container_name':item['Name'][1:]}
    write_json(control/'retry-launch-claim.json',receipt);write_json(run/'launch-claim.json',receipt)
    (control/'evidence').mkdir();write_json(control/'evidence/retry-created-container-inspect.json',[deepcopy(item)])
    required=[new/'retry-plan.json',new/'preparation.json',control/'retry-launch-claim.json',control/'evidence/retry-created-container-inspect.json']
    lineage={'kind':'preserved_unstarted_retry_preparation_v1','status':'confirmed_prestart_framework_failure',
        'retry_container_id':item['Id'],'retry_output_empty':True,'retry_restart_count':0,'retry_state_at_failure':deepcopy(item['State']),
        'files':{str(path):{'sha256':sha256(path),'bytes':path.stat().st_size} for path in required}}
    write_json(recovery/'evidence/prestart-failure-lineage.json',lineage)
    return module,old,new,commands,item,control,recovery


def test_created_preflight_is_read_only_and_normal_resume_cannot_start(created_retry):
    module,old,new,commands,item,control,recovery=created_retry
    before=hashes(new);controls=hashes(recovery)
    assert module.check_created_reconciliation(new)['status']=='verified_created_not_started'
    assert hashes(new)==before and hashes(recovery)==controls
    with pytest.raises(RuntimeError,match='explicit reconciliation'):module.execute_retry(new,resume=True)
    assert not any(command[1] in ('create','start','restart') for command in commands)


def test_explicit_reconciliation_starts_existing_cid_once(created_retry):
    module,old,new,commands,item,control,recovery=created_retry
    oldbefore=hashes(old);oldclaim=sha256(control/'retry-launch-claim.json');localclaim=sha256(new/retry.REGION/'launch-claim.json')
    item['Mounts'].reverse();item['Config']['Env'].reverse();item['HostConfig']['Binds'].reverse()
    assert module.execute_retry(new,reconcile_created=True)['status']=='completed'
    assert [command for command in commands if command[1]=='start']==[['docker','start',item['Id']]]
    assert not any(command[1] in ('create','restart') for command in commands)
    assert hashes(old)==oldbefore and sha256(control/'retry-launch-claim.json')==oldclaim
    assert sha256(new/retry.REGION/'launch-claim.json')==localclaim
    with pytest.raises(ValueError,match='cannot restart'):module.execute_retry(new,reconcile_created=True)
    module.execute_retry(new,resume=True)
    assert len([command for command in commands if command[1]=='start'])==1


@pytest.mark.parametrize('mutation',['output','log','start_record','started_at','finished_at','restart_count','wrong_cid','claimed','lineage_changed'])
def test_created_reconciliation_refuses_used_or_unbound_attempt(created_retry,mutation):
    module,old,new,commands,item,control,recovery=created_retry;run=new/retry.REGION
    if mutation=='output':(run/'output/unexpected.txt').write_text('not empty')
    elif mutation=='log':(run/'inference.log').write_text('already attempted')
    elif mutation=='start_record':write_json(run/'container-start.json',{})
    elif mutation=='started_at':item['State']['StartedAt']='2026-10-14T00:00:00Z'
    elif mutation=='finished_at':item['State']['FinishedAt']='2026-10-14T00:01:00Z'
    elif mutation=='restart_count':item['RestartCount']=1
    elif mutation=='wrong_cid':item['Id']='another-container'
    elif mutation=='claimed':write_json(recovery/'created-container-start-claim.json',{})
    else:(control/'evidence/retry-created-container-inspect.json').write_text('[]')
    with pytest.raises((ValueError,FileExistsError)):module.execute_retry(new,reconcile_created=True)
    assert not any(command[1] in ('create','start','restart') for command in commands)


def test_failed_start_claim_cannot_issue_another_start(created_retry,monkeypatch):
    module,old,new,commands,item,control,recovery=created_retry
    def failed(argv,**kwargs):
        commands.append(argv);raise subprocess.CalledProcessError(1,argv)
    monkeypatch.setattr(module.subprocess,'run',failed)
    with pytest.raises(subprocess.CalledProcessError):module.execute_retry(new,reconcile_created=True)
    assert (recovery/'created-container-start-claim.json').exists()
    with pytest.raises(FileExistsError):module.execute_retry(new,reconcile_created=True)
    assert len([command for command in commands if command[1]=='start'])==1


def test_explicit_freezer_approval_preserves_prior_approval(tmp_path,monkeypatch):
    from bioalgo.autonomous_release import bound_file
    run=tmp_path/'run';run.mkdir();frozen=write_json(run/'source-frozen.json',{})
    write_json(run/'preparation.json',{'frozen_source_sha256':sha256(frozen)})
    prior=write_json(run/'source-code-change-approval.json',{'old':True});prior_hash=sha256(prior)
    current=write_json(run/'source-code-change-approval-prestart-v2.json',{'source_frozen':bound_file(frozen),'previous_review':bound_file(prior),'new':True})
    monkeypatch.setattr(baseline,'selected_runs',lambda *a:([],None))
    def verify(frozen,approval):
        assert approval['new'] is True
        raise RuntimeError('Explicit approval selected')
    monkeypatch.setattr(baseline,'_verify_frozen_baseline_sources',verify)
    with pytest.raises(RuntimeError,match='Explicit approval selected'):
        baseline.freeze_supplemental_baseline(tmp_path,run,tmp_path/'frozen',source_approval=current)
    assert sha256(prior)==prior_hash
    wrong=read_json(current);wrong['previous_review']['sha256']='0'*64;write_json(current,wrong)
    with pytest.raises(ValueError,match='prior approval'):
        baseline.freeze_supplemental_baseline(tmp_path,run,tmp_path/'frozen',source_approval=current)
