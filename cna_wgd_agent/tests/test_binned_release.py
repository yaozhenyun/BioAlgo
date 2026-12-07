"""Compact release receipts using nonexecuting fake jobs, never Docker or model calls."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pytest

from bioalgo import autonomous_release as release
from bioalgo.autonomous_runtime import Journal
from bioalgo.binning import build_gene_bins
from bioalgo.live import assemble_prediction
from bioalgo.util import read_json,write_json,sha256


def _observation(out):
    out.mkdir(parents=True)
    arrays=dict(counts=np.full((3,6),5,dtype=np.int64),count_mask=np.ones((3,6),bool),
        reference_mask=np.array([True,False,False]),chromosomes=np.array(['1']*6),
        starts=np.arange(6)*100,ends=np.arange(6)*100+50,
        spot_ids=np.array(['a','b','c']),section_ids=np.array(['s']*3),gene_ids=np.array(['g'+str(i) for i in range(6)]),
        coordinates=np.zeros((3,2)))
    arrays['count_mask'][2,0]=False
    np.savez_compressed(out/'arrays.npz',**arrays)
    return write_json(out/'manifest.json',{'id':'fixture','origin':'engineering_fixture',
        'arrays_file':'arrays.npz','genome_build':'GRCh38','coordinate_units':'pixel',
        'morphology_kind':'absent','information_tier':'rna_supplied_reference'})


def _application(observation,candidate,out,*,image,timeout,execution_limits):
    out=Path(out);workspace=out/'workspace';output=out/'jobs/candidate/output'
    workspace.mkdir(parents=True);output.mkdir(parents=True)
    shutil.copyfile(candidate['code_artifact'],workspace/'candidate.py')
    with np.load(release.arrays_path(observation)) as obs:
        inp={key:obs[key] for key in release.INPUT_KEYS}
        inp.update(build_gene_bins(obs,candidate['genes_per_bin']))
    np.savez_compressed(workspace/'input.npz',**inp)
    signal=np.array([[.2,np.nan,-.3],[.5,0.,-.5],[.4,.1,-.2]],np.float32)
    calls=np.array([[True,False,True],[True,True,True],[True,True,True]])
    np.savez_compressed(output/'predictions.npz',relative_cna=signal,callable_mask=calls)
    prediction=assemble_prediction(observation,output/'predictions.npz',out/'prediction',candidate['id'],
        output_resolution='bin',genes_per_bin=candidate['genes_per_bin'],origin='runtime_api_generated')
    job={'id':'candidate','status':'completed','exit_code':0,
        'spec':{'environment':{'kind':'docker','image':image,**execution_limits},
            'workspace':str(workspace),'script':'candidate.py','timeout':timeout,
            'args':['--input','{workspace}/input.npz','--output','{output}/predictions.npz',*candidate['arguments']],
            'source_files':[{'path':name,'sha256':sha256(workspace/name)} for name in ('candidate.py','input.npz')]},
        'output_dir':str(output),'command':['docker','run','--network','none','--read-only',
            '--memory',execution_limits['memory_limit'],'--cpus',str(execution_limits['cpu_limit']),
            '--cap-drop','ALL','--security-opt','no-new-privileges','--user','1000:1000',
            '--pids-limit','64','--pull=never','--mount',f'type=bind,source={workspace},target=/work,readonly',
            '--mount',f'type=bind,source={output},target=/output',image],
        'artifacts':[{'path':str(output/'predictions.npz'),'sha256':sha256(output/'predictions.npz')}]}
    job['fingerprint']=hashlib.sha256(json.dumps(job['spec'],sort_keys=True).encode()).hexdigest()
    write_json(output.parent/'job.json',job)
    app={'status':'completed','candidate_sha256':candidate['code_sha256'],'image':image,
        'execution_limits':execution_limits,'api_calls':0,'candidate_origin':candidate['origin'],
        'io_contract':'npz_v1','candidate_arguments':candidate['arguments'],
        'output_resolution':'bin','genes_per_bin':candidate['genes_per_bin'],
        'observation_manifest_sha256':sha256(observation),'input_sha256':sha256(workspace/'input.npz'),
        'prediction':prediction,'job':job}
    write_json(out/'application.json',app)
    return app


@pytest.fixture
def case(tmp_path,monkeypatch):
    from bioalgo import real_execution
    code=tmp_path/'model/candidate.py';code.parent.mkdir();code.write_text('# Explicit nonexecuting test fixture\n')
    candidate={'id':'api-bin','code_artifact':str(code),'code_sha256':sha256(code),
        'origin':'runtime_api_generated','arguments':[],'io_contract':'npz_v1',
        'output_resolution':'bin','genes_per_bin':2}
    image='sha256:'+'a'*64;limits={'cpu_limit':1,'memory_limit':'8g'};timeout=180
    journal=Journal(tmp_path/'stages')
    def original(out):
        obs=_observation(out/'world')
        app=_application(obs,candidate,out/'original',image=image,timeout=timeout,execution_limits=limits)
        return {'seeds':[10001,10002],'rows':[{'candidate':candidate['id'],'seed':10001,'scenario':'cna','failure':None,
            'observation_manifest':str(obs),'prediction':app['prediction'],'application':app}]}
    validation=journal.stage('validation',{'fixture':'compact-release'},original)
    pending=tmp_path/'pending';pending.mkdir();shutil.copyfile(code,pending/'candidate.py')
    inputs=release.prepare_release_inputs(candidate,candidate['code_sha256'],validation,
        tmp_path/'stages/validation/complete.json',tmp_path/'release',image=image,
        execution_limits=limits,timeout_seconds=timeout)
    calls=[]
    def apply(*args,**kwargs):
        calls.append(args);return _application(*args,**kwargs)
    monkeypatch.setattr(real_execution,'apply_candidate',apply)
    return {'inputs':inputs,'pending':pending,'journal':journal,'calls':calls,'validation':validation}


def _verify(case):
    return case['journal'].stage('verification',case['inputs'],
        lambda out:release.verify_staged_release(case['inputs'],case['pending'],out),resume_incomplete=True)


def test_compact_bin_release_replay_preserves_native_shape_and_gene_observation_counts(case):
    result=_verify(case);comparison=result['comparison']
    assert comparison['shape']==[3,3]
    assert comparison['output_resolution']=='bin' and comparison['genes_per_bin']==2
    assert comparison['called_entries']==8
    assert comparison['observed_positive_entries']==17
    assert comparison['observed_positive_called_entries']==15
    assert comparison['called_entry_unit']=='spot_bin'
    assert comparison['observed_positive_entry_unit']=='spot_gene'
    assert len(case['calls'])==1
    assert _verify(case)==result and len(case['calls'])==1
    assert release.verify_release_receipt(case['journal'].folder/'verification/complete.json',
        case['inputs'],package=case['pending'])==result


@pytest.mark.parametrize('mutation',['app_resolution','app_bin_size','candidate_bin_size','canonical_resolution','canonical_bin_size'])
def test_compact_bin_release_rejects_resolution_contract_tampering(case,mutation):
    inputs=deepcopy(case['inputs']);app=deepcopy(case['validation']['rows'][0]['application'])
    if mutation=='app_resolution':app['output_resolution']='gene'
    elif mutation=='app_bin_size':app['genes_per_bin']=3
    elif mutation=='candidate_bin_size':
        inputs['candidate']['genes_per_bin']=3;app['genes_per_bin']=3
    else:
        path=Path(app['prediction']);meta=read_json(path)
        if mutation=='canonical_resolution':meta['output_resolution']='gene'
        else:meta['genes_per_bin']=3
        write_json(path,meta)
    with pytest.raises(ValueError,match='resolution|bin|Bin'):
        release.check_application(app,inputs)


def test_compact_bin_release_recomputes_host_input_membership_after_receipt_rehash(case):
    inputs=case['inputs'];app=deepcopy(case['validation']['rows'][0]['application'])
    workspace=Path(app['job']['spec']['workspace'])
    with np.load(workspace/'input.npz') as data:arrays={key:data[key] for key in data.files}
    arrays['gene_to_bin'][0]=1
    np.savez_compressed(workspace/'input.npz',**arrays)
    app['input_sha256']=sha256(workspace/'input.npz')
    app['job']['spec']['source_files']=[{'path':name,'sha256':sha256(workspace/name)} for name in ('candidate.py','input.npz')]
    app['job']['fingerprint']=hashlib.sha256(json.dumps(app['job']['spec'],sort_keys=True).encode()).hexdigest()
    write_json(Path(app['job']['output_dir']).parent/'job.json',app['job'])
    with pytest.raises(ValueError,match='bin axes differ'):
        release.check_application(app,inputs)


def test_compact_bin_release_rejects_replayed_callmask_change(case,monkeypatch):
    from bioalgo import real_execution
    original=real_execution.apply_candidate
    def changed(*args,**kwargs):
        app=original(*args,**kwargs)
        raw=Path(app['job']['output_dir'])/'predictions.npz'
        with np.load(raw) as data:arrays={key:data[key] for key in data.files}
        arrays['callable_mask'][1,1]=False
        # Canonical raw bytes may be hard-linked; update the binding consistently.
        np.savez_compressed(raw,**arrays)
        canonical=release.arrays_path(app['prediction'])
        if canonical.stat().st_ino!=raw.stat().st_ino:shutil.copyfile(raw,canonical)
        meta=read_json(app['prediction']);meta['arrays_sha256']=sha256(canonical);write_json(app['prediction'],meta)
        app['job']['artifacts'][0]['sha256']=sha256(raw)
        write_json(raw.parent.parent/'job.json',app['job'])
        write_json(Path(args[2])/'application.json',app)
        return app
    monkeypatch.setattr(real_execution,'apply_candidate',changed)
    with pytest.raises(ValueError,match='mismatch'):_verify(case)
    assert not (case['journal'].folder/'verification/complete.json').exists()
    assert len(case['calls'])==1
