"""RNA-identical WGD histories must not produce contradictory RNA predictions."""
from pathlib import Path

import numpy as np

from .autonomous_runtime import Journal
from .autonomous_release import arrays_path, compare_archives
from .copykat_protocol import FAMILIES
from .real_execution import apply_candidate
from .simulation_human import generate_human_nonidentifiable_pair
from .util import read_json, sha256, write_json, redact


def verify_pair(worlds):
    if len(worlds)!=2:
        raise ValueError('Two coupled worlds required')
    manifests=[Path(w['observation_manifest']) for w in worlds]
    if sha256(manifests[0])!=sha256(manifests[1]):
        raise ValueError('Coupled public manifests differ')
    paths=[p.parent/read_json(p)['arrays_file'] for p in manifests]
    if sha256(paths[0])!=sha256(paths[1]):
        raise ValueError('Coupled public observations differ')
    histories=[]
    for world in worlds:
        path=Path(world['truth_manifest'])
        with np.load(path.parent/read_json(path)['arrays_file'],allow_pickle=False) as truth:
            histories.append(truth['wgd_section'])
    if np.array_equal(*histories):
        raise ValueError('Coupled worlds do not differ in historical WGD')
    return {'identical_public_input_sha256':sha256(paths[0]),'different_wgd_truth_verified':True}


def audit_ambiguity(root,profile,candidate,output,*,image,limits,timeout,seed=409001,deadline=None):
    output=Path(output); journal=Journal(output/'families'); checks={}
    for family in FAMILIES:
        if deadline is not None: deadline.remaining()
        def execute(out,family=family):
            worlds=generate_human_nonidentifiable_pair(out/'worlds',profile,seed=seed,
                family=family,split='evaluation',n_spots=96)
            evidence=verify_pair(worlds)
            applications=[]
            for i,w in enumerate(worlds):
                case_timeout=deadline.execution_timeout(timeout) if deadline is not None else timeout
                applications.append(apply_candidate(w['observation_manifest'],candidate,out/('application-'+str(i)),
                    image=image,timeout=case_timeout,execution_limits=limits))
            result={'status':'failed',**evidence,'applications':applications}
            if any(app['status']!='completed' for app in applications):
                result['reason']='Candidate execution failed on coupled RNA inputs'
            else:
                try:
                    compare_archives(*[arrays_path(app['prediction']) for app in applications],
                        keys={'relative_cna','callable_mask'},atol=1e-6)
                    result['status']='passed'
                except ValueError as exc:
                    result['reason']='Inconsistent predictions on identical RNA inputs: '+redact(exc)
            return result
        checks[family]=journal.stage(family,{'candidate':candidate,'profile_sha256':sha256(Path(profile)/'manifest.json'),
            'image':image,'limits':limits,'timeout':timeout,'seed':seed},execute)
    result={'status':'passed' if all(v['status']=='passed' for v in checks.values()) else 'failed',
        'checks':checks,'scope':'Input indistinguishability and repeatability; not historical WGD accuracy'}
    write_json(output/'result.json',result)
    return result


def ambiguity_feedback(result):
    """Only statuses and diagnostic text reach model roles."""
    return {family:{k:v for k,v in row.items() if k in ('status','reason','different_wgd_truth_verified')}
            for family,row in result['checks'].items()}
