from pathlib import Path
from copy import deepcopy
import json
from bioalgo import partition_pilot as pilot

RUNTIME=Path('/opt/bioalgo/runtime')
ST=RUNTIME.parent/'external_runs/cna_wgd_agent/studio-20261206T060822Z-5ddb1b03-denovo/stages'
def read(path):
    return json.loads(path.read_bytes())

def examples():
    ordinary=read(ST/'round-001-partition-pilot-initial/complete.json')['result']
    control=read(RUNTIME/'launches/dual-executable-control-v110/development-audit/registered-control-initial/result.json')
    return ordinary,control,control['module_comparison']['module']

def test_registered_switch_identified_with_real_same_source_development_receipts():
    ordinary,control,source=examples()
    proof=pilot.registered_route_evidence(ordinary, control, source)
    assert proof['arguments']==['--partition-control']
    assert [proof['switched'][mode]['matched'] for mode in ('supplied','inferred')]==[6,9]
    assert [proof['ordinary'][mode]['matched'] for mode in ('supplied','inferred')]==[0,0]
    assert proof['switched']['transcriptional']['called']==2 and proof['ordinary']['transcriptional']['called']==0
    assert not pilot.validated_default(ordinary,control,source)
    assert pilot.validated_default(control,ordinary,source)
    assert not pilot.registered_route_evidence(None,control,source)

def test_different_program_incomplete_or_unfaithful_control_cannot_rescue_the_default():
    ordinary,control,source=examples()
    bad=deepcopy(control)
    bad['candidate_sha256']='other'
    assert not pilot.registered_route_evidence(ordinary,bad,source)
    assert not pilot.validated_default(ordinary,bad,source)
    bad=deepcopy(control)
    bad['module_comparison']['by_reference']['inferred']['reference_masks_changed']=1
    assert not pilot.registered_route_evidence(ordinary,bad,source)
    assert not pilot.validated_default(ordinary,bad,source)

def test_author_can_replace_registered_default_with_a_verified_development_improvement():
    ordinary,control,source=examples()
    better=deepcopy(ordinary)
    for m in ('supplied','inferred'):
        better[m]=dict(control[m],matched=control[m]['matched']+1)
    better['null']=dict(control['null'])
    better['transcriptional']=dict(control['transcriptional'])
    assert pilot.validated_default(better,control,source)
    better['null']['called']+=1
    assert not pilot.validated_default(better,control,source)

def test_lower_transcriptional_false_positives_can_promote_a_new_default():
    ordinary,control,source=examples()
    for key in ('supplied', 'inferred', 'null', 'transcriptional'):
        ordinary[key]=dict(control[key])
    ordinary['transcriptional']['called']-=1
    assert pilot.validated_default(ordinary,control,source)
    ordinary['inferred']['matched']-=1
    assert not pilot.validated_default(ordinary,control,source)
