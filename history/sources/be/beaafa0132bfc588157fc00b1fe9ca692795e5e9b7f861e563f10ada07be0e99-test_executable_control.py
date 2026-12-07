from hashlib import sha256
import json
from pathlib import Path

import pytest
from bioalgo import partition_specialist as study
from bioalgo import partition_pilot
from bioalgo.candidate_submission import registered_partition_repair
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response

ROOT=Path('/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261206T043819Z-f47a10df-denovo/stages')
def read(p):return json.loads(p.read_bytes())
def session(name):return next((ROOT/name).glob('attempt-*/workers/session_*'))
def data(name):
    w=session(name)
    real=read(w/'partition_control_registration.json');source=real['source_sha256']
    head=next(s for p in ROOT.glob('round-001-partition-module-*-source/complete.json') if (s:=read(p)['result']).get('source_sha256')==source)
    score=next(s for p in ROOT.glob('round-001-partition-module-*-scores/complete.json') if (s:=read(p)['result']).get('source_sha256')==source)
    files={'experiment.json':(w/'experiment.json').read_text()}
    chosen=dict(head=head,score=score,measurement_root=score['measurement_root'])
    return w,files,chosen

def test_repair_evidence_names_both_lost_development_arms():
    w,files,chosen=data('round-001-control-repair-2-submission-0')
    code=sha256((w/'candidate.py').read_bytes()).hexdigest()
    primary=read(ROOT/('round-001-partition-pilot-review-control-'+code)/'complete.json')['result']
    alternate=read(ROOT/('round-001-partition-comparison-review-control-'+code)/'complete.json')['result']
    evidence=read(w/'experiment-evidence.json')
    assert 'missing_module_control' not in evidence
    evidence['missing_module_control']=partition_pilot.missing_module_control(primary,alternate)
    packet=study.registered_development_control(chosen,dict(files,**{'experiment-evidence.json':json.dumps(evidence)}))
    assert packet['require_executable_control']
    assert {k:(r['standalone'],r['ordinary'],r['alternative']) for k,r in packet['paired_complete_program_losses'].items()}=={'supplied':(6,0,0),'inferred':(2,0,0)}

@pytest.mark.parametrize('backend',['native','json_action'])
def test_v109_actual_missing_code_rejected_at_initial_submission(tmp_path,monkeypatch,backend):
    w,files,chosen=data('round-001-develop-submission-0')
    reg=study.registered_development_control(chosen,files)
    source=(w/'partition_study_source.py').read_text()
    files.update({'partition_control_registration.json':json.dumps(reg),'partition_study_source.py':source})
    assert reg['paired_complete_program_losses']=={}
    assert registered_partition_repair(files,accept_initial_control=True)==reg['source_sha256']
    assert registered_partition_repair(dict(files,**{'experiment.json':'{}'}),accept_initial_control=True) is None
    original=(w/'candidate.py').read_text()
    assert source.rstrip() not in original
    directive='# bioalgo-include-partition '+reg['source_sha256']
    restored=directive+'\n\ndef measured_memberships(obs):\n    return partition(obs)\n'
    calls=[]
    def transport(payload):
        calls.append(1)
        if len(calls)==2:
            assert 'registered same-lane module is required' in json.dumps(payload['input'])
        content = original if len(calls)==1 else restored
        return tool_response(backend,'submit_candidate',dict(candidate_content=content,design_content='Test of the executable control source editor.'),str(len(calls)))
    provider=provider_for(tmp_path,monkeypatch,request_limit=4)
    monkeypatch.setattr(provider,'_transport',transport)
    result=DeepAgentsWorker(provider,backend,explicit_submission=True).run('developer','Submit the registered comparison.',tmp_path/'workers',
            required_artifacts=['candidate.py','design.md'],initial_files=files)
    assert len(calls)==2 and result.audit['completion_basis']=='validated_candidate_submission'
    assert source.rstrip() in (Path(result.workspace)/'candidate.py').read_text()

def test_reference_edge_cases_are_available_during_fresh_planning_without_previous_code():
    message,files=study.design_study_context('denovo','code_reviewer','Review.',{},dict(chosen=None))
    assert not files and 'all-zero assay' in message and 'effective reference' in message and 'finite coordinates' in message
