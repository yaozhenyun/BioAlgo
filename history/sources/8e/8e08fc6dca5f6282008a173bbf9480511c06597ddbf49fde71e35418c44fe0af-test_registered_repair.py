from hashlib import sha256
import json
from pathlib import Path

import pytest
from bioalgo import partition_specialist as ps
from bioalgo.candidate_submission import registered_partition_repair
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response

ROOT=Path('/opt/bioalgo')
CURRENT=ROOT/'runtime/releases/cna-wgd-reference-recovery-20261206-r2'
LAUNCH=ROOT/'runtime/launches/dual-reference-recovery-20261206-r2'
def read(p):return json.loads(Path(p).read_bytes())
def study_inputs(phase):
    invocation=read(LAUNCH/'launch.json')['invocation']['invocation_id']
    run=read(CURRENT/'state/invocations'/invocation/'manifest.json')['run_prefix']+'-denovo'
    stages=ROOT/'external_runs/cna_wgd_agent'/run/'stages'
    source=read(stages/'round-001-partition-module-8-source/complete.json')['result']
    scored=read(stages/'round-001-partition-module-8-scores/complete.json')['result']
    result=dict(scope='current development',last_source_issue=None,trials=[],
                chosen=dict(head=source,score=scored,measurement_root=scored['measurement_root']))
    step=stages/phase
    workspace=next(step.glob('attempt-*/workers/session*'))
    files={'experiment.json':(workspace/'experiment.json').read_text()}
    path=workspace/'experiment-evidence.json'
    if path.exists():
        files['experiment-evidence.json']=path.read_text()
        registered=read(path)['development_trial']['source_sha256']
        prior=read(stages/'round-001-partition-revision-submission-0/complete.json')['result']
        candidate=next(Path(a['path']) for a in prior['artifacts'] if Path(a['path']).name=='candidate.py')
        assert sha256(candidate.read_bytes()).hexdigest()==registered
        files['candidate.py']=candidate.read_text()
    prompt,files=ps.role_context('developer','Use the approved plan.',files,result)
    return prompt,files,source

def test_registration_binds_production_source_and_approved_experiment():
    p,files,src=study_inputs('round-001-develop-submission-0')
    packet=json.loads(files['partition_control_registration.json'])
    assert p.startswith('Controller registration') and packet['source_sha256']==src['source_sha256']
    assert packet['experiment_sha256']==sha256(files['experiment.json'].encode()).hexdigest()
    assert packet['measurements']['supplied']['matched']==9 and packet['measurements']['inferred']['matched']==7
    assert not packet['paired_complete_program_losses'] and registered_partition_repair(files) is None
    _,files,_=study_inputs('round-001-partition-revision-2-submission-0')
    packet=json.loads(files['partition_control_registration.json'])
    assert {m:(r['standalone'],r['ordinary'],r['alternative']) for m,r in packet['paired_complete_program_losses'].items()}=={'supplied':(9,0,0),'inferred':(7,0,0)}
    assert registered_partition_repair(files)==src['source_sha256']
    assert registered_partition_repair({**files,'experiment.json':'{}'}) is None
    assert registered_partition_repair({**files,'partition_study_source.py':'def partition(x): return x'}) is None

@pytest.mark.parametrize('backend',['native','json_action'])
def test_measured_repair_recovers_with_a_real_registered_source(tmp_path,monkeypatch,backend):
    _,files,head=study_inputs('round-001-partition-revision-2-submission-0')
    provider=provider_for(tmp_path,monkeypatch,request_limit=4)
    marker='# bioalgo-include-partition '+head['source_sha256']
    draft='def independent(obs):\n    return obs\n'
    corrected=draft+'\n'+marker+'\n\ndef run_comparison(obs):\n    return partition(obs)\n'
    calls=[]
    def transport(payload):
        calls.append(1)
        return tool_response(backend,'submit_candidate',dict(candidate_content=draft if len(calls)==1 else corrected,
                             design_content='Independent estimator and a measured same-run comparison.'),str(len(calls)))
    monkeypatch.setattr(provider, '_transport', transport)
    result=DeepAgentsWorker(provider,backend,explicit_submission=True).run(
        'developer','Test the registered comparison.',tmp_path/'workers',
        required_artifacts=['candidate.py','design.md'],initial_files=files)
    assert len(calls)==2
    combined=(Path(result.workspace)/'candidate.py').read_bytes()
    assert files['partition_study_source.py'].encode().rstrip(b'\n') in combined
    assert b'def independent(' in combined and b'return partition(obs)' in combined
    assert result.audit['completion_basis']=='validated_candidate_submission'
