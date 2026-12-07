"""Exercise the candidate horizon on ordinary planner/reviewer and revision paths."""
from pathlib import Path
import json,re,sys
import pytest
from bioalgo import copykat_campaign as campaign
from bioalgo.util import read_json,write_json,sha256
from test_copykat_campaign_flow import framework

@pytest.mark.parametrize('limit',[1,2])
def test_horizon_reaches_real_roles(framework,monkeypatch,limit):
    root,cfg,roles,_=framework
    cfg.update(max_rounds=limit,proposal_revision_attempts=1)
    observed=[]
    original=campaign.DeepAgentsWorker.run
    def check(self,role,prompt,output,required_artifacts,initial_files=None,**kw):
        entry=None
        if role=='experiment_manager' or (role=='code_reviewer' and 'candidate.py' not in initial_files):
            match=re.search(r'Candidate attempt (\d+) of (\d+)\. Later candidate attempts in this batch: (\d+)\.',prompt)
            assert match and prompt.count('Later candidate attempts in this batch:')==1
            n,total,later=map(int,match.groups());assert total==limit and later==limit-n
            assert ('This is the final attempt.' in prompt)==(later==0)
            observed.append((role,n))
            entry=role,n
        result=original(self,role,prompt,output,required_artifacts,initial_files=initial_files,**kw)
        if entry==('code_reviewer',1) and observed.count(entry)==1:
            f=Path(result.workspace)/'review.json'
            write_json(f,{'blockers':['Clarify the measurable consequence of this change.'],'recommendations':[]})
            result.artifacts[0]['sha256']=sha256(f)
        return result
    monkeypatch.setattr(campaign.DeepAgentsWorker,'run',check)
    campaign.run_campaign(root,cfg,'fixture-budget-guidance')
    for n in range(1,limit+1):
        assert ('experiment_manager',n) in observed and ('code_reviewer',n) in observed
    assert observed.count(('experiment_manager',1))>=2

def test_measured_and_unmeasured_counts():
    registry={'a':{'facts':{'checks':{'wgd_coverage':False,'real_complete_patients':False,'semantics':True,'control':None}}},
              'b':{'facts':{}}}
    note=campaign.remaining_round_guidance(5,5,registry)
    data=json.loads(note.splitlines()[-1])
    assert data==[{'parent':'a','reported_checks':4,'failed_wgd':1,'failed_other':1,'unresolved_reported':1},
                  {'parent':'b','reported_checks':0,'failed_wgd':0,'failed_other':0,'unresolved_reported':0}]
    assert 'Absent checks are unmeasured.' in note

def test_compact_preserves_bounded_prompt_capacity():
    assert len(campaign.remaining_round_guidance(5,5,{},compact=True)) < 110
    assert 'This is the final attempt.' in campaign.remaining_round_guidance(2,2,{},compact=True)
    assert 'Compare the selected parent' in campaign.remaining_round_guidance(2,2,{})
