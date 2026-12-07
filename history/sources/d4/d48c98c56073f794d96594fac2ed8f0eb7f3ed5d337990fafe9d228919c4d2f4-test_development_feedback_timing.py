
import json
from contextlib import nullcontext
from hashlib import sha256
from types import SimpleNamespace
import pytest
from bioalgo import partition_specialist as ps


def rowset(sup,inf):
    results={}
    for m,n in [('supplied',sup),('inferred',inf)]:
        results[m]={'planned':2,'scored':2,'truth':12,'matched':n,'groups':max(n,1),'called':int(n>0)}
    for m in ('no_cna_supplied','no_cna_inferred','transcriptional_supplied','transcriptional_inferred'):
        results[m]=dict(planned=1,scored=1,truth=0,matched=0,groups=0,called=0)
    return results


@pytest.mark.parametrize('improves',[False,True])
def test_last_budgeted_author_sees_cross_seed_failure_before_submitting(monkeypatch,tmp_path,improves):
    stages=[];prompts=[];checks=[];final={};sources=[]
    panel=[({'seed':91,'observation_manifest':'dev91'},'supplied'),({'seed':92,'observation_manifest':'dev92'},'inferred')]
    monkeypatch.setattr(ps,'reserved_cases',lambda *a:panel)
    def author(provider,out,prompt):
        prompts.append(json.loads(prompt));n=len(prompts)
        path=out/'partition_head.py';data=f'def partition(obs):\n    return {n}\n'.encode();path.write_bytes(data);digest=sha256(data).hexdigest()
        sources.append(digest)
        return dict(status='authored',origin='runtime_api_generated',source_sha256=digest,source_path=str(path),method='fixture',n=n)
    monkeypatch.setattr(ps,'author',author)
    def measure(head,*args,cases=None):
        n=head['n']
        if cases is None:scores=[(1,0),(2,0),(3,1) if improves else (1,0)][n-1]
        else:
            checks.append(n);scores=(0,0) if n==2 else (2,1)
        return dict(results=rowset(*scores),source_sha256=head['source_sha256'],membership_stages={},background={},errors={})
    monkeypatch.setattr(ps,'measure',measure)
    def stage(name,meta,run):
        stages.append(name);out=tmp_path/name;out.mkdir();value=run(out)
        if name.endswith('selected-development-check'):final.update(value)
        return value
    provider=SimpleNamespace(model='fixture',role_budget=lambda *a,**kw:nullcontext())
    r=ps.study('denovo','round-1',provider,stage,lambda n:{},{},{},'test',{},12,None)
    assert len(prompts)==3 and 'seed_disjoint_development' not in prompts[1]
    info=prompts[2]['seed_disjoint_development']
    assert info['source']==sources[1] and info['results']['supplied']['matched']==0
    assert 'observation_manifest' not in json.dumps(info)
    assert stages.index('round-1-partition-module-early-development-check')<stages.index('round-1-partition-module-3-source')
    if improves:
        assert checks==[2,3] and 'reused_from' not in final and r['chosen']['head']['n']==3
    else:
        assert checks==[2] and final['reused_from'].endswith('early-development-check') and r['chosen']['head']['n']==2


def test_incomplete_or_mismatched_development_checks_cannot_be_reused():
    a=[({'observation_manifest':'a'},'supplied')]
    ok=dict(source='a',stage='early',case_identity=[('a','supplied')],measurement={'results':rowset(0,0)})
    assert ps.development_confirmation(ok,{'source_sha256':'a'},a)['reused_from']=='early'
    assert ps.development_confirmation(ok,{'source_sha256':'b'},a) is None
    assert ps.development_confirmation(ok,{'source_sha256':'a'},[({'observation_manifest':'b'},'supplied')]) is None
    ok['measurement']['results']['inferred']['scored']=0
    assert ps.development_confirmation(ok,{'source_sha256':'a'},a) is None


def test_early_feedback_skips_complete_modes_or_exhausted_compute_budget(monkeypatch):
    def check(a,b,remain):
        trial={'score':{'results':rowset(a,b),'execution_seconds':{'supplied':{'maximum':3}}}}
        return ps.early_development_cases(trial,{}, {},SimpleNamespace(remaining=lambda:remain))
    monkeypatch.setattr(ps,'reserved_cases',lambda *a:[({'seed':1,'observation_manifest':'a'},'supplied')])
    assert not check(1,1,60) and not check(0,0,60) and not check(1,0,1)
    assert check(1,0,60)
