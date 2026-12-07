from pathlib import Path
import hashlib
import json
import ast
import numpy as np
import pytest
from bioalgo import copykat_campaign, development_branches as branches, workers
from bioalgo import subclone_partition as part

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT.parents[2]/'external_runs/cna_wgd_agent/studio-20261203T151809Z-75823fe3-parent/stages'

def load(path):
    return json.loads(path.read_bytes())

def test_archived_supplied_case_and_trace(tmp_path):
    wgd = load(AUDIT/'round-003-wgd/complete.json')['result']
    batch = load(AUDIT/'round-003-development/complete.json')['result']
    summary = part.supplied_partition_feedback(wgd, batch)
    assert summary['status'] == 'complete' and summary['planned_cases'] == 24
    final = summary['stages']['final']
    assert (final['matched'], final['predicted'], final['truth'], final['mixed']) == (11,30,72,25)
    proxy = summary['stages']['manual_on_final_assigned']
    assert (proxy['matched'], proxy['predicted'], proxy['truth']) == (63,63,72)
    assert 'proposed' not in summary['stages']
    assert summary['no_cna']['cases'] == summary['no_cna']['planned'] > 0
    c = next(k for k in wgd['panel']['cases'] if k['reference_mode']=='supplied' and k['stratum']=='distributional')
    result = next(k for k in wgd['results'] if k['case_id']==c['id'])
    from bioalgo.artifact_storage import open_array_manifest
    with open_array_manifest(result['application']['prediction']) as (_, pred):
        labels=pred['clone_labels'].tolist()
    log=tmp_path/'process.log'
    vals={'screen':[int(x>=0) for x in labels], 'proposed':[0]*len(labels), 'confirmed':labels}
    log.write_text(''.join('[bioalgo-partition] '+json.dumps(dict(stage=k,labels=v))+'\n' for k,v in vals.items()))
    result=dict(result,application=dict(result['application'],job={'log_path':str(log)}))
    out=part._supplied_case(c,result)
    assert out['confirmed']==out['final'] and out['proposed']['predicted']==1
    assert 'manual_on_reported_screen' in out and 'manual_on_final_assigned' not in out
    assert all('labels' not in summary for summary in out.values())

def test_only_read_development():
    poisoned={'panel':{'split':'qualification','frozen_asset':{'key':'development'}}}
    assert part.supplied_partition_feedback(poisoned, {})=={'status':'unavailable'}

def test_stage_validation(tmp_path):
    log=tmp_path/'log'
    def row(stage,labels):
        return '[bioalgo-partition] '+json.dumps(dict(stage=stage,labels=labels))+'\n'
    log.write_text(row('screen',[0,2])+row('proposed',[0,1])+row('proposed',[1,0])+row('confirmed',[-1,4]))
    assert list(part._stage_labels(log,2))==['confirmed']
    assert part._stage_labels(log,1025)=={}

def test_supplied_alternative_records_are_selectable_and_retained():
    def record(cid, m, p, domain='same', status='passed'):
        sha=hashlib.sha256(cid.encode()).hexdigest()
        final=dict(cases=24, truth=72, matched=m, predicted=p)
        packet=dict(status='complete',planned_cases=24,stages={'final':final},no_cna={})
        profile=dict(candidate_id=cid,code_sha256=sha,domains={'wgd':domain},metrics={'score':{'value':0,'target':1,'direction':'at_least','signed_margin':-1}},supplied_partition=packet)
        return dict(id=cid,code={'sha256':sha},parent_id=None,correctness=status,summary={'development_profile':profile})
    records=[record('best',11,30),record('seed',10,29), record('otherdomain',72,72,'other'),record('unsafe',72,72,status='failed')]
    records+= [record('recent'+str(i),10,29) for i in range(12)]
    book=branches.branch_portfolio(records,'seed')
    assert book['supplied_research_parent']['candidate_id']=='best'
    assert 'best' in book['alternate_parents'] and book['incumbent_id']=='seed'
    assert 'best' in [r['id'] for r in copykat_campaign.archive_context(records,'seed')]
    memory=json.loads(copykat_campaign.round_memory_files([], 'seed',development_records=records)['round_memory.json'])
    assert memory['development_branches']['supplied_research_parent']['candidate_id']=='best'
    assert branches.branch_portfolio(records[1:2]+records[4:],'seed')['supplied_research_parent']['candidate_id']=='seed'

@pytest.mark.parametrize('lane',['parent','denovo'])
def test_priority_and_instrumentation_reach_roles(lane):
    for role in workers._SUPPLIED_ROLE:
        prompt,files=workers.dual_development_context(lane,1,role,'task',{})
        assert 'WITH supplied normal references' in prompt and '[bioalgo-partition]' in prompt
        assert workers._SUPPLIED_ROLE[role] in prompt
        if lane=='denovo':
            assert 'Build an independent supplied-reference tumor screen' in prompt and not files

def test_cached_and_fresh_results_share_diagnostics():
    nodes=ast.parse(Path(copykat_campaign.__file__).read_text())
    measure=next(n for n in ast.walk(nodes) if isinstance(n,ast.FunctionDef) and n.name=='measure')
    calls=[n.func.id for n in ast.walk(measure) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    assert 'measure_cached' in calls and 'supplied_partition_feedback' in calls
