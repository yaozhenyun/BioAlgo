"""Cross-run presentation keeps original sealed inputs; no algorithm/model runs."""
from pathlib import Path
from copy import deepcopy
import json,sys
import pytest
sys.path.insert(0,str(Path(__file__).parent))
sys.path.insert(0,'/opt/bioalgo/cna_wgd_agent/tests')
from test_copykat_campaign_flow import framework
from test_copykat_multimodal_campaign import multimodal
from test_supplemental_campaign_flow import supplemental
from test_denovo_campaign import denovo
from bioalgo import copykat_campaign as campaign, supplemental_visualization, copykat_multimodal_runtime
from bioalgo.util import read_json,write_json,sha256,stable_hash
REAL_SUPPLEMENTAL_ADAPTER=supplemental_visualization.supplemental_report_cases
ROOT=Path('/opt/bioalgo')
RECORD=ROOT/'runtime/fixed-evaluations/v1/87f813f61849e12bad7fb6c2218205b8a079511ec0e9089bb81ea7fb70d6a35d.json'

@pytest.mark.parametrize('route',['parent','denovo'])
@pytest.mark.parametrize('rounds',[1,2])
def test_reuse_flows_through_actual_supplemental_identity_guard_and_fresh_report(supplemental,monkeypatch,request,route,rounds):
    f=supplemental
    if route=='denovo':request.getfixturevalue('denovo')
    f.config.update(max_rounds=rounds,fixed_evaluation_cache=str(f.root/'fixed-cache'),execution_error_harness=True)
    original_prepare=campaign.prepare_supplemental_real
    def prepare(*args,**kwargs):
        result=original_prepare(*args,**kwargs)
        result['prepared_sha256']=stable_hash({'output':str(args[2]),'source':result['prepared_sha256']})
        result['cases']=[dict(case,patient_id='FixtureHCC',section_id=case['id'],
                             observation=str(Path(args[2])/'derived.json')) for case in result['cases']]
        return result
    monkeypatch.setattr(campaign,'prepare_supplemental_real',prepare)
    monkeypatch.setattr(supplemental_visualization,'supplemental_report_cases',REAL_SUPPLEMENTAL_ADAPTER)
    original_real=copykat_multimodal_runtime.real_report_cases
    display_inputs=[]
    def real(measured,prepared):
        display_inputs.append(deepcopy(prepared))
        return original_real(measured,prepared)
    monkeypatch.setattr(copykat_multimodal_runtime,'real_report_cases',real)
    first=campaign.run_campaign(f.root,f.config,'display-first')
    assert first['status']==('qualified' if rounds==2 else 'not_qualified'),first
    count=len(f.all_applications);supp_count=len(f.supplemental_calls);first_displays=len(display_inputs)
    f.config['qualification_seed']+=1000
    second=campaign.run_campaign(f.root,f.config,'display-second')
    assert second['status']==first['status'],second
    assert len(f.supplemental_calls)==supp_count,'Cached supplemental candidate must not execute again'
    if rounds==1:assert len(f.all_applications)==count
    original=read_json(f.root/'runs/display-first/stages/real-inputs/complete.json')['result']
    assert all(p==original for p in display_inputs[first_displays:])
    tags=(['seed'] if route=='parent' else [])+['round-%03d'%i for i in range(1,rounds+1)]
    for tag in tags:
        binding=read_json(f.root/'runs/display-second/fixed-evaluations'/(tag+'.json'))
        assert binding['reused'] is True
        assert not (f.root/'runs/display-second/stages'/(tag+'-supplemental-real')).exists()
    if rounds==2:
        assert (f.root/'runs/display-second/stages/round-002-qualification-panel').is_dir()
        assert f.render_calls[-1]['qualification_status']=='qualified'
        replayed=[x for x in f.all_applications[count:] if 'replay-real-' in x['output']]
        assert replayed and all('/display-first/stages/real-inputs/' in x['observation'] for x in replayed)
        assert any(row.get('measurement_phase')=='development' for row in f.render_calls[-1]['real_cases'])

@pytest.mark.parametrize('stage',['real-inputs','supplemental-real-inputs','supplemental-copykat-inputs'])
def test_presentation_rejects_changed_original_preparation_receipt(tmp_path,stage):
    from bioalgo.fixed_evaluation import measurement_inputs
    p=write_json(tmp_path/'stages'/stage/'complete.json',{'result':{'original':'inputs'}})
    record={'origin':{'folder':str(tmp_path)},'receipts':{stage:sha256(p)}}
    result=measurement_inputs(record)
    assert result=={stage:{'original':'inputs'}}
    result[stage]['original']='changed caller'
    assert measurement_inputs(record)=={stage:{'original':'inputs'}}
    write_json(p,{'result':{'forged':'inputs'}})
    with pytest.raises(ValueError,match='preparation receipt changed'):measurement_inputs(record)

def test_actual_cached_seed_presentation_uses_original_manifest_identity():
    from bioalgo.fixed_evaluation import _record,measurement_inputs
    record,_=_record(RECORD)
    before=stable_hash(record)
    original=measurement_inputs(record)
    cached=record['payload']['measurement']
    candidate=record['origin']['candidate']
    new_run=ROOT/'external_runs/cna_wgd_agent/studio-20261111T070725Z-088deb52-parent'
    new_prepared=read_json(new_run/'stages/supplemental-real-inputs/complete.json')['result']
    assert new_prepared['prepared_sha256']!=cached['supplemental']['prepared_sha256']
    with pytest.raises(ValueError,match='measurement identity differs'):
        REAL_SUPPLEMENTAL_ADAPTER(new_prepared,cached['supplemental'],cached['supplemental_copykat'],
            original['supplemental-copykat-inputs'],candidate_sha256=candidate['code_sha256'])
    rows=REAL_SUPPLEMENTAL_ADAPTER(original['supplemental-real-inputs'],cached['supplemental'],
        cached['supplemental_copykat'],original['supplemental-copykat-inputs'],
        candidate_sha256=candidate['code_sha256'])
    assert len([r for r in rows if not r.get('patient_aggregate')])==9
    assert len([r for r in rows if r.get('patient_aggregate')])==5
    assert stable_hash(record)==before
