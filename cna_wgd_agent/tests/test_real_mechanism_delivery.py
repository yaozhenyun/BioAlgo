import json
from bioalgo.copykat_multimodal import real_feedback_view
from bioalgo.copykat_multimodal_runtime import _score
from bioalgo.feedback_paging import feedback_initial_files, restore_feedback

def test_score_collects_both_arms_and_feedback_delivers_rejection(tmp_path,monkeypatch):
    from bioalgo import copykat_multimodal_runtime as runtime
    logs={}
    for mode,changed in [('with_he',4),('without_he',0)]:
        log=tmp_path/(mode+'.log')
        log.write_text('[bioalgo-diagnostic] '+json.dumps({'stage':'intervention','eligible':3,'selected':0,'changed':changed})+'\n')
        logs[mode]={'status':'completed','prediction':'not_used','job':{'log_path':str(log)}}
    monkeypatch.setattr(runtime,'score_partial_real_suite',lambda *args,**kw: {'status':'completed','patients':{'P6':{'status':'completed','candidate':{'PCC':.1}}}})
    prepared={'suite_sha256':'test','sections':{'P6_s':{'patient_id':'P6','pair':{'paired_inputs_verified':True}}}}
    real=_score(tmp_path,'test',prepared,{'P6_s':logs},tmp_path/'score')
    view=real_feedback_view(real)
    diag=view['section_mechanism_diagnostics']['P6_s']
    assert diag['with_he']['stages']==[]
    assert diag['with_he']['rejection_details']=={'changed_exceeds_eligible':1}
    assert diag['without_he']['stages'][0]['changed']==0
    assert str(tmp_path) not in json.dumps(view)
    packet={'real_public_selection':view}
    assert restore_feedback(feedback_initial_files(packet))==packet
    assert view['patients']['P6']['candidate']=={'PCC':.1}

def test_old_real_feedback_does_not_invent_diagnostics():
    assert 'section_mechanism_diagnostics' not in real_feedback_view({'patients':{}})

def test_hostile_diagnostics_and_arms_are_not_forwarded():
    collection={'stages':[{'stage':'intervention','eligible':1,'changed':0}],'rejected_records':0,'raw_log':'private','rejection_details':{'arbitrary':99}}
    real={'section_mechanism_diagnostics':{'../private':{'with_he':collection},'P6_s':{'with_he':collection,'third_arm':{'secret':1}},'P2_s':'private'}}
    result=real_feedback_view(real)['section_mechanism_diagnostics']
    assert set(result)=={'P6_s'}
    assert set(result['P6_s'])=={'with_he','without_he'}
    assert 'private' not in json.dumps(result)
    assert 'arbitrary' not in json.dumps(result)
    assert result['P6_s']['without_he']['status']=='missing'
