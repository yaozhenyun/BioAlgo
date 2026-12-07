import json
import pytest
from bioalgo.campaign_evidence import _collect_diagnostics, _sanitize_diagnostic_collection, _MAX_DIAGNOSTICS

def bad(**kw):
    return dict(stage='intervention', mechanism_id=0, eligible=10, selected=5, changed=12, **kw)

def test_rejection_identity_does_not_contaminate_distinct_accepted_record():
    accepted={'stage':'intervention','eligible':20,'selected':15,'changed':18}
    result=_collect_diagnostics([accepted,bad()])
    assert result['stages']==[accepted]
    assert result['rejected_records']==1
    assert result['count_rejection_records']==[{'stage':'intervention','mechanism_id':0,'reason':'changed_exceeds_eligible','eligible':10,'selected':5,'changed':12}]
    assert result['count_rejection_records_omitted']==0
    clean=_sanitize_diagnostic_collection(result)
    assert _sanitize_diagnostic_collection(clean)==clean
    assert clean['stages']==[accepted]

@pytest.mark.parametrize('update',[{'stage':'../secret'},{'mechanism_id':True},{'mechanism_id':32},{'selected':1.5},{'changed':1e13},{'private':'secret'}])
def test_invalid_or_hostile_records_do_not_gain_identity_details(update):
    record=bad();record.update(update)
    result=_collect_diagnostics([record])
    assert 'count_rejection_records' not in result
    assert result['stages']==[]

def test_historical_aggregate_does_not_invent_identity():
    clean=_sanitize_diagnostic_collection({'stages':[],'rejected_records':1,'rejection_reasons':{'invalid_schema':1},'rejection_details':{'changed_exceeds_eligible':1}})
    assert 'count_rejection_records' not in clean

def test_sanitizer_rejects_forged_reason_and_private_fields():
    detail=_collect_diagnostics([bad()])['count_rejection_records'][0]
    for hostile in [dict(detail,reason='selected_exceeds_eligible'),dict(detail,private='secret'),dict(detail,changed=8)]:
        clean=_sanitize_diagnostic_collection({'stages':[],'count_rejection_records':[hostile]})
        assert 'count_rejection_records' not in clean

def test_bound_and_idempotent_omission():
    collected=_collect_diagnostics([bad()] * (_MAX_DIAGNOSTICS+3))
    assert len(collected['count_rejection_records'])==_MAX_DIAGNOSTICS
    assert collected['count_rejection_records_omitted']==3
    clean=_sanitize_diagnostic_collection(collected)
    assert clean['count_rejection_records_omitted']==3
    assert _sanitize_diagnostic_collection(clean)==clean

def test_both_count_failures_preserve_original_counts():
    record=bad();record['selected']=15
    result=_collect_diagnostics([record])
    assert result['count_rejection_records'][0]['reason']=='selected_and_changed_exceed_eligible'
    assert result['count_rejection_records'][0]['selected']==15
    assert result['stages']==[]


def test_hostile_long_historical_detail_list_reports_truncation():
    detail=_collect_diagnostics([bad()])['count_rejection_records'][0]
    clean=_sanitize_diagnostic_collection({'stages':[],'count_rejection_records':[detail]*(_MAX_DIAGNOSTICS+4)})
    assert len(clean['count_rejection_records'])==_MAX_DIAGNOSTICS
    assert clean['count_rejection_records_omitted']==4
    assert _sanitize_diagnostic_collection(clean)==clean
