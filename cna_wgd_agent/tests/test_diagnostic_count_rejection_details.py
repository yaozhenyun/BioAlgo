import pytest
from bioalgo.campaign_evidence import _collect_diagnostics, _finish_diagnostic_collection, sanitize_mechanism_diagnostics

@pytest.mark.parametrize('selected,changed,detail', [(4,2,'selected_exceeds_eligible'),(2,4,'changed_exceeds_eligible'),(4,5,'selected_and_changed_exceed_eligible')])
def test_count_relation_rejection_explained_without_admitting_record(selected,changed,detail):
    result=_finish_diagnostic_collection(_collect_diagnostics([{'stage':'intervention','eligible':3,'selected':selected,'changed':changed}]))
    assert result['stages']==[]
    assert result['rejected_records']==1
    assert result['rejection_reasons']=={'invalid_schema':1}
    assert result['rejection_details']=={detail:1}
    assert sanitize_mechanism_diagnostics(result)==result

@pytest.mark.parametrize('extra', [{'surprise':'secret'}, {'threshold':float('nan')}, {'eligible':-2}, {'changed':3.5}, {'changed':1e13}, {'selected':1e13}, {'stage':'untrusted'}])
def test_other_schema_violations_not_misexplained(extra):
    record={'stage':'intervention','eligible':3,'selected':2,'changed':4,**extra}
    result=_collect_diagnostics([record])
    assert result['stages']==[]
    assert 'rejection_details' not in result

def test_valid_and_duplicate_records_keep_previous_semantics():
    record={'stage':'intervention','eligible':3,'selected':2,'changed':3}
    assert _collect_diagnostics([record])['stages']==[record]
    duplicate=_collect_diagnostics([record,record])
    assert duplicate['stages']==[]
    assert duplicate['rejection_reasons']=={'duplicate_identity':2}
    assert 'rejection_details' not in duplicate

def test_historical_reasons_not_invented_and_unknown_fields_discarded():
    historical={'stages':[],'rejected_records':1,'rejection_reasons':{'invalid_schema':1}}
    assert 'rejection_details' not in sanitize_mechanism_diagnostics(historical)
    historical['rejection_details']={'changed_exceeds_eligible':1,'secret_payload':99,'selected_exceeds_eligible':True,'selected_and_changed_exceed_eligible':-1}
    assert sanitize_mechanism_diagnostics(historical)['rejection_details']=={'changed_exceeds_eligible':1}
