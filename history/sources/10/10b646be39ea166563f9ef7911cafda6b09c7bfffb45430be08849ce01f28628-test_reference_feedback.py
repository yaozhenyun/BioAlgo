import numpy as np
from bioalgo import partition_specialist as ps

def test_new_public_donor_and_true_donor_clone_report_separately():
    labels=np.array([-1, 2, -1, -1, 2])
    reported=np.array([True, False, True, False, False])
    donors=np.array([True, True, False, False, False])
    issue=ps.supplied_reference_violation(labels,reported,donors)
    assert issue['extra_reported_normals']==issue['supplied_spots_in_clones']==1
    assert issue['groups_in_unmodified_labels']==1

def test_additional_background_spots_need_no_public_normal_status():
    labels=np.array([-1,-1,-1,7])
    report=np.array([True,False,False,False])
    donors=np.array([True,True,False,False])
    assert ps.supplied_reference_violation(labels,report,donors) is None
    assert ps.supplied_reference_violation(labels,report,np.zeros(4,dtype=bool)) is None

def test_invalid_reference_diagnostics_do_not_supply_an_election_score(tmp_path,monkeypatch):
    source=b'def partition(obs): pass\n'
    monkeypatch.setattr(ps,'load_source',lambda h:source)
    def run(*args):
        return {'status':'invalid_output','error':'donor mask','reference_contract':{
            'cases':1,'groups_in_unmodified_labels':2,'extra_reported_normals':5,'supplied_spots_in_clones':0,
            'mask_only_cases_with_truth':1,'mask_only_label_matches':2,'mask_only_truth':3}}
    monkeypatch.setattr(ps,'run_case',run)
    result=ps.measure({'source_sha256':'a'*64},{},{},tmp_path,'image',{},60,cases=[({},'supplied'),({},'supplied')])
    assert result['results']['supplied']==dict(planned=2,scored=0,matched=0,truth=0,groups=0,called=0)
    assert result['reference_contract']['supplied']['mask_only_label_matches']==4
    assert result['reference_contract']['supplied']['extra_reported_normals']==10
    assert ps.score_study(result) is None
