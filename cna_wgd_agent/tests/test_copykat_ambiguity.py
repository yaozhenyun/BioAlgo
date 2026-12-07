from pathlib import Path
import numpy as np
import pytest

from test_simulation_human import profile
from bioalgo import copykat_ambiguity as audit
from bioalgo.simulation_human import generate_human_nonidentifiable_pair
from bioalgo.util import write_json


def test_coupled_inputs_have_different_wgd_truth_and_detect_tampering(profile,tmp_path):
    worlds=generate_human_nonidentifiable_pair(tmp_path/'world',profile,n_spots=96)
    assert audit.verify_pair(worlds)['different_wgd_truth_verified']
    Path(worlds[1]['observation_manifest']).write_text('{}')
    with pytest.raises(ValueError,match='manifests differ'): audit.verify_pair(worlds)


@pytest.mark.parametrize('inconsistent',[False,True])
def test_ambiguity_failure_is_retained_in_both_family_checks(profile,tmp_path,monkeypatch,inconsistent):
    calls=[]
    def apply(observation,candidate,output,**kwargs):
        output=Path(output); output.mkdir(parents=True)
        calls.append(observation)
        value=1. if inconsistent and len(calls)%2==0 else 0.
        np.savez(output/'pred.npz',relative_cna=np.full((2,3),value),callable_mask=np.ones((2,3),bool))
        write_json(output/'manifest.json',{'arrays_file':'pred.npz'})
        return {'status':'completed','prediction':str(output/'manifest.json')}
    monkeypatch.setattr(audit,'apply_candidate',apply)
    result=audit.audit_ambiguity(tmp_path,profile,{'id':'fixture'},tmp_path/'audit',image='fixture',limits={},timeout=60)
    assert result['status']==('failed' if inconsistent else 'passed')
    assert len(calls)==4
    model=audit.ambiguity_feedback(result)
    assert set(model)==set(audit.FAMILIES)
    assert all('applications' not in row for row in model.values())
