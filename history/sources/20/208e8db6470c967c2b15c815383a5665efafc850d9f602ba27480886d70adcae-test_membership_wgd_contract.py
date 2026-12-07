import numpy as np
import pytest
from bioalgo import partition_specialist as ps, wgd_task


def test_full_cli_control_can_keep_memberships_when_wgd_has_no_normal_anchor(monkeypatch):
    labels = np.array([0,0,1,1,-1], dtype=np.int64)
    refs = np.zeros(5,dtype=bool)
    obs = dict(spot_ids=np.arange(5), reference_mask=refs)
    pred = dict(clone_labels=labels, normal_reference_mask=refs, wgd_clone_ids=np.array([0,1]),
                wgd_score=np.array([0.8,0.6]))
    with pytest.raises(ValueError, match='No identified normal references'):
        wgd_task.validate_arrays(obs,pred,dict(wgd_unit='clone'))
    pred['wgd_score'][:] = np.nan
    rows=wgd_task.validate_arrays(obs,pred,dict(wgd_unit='clone'))
    assert [(r['clone_id'],r['assigned_spots'],r['interpretation']) for r in rows]==[(0,2,'unsupported'),(1,2,'unsupported')]
    monkeypatch.setattr(ps,'load_source',lambda head:b'def partition(obs): pass\n')
    chosen=dict(head={'source_sha256':'selected'},score={'results':{'inferred':{'matched':2}}})
    packet=dict(scope='development',last_source_issue=None,trials=[],chosen=chosen)
    prompt,_=ps.role_context('developer','',None,packet)
    assert 'no reported normal spot' in prompt and 'NaN for WGD' in prompt
