from pathlib import Path
import json

import numpy as np
import pytest

from bioalgo import subclone_partition as sc


def manifest(root, name, arrays, **metadata):
    folder = root/name
    folder.mkdir()
    np.savez(folder/'data.npz', **arrays)
    m = {'arrays_file':'data.npz','arrays_sha256':sc.sha256(folder/'data.npz'),**metadata}
    path=folder/'manifest.json'
    path.write_text(json.dumps(m))
    return path


def test_registered_comparison(tmp_path, monkeypatch):
    ids=np.array(['s3','s1','s2','s4','s5','s6','s7'])
    coordinates=np.column_stack((np.arange(7),[0,1,0,1,0,1,0]))
    obs=manifest(tmp_path,'obs',{'spot_ids':ids,'coordinates':coordinates,
                 'section_ids':np.array(['A']*4+['B']*3),'spatial_valid_mask':[True]*6+[False]},id='world')
    digest=sc.sha256(obs)
    truth=manifest(tmp_path,'truth',{'spot_ids':ids,'clone_labels':[3,3,5,5,0,5,0],
                    'pure_mask':[True]*5+[False,True]}, observation_id='world',origin='simulation')
    def output(name, labels):
        return manifest(tmp_path,name,{'spot_ids':ids[::-1], 'clone_labels':labels[::-1]},
                        observation_manifest_sha256=digest)
    now=output('now', np.array([71,71,39,39,-1,-1,-1]))
    parent=output('parent',np.array([5,5,3,3,-1,-1,-1]))
    cp=manifest(tmp_path,'copykat',{'spot_ids':ids[:5], 'subclone_labels':['Y','Y','X','X','unassigned']},
                observation_sha256=digest)
    c={'id':'case','observation_manifest':obs,'prediction':now,'truth_manifest':truth,'baseline':cp}
    # Two parents share a case ID. Only the true code version may supply the parent panel.
    source_index={('actual','a1'):sc.sources([('simulation',dict(c,prediction=parent))]),
                  ('incumbent','b2'):sc.sources([('simulation',c)])}
    records=[{'id':n,'code':{'sha256':h}} for n,h in source_index]
    sources=sc.parent_outputs('actual',records,source_index)
    from bioalgo.round_visualization import _plt
    original = _plt().subplots
    shape = []
    def recording_subplots(rows, cols, **kwargs):
        shape.append((rows,cols))
        return original(rows, cols, **kwargs)
    monkeypatch.setattr(_plt(), 'subplots', recording_subplots)
    figures=sc.render_cases(tmp_path/'fig',[('simulation',c)],sources,candidate_id='now',parent_id='actual')
    f,=figures['figure_inventory']
    assert (tmp_path/'fig'/f['file']).is_file()
    assert shape == [(1,3)]
    assert f['panel_states']==dict.fromkeys(('ground_truth','candidate','parent'),'rendered')
    assert 'copykat' not in str(f).lower()
    assert f['parent_id']=='actual' and f['plotted_spots']==6 and f['spot_count']==7
    colors=f['color_alignment']
    assert colors['ground_truth']['3']==colors['candidate']['71']==colors['parent']['5']
    assert colors['ground_truth']['5']==colors['candidate']['39']==colors['parent']['3']
    assert sc.parent_outputs('actual',records,{('actual','wrong-hash'):sources})=={}


def test_domain_and_missing_modes(tmp_path):
    ids=np.array(['a','b','c','d'])
    obs=manifest(tmp_path,'obs',{'spot_ids':ids,'coordinates':np.eye(4,2)},id='real')
    digest=sc.sha256(obs)
    pred=manifest(tmp_path,'pred',{'spot_ids':ids,'clone_labels':np.full(4,-1)},observation_manifest_sha256=digest)
    cp=manifest(tmp_path,'native',{'spot_ids':ids, 'clone_labels':['diploid','aneuploid']*2})
    wrong=manifest(tmp_path,'other',{'spot_ids':ids,'clone_labels':np.arange(4)}, observation_manifest_sha256='other')
    c={'id':'case','observation_manifest':obs,'prediction':pred,'baseline':cp}
    r=sc.render_cases(tmp_path/'plots',[('real',c)],[('real',dict(c,prediction=wrong))],candidate_id='now',parent_id='earlier')
    f,=r['figure_inventory']
    assert f['panel_states']=={'ground_truth':'unavailable','candidate':'rendered','parent':'unavailable'}
    assert 'copykat' not in f['panel_reasons']
    assert not f['color_alignment']['candidate']
    for names in [['a','a','b','c'],['a','b','c','e']]:
        with pytest.raises(ValueError):
            sc._align(names,np.arange(4),ids)
    assert sc.sources([('real',dict(c,prediction=tmp_path/'absent'))])=={}

