"""Engineering fixtures for actual-input reference validation; not scientific evidence."""
from pathlib import Path
import json
import numpy as np
import pytest
from bioalgo.simulation import generate_world
from bioalgo.copykat_capabilities import prepare_capability_view
from bioalgo.util import read_json,write_json,sha256
from bioalgo.evaluators import validate_bundle,_shared_reference_input
from bioalgo.reference import load_arrays

def fixture(tmp_path):
    world=generate_world(tmp_path/'world',13,'cna',n_spots=24,n_genes=30)
    original=Path(world['observation_manifest'])
    view=Path(prepare_capability_view(original,tmp_path/'view',reference_mode='inferred'))
    om,obs=load_arrays(original)
    inferred=np.zeros(len(obs['spot_ids']),bool)
    inferred[np.flatnonzero(~obs['reference_mask'])[0]]=True
    arrays={key:obs[key] for key in ('spot_ids','section_ids','gene_ids','chromosomes','starts','ends')}
    arrays.update(relative_cna=np.zeros(obs['counts'].shape),callable_mask=obs['count_mask'].copy(),
                  clone_labels=np.full(len(inferred),-1,dtype=np.int64),
                  wgd_clone_ids=np.empty(0,dtype=np.int64),wgd_score=np.empty(0,dtype=float),
                  normal_reference_mask=inferred)
    target=tmp_path/'prediction';target.mkdir()
    np.savez_compressed(target/'prediction.npz',**arrays)
    pm={'schema_version':'1.0','id':'engineering-fixture','observation_id':om['id'],
        'genome_build':om['genome_build'],'signal_units':'log2_relative_expression',
        'interval_convention':'0-based-half-open','arrays_file':'prediction.npz',
        'arrays_sha256':sha256(target/'prediction.npz'),'information_tier':'rna_reference_free',
        'observation_manifest':str(view),'observation_manifest_sha256':sha256(view),'wgd_unit':'clone'}
    prediction=write_json(target/'manifest.json',pm)
    return original,view,Path(prediction),world,om,obs,pm

def test_actual_hidden_input_allows_inferred_references_preserves_scoring_observation(tmp_path):
    original,view,prediction,world,om,obs,pm=fixture(tmp_path)
    result=validate_bundle(original,prediction,world['truth_manifest'])
    np.testing.assert_array_equal(result[1]['reference_mask'],obs['reference_mask'])
    assert result[1]['reference_mask'].any()
    assert not _shared_reference_input(original,om,obs,pm)['reference_mask'].any()
    assert result[3]['normal_reference_mask'].any()

def test_supplied_contract_still_rejects_outside_supplied_set(tmp_path):
    original,view,prediction,world,om,obs,pm=fixture(tmp_path)
    pm.update(information_tier=om.get('information_tier','rna'),observation_manifest=str(original),
              observation_manifest_sha256=sha256(original))
    write_json(prediction,pm)
    with pytest.raises(ValueError,match='subset of the supplied mask'):
        validate_bundle(original,prediction,world['truth_manifest'])

@pytest.mark.parametrize('field',['counts','count_mask','spot_ids','coordinates'])
def test_view_cannot_change_nonreference_arrays_even_with_updated_hashes(tmp_path,field):
    original,view,prediction,world,om,obs,pm=fixture(tmp_path)
    vm=read_json(view);array_path=view.parent/vm['arrays_file']
    with np.load(array_path,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    x=arrays[field].copy()
    if field=='spot_ids':x[0]=x[1]
    elif x.dtype==bool:x.flat[0]=not x.flat[0]
    else:x.flat[0]+=1
    arrays[field]=x
    np.savez_compressed(array_path,**arrays)
    vm['arrays_sha256']=sha256(array_path);write_json(view,vm)
    receipt=read_json(view.parent/'capability-view.json')
    receipt.update(manifest_sha256=sha256(view),arrays_sha256=sha256(array_path))
    write_json(view.parent/'capability-view.json',receipt)
    pm['observation_manifest_sha256']=sha256(view)
    with pytest.raises(ValueError,match='Paired view changed'):
        _shared_reference_input(original,om,obs,pm)

@pytest.mark.parametrize('field',['source_observation_sha256','manifest_sha256','source_arrays_sha256','arrays_sha256',
                                  'source_observation','reference_mode','truth_used','with_image'])
def test_missing_or_tampered_receipt_rejected(tmp_path,field):
    original,view,prediction,world,om,obs,pm=fixture(tmp_path)
    receipt=read_json(view.parent/'capability-view.json');receipt.pop(field)
    write_json(view.parent/'capability-view.json',receipt)
    with pytest.raises(ValueError):_shared_reference_input(original,om,obs,pm)

@pytest.mark.parametrize('defect',['hash','missing_path','nonempty','nonboolean','shape'])
def test_input_identity_and_all_hidden_mask_required(tmp_path,defect):
    original,view,prediction,world,om,obs,pm=fixture(tmp_path)
    if defect=='hash':pm['observation_manifest_sha256']='0'*64
    elif defect=='missing_path':pm.pop('observation_manifest')
    else:
        vm=read_json(view);array_path=view.parent/vm['arrays_file']
        with np.load(array_path,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        if defect=='nonempty':arrays['reference_mask'][0]=True
        elif defect=='nonboolean':arrays['reference_mask']=arrays['reference_mask'].astype(np.int8)
        else:arrays['reference_mask']=arrays['reference_mask'][:,None]
        np.savez_compressed(array_path,**arrays);vm['arrays_sha256']=sha256(array_path);write_json(view,vm)
        receipt=read_json(view.parent/'capability-view.json')
        receipt.update(manifest_sha256=sha256(view),arrays_sha256=sha256(array_path))
        write_json(view.parent/'capability-view.json',receipt);pm['observation_manifest_sha256']=sha256(view)
    with pytest.raises(ValueError):_shared_reference_input(original,om,obs,pm)

def test_same_actual_input_retains_existing_validator(tmp_path):
    original,view,prediction,world,om,obs,pm=fixture(tmp_path)
    vm,va=load_arrays(view)
    assert _shared_reference_input(view,vm,va,pm) is va
    validate_bundle(view,prediction,world['truth_manifest'])

def test_fixed_cna_denominator_and_baseline_remain_original(tmp_path,monkeypatch):
    from bioalgo import copykat_native
    original,view,prediction,world,om,obs,pm=fixture(tmp_path)
    tm,truth=load_arrays(world['truth_manifest'])
    called=[]
    def baseline(path,observation,arrays):
        called.append(str(observation))
        np.testing.assert_array_equal(arrays['reference_mask'],obs['reference_mask'])
        return truth['relative_signal'],np.ones(obs['counts'].shape,bool)
    monkeypatch.setattr(copykat_native,'load_native',baseline)
    score=copykat_native.score_simulation(original,world['truth_manifest'],prediction,original)
    expected=int((obs['count_mask']&~obs['reference_mask'][:,None]).sum())
    assert score['eligible_entries']==score['fixed_domain_entries']==expected
    assert called==[str(original)]
