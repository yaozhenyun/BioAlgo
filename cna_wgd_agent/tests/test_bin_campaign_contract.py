"""Bin contracts and bounded semantic probes; no candidate/model/Docker runs."""
import numpy as np
import pytest
from bioalgo import autonomous_semantics as semantics
from bioalgo.binning import build_gene_bins
from bioalgo.binning_contract import campaign_resolution
from bioalgo.copykat_campaign import campaign_candidate_contract
from bioalgo.copykat_protocol import frozen_policy
from bioalgo.copykat_cohort import cohort_policy

@pytest.mark.parametrize('policy', [frozen_policy(), cohort_policy()])
def test_both_campaign_routes_require_bin_contract(policy):
    contract = campaign_candidate_contract(policy, 600)
    assert 'with shapes equal to counts' not in contract
    assert '25 consecutive genes per bin' in contract
    assert 'both parent improvement and de novo' in contract
    assert 'Do not create a full spot-by-gene CNA prediction' in contract
    assert 'gene_to_bin' in contract and 'final partial bin' in contract
    assert 'log2_relative_expression' in contract
    assert 'Frozen scientific scoring domains and thresholds remain unchanged' in contract

@pytest.mark.parametrize('config', [{'output_resolution':'gene'}, {'genes_per_bin':0},
                                  {'genes_per_bin':True}, {'genes_per_bin':2.5}])
def test_new_campaign_resolution_cannot_silently_fallback(config):
    with pytest.raises(ValueError):
        campaign_resolution(config)

def test_resolution_is_shared_and_explicitly_configurable():
    assert campaign_resolution({}) == {'output_resolution':'bin','genes_per_bin':25}
    assert campaign_resolution({'algorithm_route':'denovo','genes_per_bin':50})['genes_per_bin']==50

def arrays():
    return dict(counts=np.array([[3,5,7,11,13],[2,4,6,8,10],[0,0,0,0,0]],dtype=np.int64),
        count_mask=np.array([[True,False,True,True,True],[True,True,True,True,True],[True]*5]),
        gene_ids=np.array(['g4','g2','g1','g3','g5']),
        chromosomes=np.array(['1','1','1','1','2']),starts=np.array([0,0,10,20,0]),
        ends=np.array([5,5,15,25,5]),spot_ids=np.array(['a','b','c']),
        section_ids=np.array(['s']*3),reference_mask=np.array([True,False,False]))

def emit(input_path, output, defect=None):
    with np.load(input_path) as inp:
        mapping=inp['gene_to_bin']; mask=inp['count_mask']; counts=inp['counts']
        size=(len(counts),len(inp['bin_ids']))
        value=np.zeros(size,np.float32); calls=np.zeros(size,bool)
        for b in range(size[1]):
            members=mapping==b
            observed=mask[:,members]
            value[:,b]=(counts[:,members]*observed).sum(axis=1)
            calls[:,b]=observed.any(axis=1)
        calls &= ((counts*mask).sum(axis=1)>0)[:,None]
        if defect=='gene_shape':
            value=np.zeros(counts.shape,np.float32); calls=mask
        if defect=='zero_depth':calls[-1]=True
        if defect=='integer':value=value.astype(int)
        if defect=='nan':value[0,0]=np.nan
        extra={'gene_to_bin':mapping} if defect=='axes' else {}
        np.savez_compressed(output/'predictions.npz',relative_cna=value,callable_mask=calls,**extra)

def test_semantics_compact_bin_projection_permuted_ties_and_missingness(tmp_path):
    original=arrays(); results=[]
    for i,order in enumerate([np.arange(5),np.array([4,3,1,0,2])]):
        data={k:(v[:,order] if k in {'counts','count_mask'} else
                 v[order] if k in semantics.GENE_AXES else v) for k,v in original.items()}
        input_path=semantics._export_transport(tmp_path/str(i),data,{},'npz_v1',
            output_resolution='bin',genes_per_bin=2)
        raw=tmp_path/('raw'+str(i));raw.mkdir();emit(input_path,raw)
        signal,calls,_=semantics._read_prediction(raw,input_path,'npz_v1',data['counts'].shape,{},
            tmp_path,output_resolution='bin',genes_per_bin=2)
        results.append((signal[:,np.argsort(order)],calls[:,np.argsort(order)]))
        with np.load(raw/'predictions.npz') as stored:
            assert stored['relative_cna'].shape==(3,3)
        assert not calls[~data['count_mask']].any()
        assert not calls[-1].any()
    assert np.array_equal(results[0][0],results[1][0])
    assert np.array_equal(results[0][1],results[1][1])

@pytest.mark.parametrize('defect',['gene_shape','zero_depth','integer','nan','axes'])
def test_semantics_rejects_invalid_bin_outputs(tmp_path,defect):
    data=arrays();path=semantics._export_transport(tmp_path/'workspace',data,{},'npz_v1',
        output_resolution='bin',genes_per_bin=2)
    raw=tmp_path/'raw';raw.mkdir();emit(path,raw,defect)
    with pytest.raises(ValueError):
        semantics._read_prediction(raw,path,'npz_v1',data['counts'].shape,{},tmp_path,
            output_resolution='bin',genes_per_bin=2)
