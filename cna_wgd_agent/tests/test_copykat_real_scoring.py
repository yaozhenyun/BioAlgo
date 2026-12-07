import json
import numpy as np
import pandas as pd
import pytest

from bioalgo import copykat_real as scoring
from bioalgo.copykat_protocol import native_metrics


@pytest.fixture
def example(tmp_path,monkeypatch):
    axes={'spot_ids':np.array(['normal','tumor']), 'gene_ids':np.array(['a','b','c']),
          'chromosomes':np.array(['1']*3),'starts':np.array([0,10,20]),'ends':np.array([5,15,25])}
    # Match the actual canonical axis contract.
    assert set(axes)==set(scoring.AXES)
    np.savez(tmp_path/'domain.npz',**axes,rows=[1],cols=[0,1,2],reference_mask=[True,False])
    frame=pd.DataFrame({'Chromosome':['1']*3,'Start':[0,10,20],'End':[5,15,25],
                        'ID':['a','b','c'],'CN_Score':[-.3,0,.4]})
    frame.to_csv(tmp_path/'baseline_profile.tsv',sep='\t',index=False)
    frame.to_csv(tmp_path/'dna_profile.tsv',sep='\t',index=False)
    def mapping(inputs,bin_size):
        profiles=inputs['CN_Profile']
        result=pd.DataFrame({'BinID':['1:0','1:10','1:20'],'Chromosome':['1']*3,
            'Start':[0,10,20],'End':[5,15,25],'GT_Score':[-1.,0.,1.],'GT_Event':[-1,0,1]})
        for key in ('CopyKAT','Candidate'):
            if key in profiles: result[key+'_CN_Score']=profiles[key]['CN_Score'].to_numpy()
        return {'CN_Profile':result}
    aligned=mapping({'CN_Profile':{'CopyKAT':frame}},100000)['CN_Profile']
    aligned.to_csv(tmp_path/'baseline_bins.tsv',sep='\t',index=False)
    (tmp_path/'observation.json').write_text(json.dumps({'id':'sample','genome_build':'GRCh38'}))
    meta={'observation':str(tmp_path/'observation.json'),'CopyKAT':native_metrics([-1,0,1],[-1,0,1],[-.3,0,.4]),
          'bin_size':100000,'spots_eligible':1,'spots_retained':1,'genes_retained':3,'scope':'fixture'}
    domain=tmp_path/'manifest.json'
    domain.write_text(json.dumps(meta))
    monkeypatch.setattr(scoring,'checked_domain',lambda _: (domain,meta))
    monkeypatch.setattr(scoring,'_mapping',lambda _:mapping)
    (tmp_path/'prediction.json').write_text(json.dumps({'arrays_file':'prediction.npz','signal_units':'log2_relative_expression',
        'observation_id':'sample','genome_build':'GRCh38','interval_convention':'0-based-half-open'}))
    data={**axes,'relative_cna':np.array([[0.,0.,0.],[-.4,0.,.5]]),'callable_mask':np.ones((2,3),dtype=bool)}
    def run():
        np.savez(tmp_path/'prediction.npz',**data)
        return scoring.score_real(tmp_path,domain,tmp_path/'prediction.json',tmp_path/'score')
    return data,meta,run


def test_real_scoring_retains_fixed_domain_and_metrics(example):
    _,meta,run=example
    result=run()
    assert result['fixed_domain_verified']
    assert result['CopyKAT']==meta['CopyKAT']
    assert result['candidate']['Macro_AUC']==1
    assert result['full_coverage']==1


def test_dropping_even_one_baseline_call_is_rejected(example):
    data,_,run=example
    data['callable_mask'][1,1]=False
    with pytest.raises(ValueError,match='drops fixed CopyKAT domain'): run()


def test_reordered_prediction_axis_cannot_be_scored_silently(example):
    data,_,run=example
    data['gene_ids']=data['gene_ids'][::-1]
    with pytest.raises(ValueError,match='axes differ'): run()


def test_changed_baseline_auc_is_rejected_even_if_score_tolerance_passes(example):
    _,meta,run=example
    meta['CopyKAT']['Gain_AUC']=.99
    with pytest.raises(ValueError,match='Frozen CopyKAT metric changed'): run()
