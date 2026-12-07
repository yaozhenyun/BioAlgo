"""Small engineering fixtures: compact storage must preserve frozen scientific domains."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bioalgo.binning import build_gene_bins
from bioalgo.live import assemble_prediction
from bioalgo.reference import load_arrays
from bioalgo.util import sha256, write_json


def _prediction(root, observation, axes, values, calls, *, binned, genes_per_bin=2):
    root.mkdir(parents=True)
    raw=root/'raw.npz'
    bins=build_gene_bins(axes,genes_per_bin)
    signal=values if binned else values[:,bins['gene_to_bin']]
    mask=calls if binned else calls[:,bins['gene_to_bin']]
    np.savez_compressed(raw,relative_cna=signal,callable_mask=mask)
    return assemble_prediction(observation,raw,root/'canonical','fixture',origin='orchestration_fixture',
        output_resolution='bin' if binned else 'gene',genes_per_bin=genes_per_bin)


def _simulation_predictions(tmp_path):
    from bioalgo.simulation import generate_world
    world=generate_world(tmp_path/'world',7,'cna',n_spots=24,n_genes=60)
    _,obs=load_arrays(world['observation_manifest'])
    bins=build_gene_bins(obs,5)
    values=np.tile(np.linspace(-.5,.6,len(bins['bin_ids'])),(24,1)).astype(np.float32)
    calls=np.ones(values.shape,bool)
    calls[3,1]=False
    gene=_prediction(tmp_path/'gene',world['observation_manifest'],obs,values,calls,binned=False,genes_per_bin=5)
    compact=_prediction(tmp_path/'bin',world['observation_manifest'],obs,values,calls,binned=True,genes_per_bin=5)
    return world,obs,bins,values,calls,gene,compact


def test_binned_simulation_metrics_match_gene_reference_projection(tmp_path):
    from bioalgo.evaluators import evaluate_bundle,validate_bundle
    world,obs,bins,values,calls,gene,compact=_simulation_predictions(tmp_path)
    checked=validate_bundle(world['observation_manifest'],compact,world['truth_manifest'])
    assert checked[3]['relative_cna'].shape==values.shape
    old=evaluate_bundle(world['observation_manifest'],world['truth_manifest'],gene)
    new=evaluate_bundle(world['observation_manifest'],world['truth_manifest'],compact)
    assert {key:new[key] for key in old}==old
    assert new['prediction_resolution']['unit']=='bin'
    assert new['E1']['n_total']==obs['counts'].size
    with np.load(Path(compact).parent/'predictions.npz') as data:
        assert data['relative_cna'].shape[1]==len(bins['bin_ids'])


def test_binned_copykat_simulation_preserves_fixed_domain_metrics(tmp_path):
    from bioalgo.copykat_native import score_simulation,AXES
    world,obs,bins,values,calls,gene,compact=_simulation_predictions(tmp_path)
    baseline=tmp_path/'baseline';baseline.mkdir()
    scores=(values*.17)[:,bins['gene_to_bin']]
    mask=calls[:,bins['gene_to_bin']]
    np.savez_compressed(baseline/'native.npz',**{key:obs[key] for key in AXES},scores=scores,callable_mask=mask)
    path=write_json(baseline/'manifest.json',{'kind':'copykat_native_baseline','arrays_file':'native.npz',
        'arrays_sha256':sha256(baseline/'native.npz'),'observation_sha256':sha256(world['observation_manifest'])})
    old=score_simulation(world['observation_manifest'],world['truth_manifest'],gene,path)
    new=score_simulation(world['observation_manifest'],world['truth_manifest'],compact,path)
    for key in ('candidate','CopyKAT','fixed_domain_entries','eligible_entries','candidate_called_entries',
                'full_coverage','domain_coverage','negative_rmse','negative_altered_fraction'):
        assert new[key]==old[key]
    assert new['scoring_space']=='fixed_gene_reference_projection'


def _real_fixture(tmp_path,monkeypatch):
    from bioalgo import copykat_real as cr,supplemental_copykat as sr
    from bioalgo.copykat_protocol import native_metrics
    n,g=4,6
    axes={'spot_ids':np.array(['ref','a','b','c']),'section_ids':np.array(['s']*n),
        'gene_ids':np.array(['g'+str(i) for i in range(g)]),'chromosomes':np.array(['1']*g),
        'starts':np.arange(g)*100,'ends':np.arange(g)*100+50}
    count_mask=np.ones((n,g),bool);count_mask[3,0]=False
    obs=write_json(tmp_path/'observation.json',{'id':'fixture','origin':'real','real_data':True,
        'arrays_file':'observations.npz','genome_build':'GRCh38','coordinate_units':'pixel',
        'morphology_kind':'absent','information_tier':'rna_supplied_reference'})
    np.savez_compressed(tmp_path/'observations.npz',**axes,counts=np.ones((n,g),int),count_mask=count_mask,
        reference_mask=np.array([True,False,False,False]),coordinates=np.zeros((n,2)))
    values=np.tile(np.array([-.4,0.,.5]),(n,1));calls=np.ones(values.shape,bool)
    gene=_prediction(tmp_path/'gene',obs,axes,values,calls,binned=False)
    compact=_prediction(tmp_path/'bin',obs,axes,values,calls,binned=True)
    scores=np.repeat([-.3,0.,.4],2)
    profile=pd.DataFrame({'Chromosome':['1']*g,'Start':axes['starts'],'End':axes['ends'],
        'ID':axes['gene_ids'],'CN_Score':scores})
    profile.to_csv(tmp_path/'baseline_profile.tsv',sep='\t',index=False)
    profile.to_csv(tmp_path/'dna_profile.tsv',sep='\t',index=False)
    def mapping(inputs,bin_size):
        profiles=inputs['CN_Profile']
        frame=pd.DataFrame({'BinID':['1:'+str(i) for i in range(g)],'Chromosome':['1']*g,
            'Start':axes['starts'],'End':axes['ends'],'GT_Score':np.repeat([-1.,0.,1.],2),'GT_Event':np.repeat([-1,0,1],2)})
        for method in ('CopyKAT','Candidate'):
            if method in profiles:frame[method+'_CN_Score']=profiles[method]['CN_Score'].to_numpy()
        return {'CN_Profile':frame}
    frozen=mapping({'CN_Profile':{'CopyKAT':profile}},100000)['CN_Profile']
    frozen.to_csv(tmp_path/'baseline_bins.tsv',sep='\t',index=False)
    np.savez_compressed(tmp_path/'domain.npz',**{key:axes[key] for key in cr.AXES},rows=[1,2],cols=np.arange(g),
        reference_mask=np.array([True,False,False,False]))
    metrics=native_metrics(frozen.GT_Score,frozen.GT_Event,scores)
    meta={'observation':str(obs),'CopyKAT':metrics,'bin_size':100000,'spots_eligible':3,
        'spots_retained':2,'genes_retained':g,'scope':'engineering fixture'}
    domain=write_json(tmp_path/'domain.json',meta)
    monkeypatch.setattr(cr,'checked_domain',lambda _:(domain,meta))
    monkeypatch.setattr(cr,'_mapping',lambda _:mapping)
    region={'observation':{'path':str(obs)},'input_shape':[n,g],
        'files':{name:{'path':str(tmp_path/name)} for name in ('domain.npz','baseline_profile.tsv','dna_profile.tsv','baseline_bins.tsv')},
        'CopyKAT':metrics,'dataset_id':'fixture','patient_id':'p','section_id':'s'}
    monkeypatch.setattr(sr,'_verified_upstream',lambda _:None)
    monkeypatch.setattr(sr,'reference_bins',lambda *a:(None,None))
    monkeypatch.setattr(sr,'align_total_copy',lambda gt,frames,bins:mapping({'CN_Profile':frames},100000))
    return obs,axes,values,calls,gene,compact,domain,region


def test_binned_real_copykat_preserves_frozen_domain_and_metrics(tmp_path,monkeypatch):
    from bioalgo import copykat_real as cr,binning
    obs,axes,values,calls,gene,compact,domain,region=_real_fixture(tmp_path,monkeypatch)
    old=cr.score_real(tmp_path,domain,gene,tmp_path/'old-score')
    reader=binning.project_gene_block;reads=[]
    def bounded(meta,pred,rows,genes,**kwargs):
        reads.append((len(rows),len(genes),pred['relative_cna'].shape))
        assert len(rows)<=128
        assert pred['relative_cna'].shape==(4,3)
        return reader(meta,pred,rows,genes,**kwargs)
    monkeypatch.setattr(binning,'project_gene_block',bounded)
    new=cr.score_real(tmp_path,domain,compact,tmp_path/'new-score')
    for key in ('candidate','CopyKAT','fixed_domain_verified','domain_coverage','full_coverage','bins'):
        assert new[key]==old[key]
    assert reads and new['output_resolution']=='bin'
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/'old-score/aligned_cn.tsv',sep='\t'),
                            pd.read_csv(tmp_path/'new-score/aligned_cn.tsv',sep='\t'))


def test_binned_supplemental_copykat_preserves_frozen_domain_and_metrics(tmp_path,monkeypatch):
    from bioalgo import supplemental_copykat as sr
    obs,axes,values,calls,gene,compact,domain,region=_real_fixture(tmp_path,monkeypatch)
    # Supplemental contract is GRCh37; change the fixture declarations consistently.
    for path in (obs,Path(gene),Path(compact)):
        meta=json.loads(path.read_text());meta['genome_build']='GRCh37';write_json(path,meta)
    old=sr._score_region(tmp_path,region,gene)
    new=sr._score_region(tmp_path,region,compact)
    for key in ('candidate','CopyKAT','fixed_domain_verified','domain_coverage','full_coverage','bins'):
        assert new[key]==old[key]
    assert new['scoring_space']=='fixed_gene_reference_projection'


def test_binned_real_dropped_fixed_domain_call_is_rejected(tmp_path,monkeypatch):
    from bioalgo import copykat_real as cr
    obs,axes,values,calls,gene,compact,domain,region=_real_fixture(tmp_path,monkeypatch)
    calls[1,1]=False
    dropped=_prediction(tmp_path/'dropped',obs,axes,values,calls,binned=True)
    with pytest.raises(ValueError,match='drops fixed CopyKAT domain'):
        cr.score_real(tmp_path,domain,dropped,tmp_path/'bad-score')


def test_binned_real_export_uses_native_bins_and_original_spot_denominator(tmp_path,monkeypatch):
    from bioalgo.real_benchmark import export_profile
    obs,axes,values,calls,gene,compact,domain,region=_real_fixture(tmp_path,monkeypatch)
    with np.load(tmp_path/'observations.npz') as source:data={key:source[key] for key in source.files}
    data['count_mask'][1,2:4]=False
    data['count_mask'][2:,4:6]=False
    np.savez_compressed(tmp_path/'observations.npz',**data)
    # Reassemble after fixture observation mutation so axis/provenance receipts remain coherent.
    values[:]=[[999,999,999],[1,2,3],[5,6,7],[9,10,11]]
    calls[1,1]=False;calls[2:,2]=False
    compact=_prediction(tmp_path/'export-bin',obs,axes,values,calls,binned=True)
    result=export_profile(obs,compact,tmp_path/'export',patient_id='p',section_id='s',minimum_call_fraction=.3)
    frame=pd.read_csv(tmp_path/'export/profile.tsv',sep='\t')
    assert result['output_resolution']=='bin' and result['bins_total']==3
    assert result['genes_total']==6 and result['spots_eligible']==3
    assert frame.N_Called.tolist()==[3,2,1]
    assert frame.N_Eligible.tolist()==[3,3,3]
    assert frame.CN_Score.tolist()==[5.,8.,3.]
    assert frame.N_Genes.tolist()==[2,2,2]
    coverage=pd.read_csv(tmp_path/'export/gene_coverage.tsv',sep='\t')
    assert coverage.N_Called.tolist()==[2,3,2,2,1,1]
    assert 'CN_Score' not in coverage
    assert result['gene_coverage_sha256']==sha256(tmp_path/'export/gene_coverage.tsv')


def test_binned_real_data_cannot_enter_simulation_projection(tmp_path,monkeypatch):
    from bioalgo.evaluators import evaluate_bundle
    world,obs,bins,values,calls,gene,compact=_simulation_predictions(tmp_path)
    path=Path(world['observation_manifest']);meta=json.loads(path.read_text())
    meta.update(origin='real',real_data=True);write_json(path,meta)
    with pytest.raises(ValueError,match='restricted to bounded simulations'):
        evaluate_bundle(path,world['truth_manifest'],compact)


def test_binned_visualization_streams_compact_columns_without_expansion(tmp_path,monkeypatch):
    from bioalgo import round_visualization as rv
    obs,axes,values,calls,gene,compact,domain,region=_real_fixture(tmp_path,monkeypatch)
    rows=np.array([1,3]);cols=np.array([0,1,2,4,5]);shapes=[]
    sampler=rv._sample_matrix
    def checked(archive,key,r,c,shape):
        shapes.append(shape)
        assert shape==(4,3)
        return sampler(archive,key,r,c,shape)
    monkeypatch.setattr(rv,'_sample_matrix',checked)
    sampled=rv._prediction_view(compact,axes,rows,cols)
    np.testing.assert_array_equal(sampled,values[np.ix_(rows,cols//2)])
    assert len(shapes)==2


@pytest.mark.parametrize('scorer',['primary','supplemental'])
def test_binned_fixed_domain_rejects_unassayed_member_even_when_bin_is_called(tmp_path,monkeypatch,scorer):
    from bioalgo import copykat_real as cr,supplemental_copykat as sr
    obs,axes,values,calls,gene,compact,domain,region=_real_fixture(tmp_path,monkeypatch)
    with np.load(tmp_path/'observations.npz') as source:data={key:source[key] for key in source.files}
    # Bin 0 is callable and its other gene was assayed. The required frozen
    # gene 0 at spot 1 was not, so projecting the bin must not invent coverage.
    data['count_mask'][1,0]=False
    np.savez_compressed(tmp_path/'observations.npz',**data)
    if scorer=='supplemental':
        for path in (obs,Path(compact)):
            meta=json.loads(path.read_text());meta['genome_build']='GRCh37';write_json(path,meta)
        with pytest.raises(ValueError,match='frozen CopyKAT domain'):
            sr._score_region(tmp_path,region,compact)
    else:
        with pytest.raises(ValueError,match='drops fixed CopyKAT domain'):
            cr.score_real(tmp_path,domain,compact,tmp_path/'missing-member-score')


@pytest.mark.parametrize('defect',['unassayed_bin','zero_depth','only_unassayed_positive_counts'])
def test_binned_validation_rejects_calls_without_observed_support(tmp_path,monkeypatch,defect):
    obs,axes,values,calls,gene,compact,domain,region=_real_fixture(tmp_path,monkeypatch)
    with np.load(tmp_path/'observations.npz') as source:data={key:source[key] for key in source.files}
    if defect=='unassayed_bin':data['count_mask'][1,:2]=False
    elif defect=='zero_depth':data['counts'][1]=0
    else:
        data['counts'][1]=0;data['counts'][1,0]=5;data['count_mask'][1,0]=False
    np.savez_compressed(tmp_path/'observations.npz',**data)
    with pytest.raises(ValueError,match='assayed member and positive observed spot depth'):
        _prediction(tmp_path/'invalid-support',obs,axes,values,calls,binned=True)
    # Historical gene contract remains readable with the original validation policy.
    _prediction(tmp_path/'legacy-support',obs,axes,values,calls,binned=False)


def test_binned_supplemental_feedback_labels_callability_unit(tmp_path):
    from bioalgo.supplemental_real import _public_score
    case={'id':'fixture','patient_id':'p','section_id':'s'}
    app={'status':'completed','output_resolution':'bin','genes_per_bin':25,
        'validation':{'n_callable':6,'n_entries':10,'entry_unit':'spot_by_bin','performance_comparison_eligible':True}}
    result=_public_score(case,app,{'status':'not_scored'},profile={'output_resolution':'bin','bins_total':5,
        'bins_retained':3,'genes_total':100,'genes_retained':60,'genes_with_profile_call_coverage':60})
    assert result['callability']['entry_unit']=='spot_by_bin'
    assert result['full_input_call_fraction_unit']=='spot_by_bin'
    assert result['output_resolution']=='bin' and result['genes_per_bin']==25
    assert result['profile_coverage']['genes_retained']==60
    assert result['profile_coverage']['bins_retained']==3
