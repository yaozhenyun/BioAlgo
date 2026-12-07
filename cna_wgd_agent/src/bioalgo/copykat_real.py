"""Fixed-domain patient-level DNA comparison against native official CopyKAT.

Freeze bins and retained spots BEFORE any candidate is scored. Bulk DNA never
becomes per-spot truth. Candidate prediction units remain log2-relative RNA.
"""
from pathlib import Path
import importlib
import json

import numpy as np
import pandas as pd

from .copykat_native import AXES, load_native
from .copykat_protocol import native_metrics
from .observations import ObservationReader
from .real_benchmark import upstream, checked_facets_truth
from .util import sha256, write_json


def _mapping(root):
    upstream(root)
    return importlib.import_module('st_cnabench.evaluate.tasks.cna_profile.mapping').run_mapping


def _metrics(frame,column):
    return native_metrics(frame['GT_Score'].to_numpy(),frame['GT_Event'].to_numpy(),frame[column].to_numpy())


def freeze_real_domain(root,observation,baseline,truth,output, *, scope=None, portable=False):
    observation,baseline,truth,output=map(lambda p:Path(p).resolve(),(observation,baseline,truth,output))
    with ObservationReader(observation) as reader:
        axes={k:reader.axes[k] for k in AXES}
        reference=reader.axes['reference_mask']
        n,g=reader.shape
    scores,mask=load_native(baseline,observation,axes)
    rows=np.flatnonzero(mask.any(axis=1)&~reference)
    cols=np.flatnonzero(mask.any(axis=0))
    if not len(rows) or not len(cols) or not mask[np.ix_(rows,cols)].all():
        raise ValueError('Fixed CopyKAT domain must have a complete rectangular spot/gene population')
    profile=pd.DataFrame({'Chromosome':axes['chromosomes'][cols].astype(str),
        'Start':axes['starts'][cols],'End':axes['ends'][cols],'ID':axes['gene_ids'][cols],
        'CN_Score':scores[np.ix_(rows,cols)].mean(axis=0)})
    del scores,mask
    output.mkdir(parents=True,exist_ok=False)
    mapping=_mapping(root)
    GTLoader=importlib.import_module('st_cnabench.evaluate.loaders.gt').GTLoader
    _,truth_file=checked_facets_truth(truth,require_minor=False)
    gt=GTLoader('cna_profile','GT',str(truth_file.parent),str(output)).extract_cna_profile(str(truth_file)).drop(columns=['LOH_Status'])
    aligned=mapping({'CN_Profile':{'GT':gt,'CopyKAT':profile}},bin_size=100000)['CN_Profile']
    if aligned.empty or not aligned['BinID'].is_unique: raise ValueError('Empty/duplicate frozen DNA bins')
    profile.to_csv(output/'baseline_profile.tsv',sep='\t',index=False)
    gt.to_csv(output/'dna_profile.tsv',sep='\t',index=False)
    aligned.to_csv(output/'baseline_bins.tsv',sep='\t',index=False)
    np.savez_compressed(output/'domain.npz',rows=rows,cols=cols,**axes,reference_mask=reference)
    result={'kind':'frozen_copykat_dna_domain','observation':str(observation),'observation_sha256':sha256(observation),
        'baseline_manifest':str(baseline),'baseline_manifest_sha256':sha256(baseline),
        'truth_manifest':str(truth),'truth_manifest_sha256':sha256(truth),'truth_array_sha256':sha256(truth_file),
        'bin_size':100000,'spots_input':n,'genes_input':g,'spots_eligible':int((~reference).sum()),
        'spots_retained':len(rows),'genes_retained':len(cols),'bins':len(aligned),
        'CopyKAT':_metrics(aligned,'CopyKAT_CN_Score'),
        'scope':scope or 'Public patient-level bulk-DNA benchmark selection, not spot DNA or independent patient validation',
        'files':{p.name:sha256(p) for p in output.iterdir() if p.is_file()}}
    if portable:
        import os
        result['path_policy']='domain_relative_v1'
        for key in ('observation','baseline_manifest','truth_manifest'):
            result[key]=Path(os.path.relpath(result[key],output)).as_posix()
    write_json(output/'manifest.json',result)
    return str(output/'manifest.json')


def checked_domain(path):
    path=Path(path).resolve()
    from .frozen_assets import load_asset_manifest
    meta,resolve=load_asset_manifest(path,'real_domain')
    if meta.get('kind')!='frozen_copykat_dna_domain': raise ValueError('Wrong real-domain type')
    for name,digest in meta['files'].items():
        file=(path.parent/name).resolve()
        if not file.is_relative_to(path.parent) or sha256(file)!=digest: raise ValueError('DNA domain artifact changed')
    for name in ('observation','baseline_manifest','truth_manifest'):
        meta[name]=str((path.parent/meta[name]).resolve() if meta.get('path_policy')=='domain_relative_v1' else resolve(meta[name]))
        if sha256(meta[name])!=meta[name+'_sha256']: raise ValueError('DNA domain source changed: '+name)
    native_manifest=Path(meta['baseline_manifest'])
    native=json.loads(native_manifest.read_text())
    native_file=(native_manifest.parent/native['arrays_file']).resolve()
    if (not native_file.is_relative_to(native_manifest.parent) or sha256(native_file)!=native['arrays_sha256']):
        raise ValueError('Frozen native CopyKAT arrays changed')
    _,truth_file=checked_facets_truth(meta['truth_manifest'],require_minor=False)
    if sha256(truth_file)!=meta['truth_array_sha256']: raise ValueError('DNA source array changed')
    return path,meta


def score_real(root,domain,prediction,output):
    domain,meta=checked_domain(domain)
    prediction,output=Path(prediction).resolve(),Path(output).resolve()
    pm=json.loads(prediction.read_text())
    obsmeta=json.loads(Path(meta['observation']).read_text())
    if pm.get('signal_units')!='log2_relative_expression' or pm.get('observation_id')!=obsmeta['id']:
        raise ValueError('Candidate prediction units/identity mismatch')
    if pm.get('genome_build')!=obsmeta['genome_build'] or pm.get('interval_convention')!='0-based-half-open':
        raise ValueError('Candidate genomic conventions differ')
    arrays=(prediction.parent/pm['arrays_file']).resolve()
    if not arrays.is_relative_to(prediction.parent): raise ValueError('Prediction path escapes manifest directory')
    if pm.get('arrays_sha256') and sha256(arrays)!=pm['arrays_sha256']: raise ValueError('Prediction hash mismatch')
    from .artifact_storage import open_array_manifest
    with np.load(domain.parent/'domain.npz',allow_pickle=False) as frozen, open_array_manifest(prediction) as (_, pred):
        for key in AXES:
            if not np.array_equal(frozen[key],pred[key]): raise ValueError('Prediction axes differ: '+key)
        from .binning import is_binned_prediction, validate_bin_axes, project_gene_block
        binned=is_binned_prediction(pm)
        if binned:validate_bin_axes(pred,pm.get('genes_per_bin',25))
        shape=(len(frozen['spot_ids']),len(frozen['gene_ids']))
        values,called=pred['relative_cna'],pred['callable_mask']
        output_shape=(shape[0],len(pred['bin_ids'])) if binned else shape
        if values.shape!=output_shape or called.shape!=output_shape or called.dtype!=bool or not np.isfinite(values[called]).all():
            raise ValueError('Invalid candidate calls')
        rows,cols=frozen['rows'],frozen['cols']
        if binned:
            view={'relative_cna':values,'callable_mask':called,'gene_ids':pred['gene_ids'],
                  'spot_ids':pred['spot_ids'],'gene_to_bin':pred['gene_to_bin']}
            sums=np.zeros(len(cols),np.float64)
            valid_entries=eligible_entries=0
            block_size=max(1,min(128,4_000_000//max(1,shape[1])))
            with ObservationReader(meta['observation']) as source:
                for start in range(0,len(rows),block_size):
                    rr=rows[start:start+block_size]
                    observed=np.stack([source.read_mask(int(row),int(row)+1)[0,cols] for row in rr])
                    vv,cc=project_gene_block(pm,view,rr,cols,count_mask=observed)
                    if not cc.all():raise ValueError('Candidate drops fixed CopyKAT domain')
                    sums+=vv.sum(axis=0,dtype=np.float64)
                means=sums/len(rows)
                for start in range(0,shape[0],block_size):
                    stop=min(start+block_size,shape[0])
                    eligible=source.read_mask(start,stop)&~source.axes['reference_mask'][start:stop,None]
                    _,cc=project_gene_block(pm,view,np.arange(start,stop),np.arange(shape[1]),count_mask=eligible)
                    valid_entries+=int(cc.sum());eligible_entries+=int(eligible.sum())
            if not eligible_entries:raise ValueError('Empty eligible input')
            full_coverage=valid_entries/eligible_entries
        else:
            if not called[np.ix_(rows,cols)].all(): raise ValueError('Candidate drops fixed CopyKAT domain')
            means=values[np.ix_(rows,cols)].mean(axis=0,dtype=np.float64)
            eligible=~frozen['reference_mask']
            full_coverage=float(called[eligible].sum()/(eligible.sum()*shape[1]))
    base=pd.read_csv(domain.parent/'baseline_profile.tsv',sep='\t',dtype={'Chromosome':str,'ID':str},float_precision='round_trip')
    candidate=base.copy(); candidate['CN_Score']=means
    gt=pd.read_csv(domain.parent/'dna_profile.tsv',sep='\t',dtype={'Chromosome':str},float_precision='round_trip')
    aligned=_mapping(root)({'CN_Profile':{'GT':gt,'CopyKAT':base,'Candidate':candidate}},bin_size=meta['bin_size'])['CN_Profile']
    frozen_bins=pd.read_csv(domain.parent/'baseline_bins.tsv',sep='\t',dtype={'Chromosome':str},float_precision='round_trip')
    for key in ('BinID','Chromosome','Start','End','GT_Event'):
        if not np.array_equal(aligned[key].to_numpy(),frozen_bins[key].to_numpy()):
            raise ValueError('Candidate comparison changes frozen genomic domain: '+key)
    for key in ('GT_Score','CopyKAT_CN_Score'):
        if not np.allclose(aligned[key],frozen_bins[key],rtol=0,atol=1e-12): raise ValueError('Fixed reference score changed')
    baseline_metrics=_metrics(aligned,'CopyKAT_CN_Score')
    for key in ('PCC','Gain_AUC','Loss_AUC','Macro_AUC'):
        expected=meta['CopyKAT'][key]; actual=baseline_metrics[key]
        if (expected is None) != (actual is None) or (expected is not None and not np.isclose(expected,actual,rtol=0,atol=1e-12)):
            raise ValueError('Frozen CopyKAT metric changed: '+key)
    output.mkdir(parents=True,exist_ok=False)
    aligned.to_csv(output/'aligned_cn.tsv',sep='\t',index=False)
    result={'status':'completed','fixed_domain_verified':True,'domain_coverage':1.,'full_coverage':full_coverage,
        'candidate':_metrics(aligned,'Candidate_CN_Score'),'CopyKAT':baseline_metrics,
        'spots_eligible':meta['spots_eligible'],'spots_retained':meta['spots_retained'],
        'genes_retained':meta['genes_retained'],'bins':len(aligned),'scope':meta['scope'],
        'domain_sha256':sha256(domain),'prediction_sha256':sha256(arrays),
        **({'output_resolution':'bin','genes_per_bin':pm.get('genes_per_bin',25),
            'scoring_space':'fixed_gene_reference_projection'} if binned else {})}
    write_json(output/'result.json',result)
    return result
