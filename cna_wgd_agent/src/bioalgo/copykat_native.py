"""Freeze official CopyKAT output without relabelling it as a log2 prediction."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .copykat_protocol import matched_scores, native_metrics, POLICY
from .copykat_image_identity import checked_terminal_image
from .observations import ObservationReader
from .util import sha256, write_json

IMAGE='sha256:0003b986883391da657fcfebc5f6163cf7261226b626f01c6cfc15125f60a85f'
AXES=('gene_ids','spot_ids','chromosomes','starts','ends')


def freeze_native(run, observation, output, *, gene_mapping=None):
    run,observation,output=map(lambda p:Path(p).resolve(),(run,observation,output))
    protocol=json.loads((run/'protocol.json').read_text())
    observed_hash=protocol.get('observations_sha256',protocol.get('observation_sha256'))
    if observed_hash!=sha256(observation): raise ValueError('CopyKAT source observation differs')
    for name,digest in protocol['input_files'].items():
        path=(run/'input'/name).resolve()
        if not path.is_relative_to(run/'input') or sha256(path)!=digest:
            raise ValueError('CopyKAT input integrity failure')
    terminal=json.loads((run/'container-terminal.json').read_text())[0]
    state=terminal['State']
    image_binding=checked_terminal_image(run,protocol,terminal['Image'],IMAGE)
    if state['Status']!='exited' or state['ExitCode']!=0 or state['OOMKilled']:
        raise ValueError('Official CopyKAT container did not complete')
    if (run/'output/inference_completed.txt').read_text().strip()!='completed':
        raise ValueError('No verified CopyKAT completion marker')
    files=list((run/'output').glob('*_copykat_raw_results_gene_by_cell.txt'))
    if len(files)!=1: raise ValueError('Expected one native CopyKAT gene matrix')
    table=pd.read_csv(files[0],sep='\t')
    if not table['ensembl_gene_id'].is_unique: raise ValueError('Duplicate CopyKAT genes')
    with ObservationReader(observation) as obs:
        axes={key:obs.axes[key].copy() for key in AXES}
        shape=obs.shape
    ensembl=axes['gene_ids'].astype(str)
    bindings={}
    if gene_mapping is not None:
        gene_mapping=Path(gene_mapping).resolve()
        mapping=pd.read_csv(gene_mapping,sep='\t',dtype=str)
        if not mapping['ID'].is_unique or not mapping['ensembl_gene_id'].is_unique:
            raise ValueError('One-to-one gene mapping required')
        mapping=mapping.set_index('ID').reindex(ensembl)
        if mapping['ensembl_gene_id'].isna().any(): raise ValueError('Incomplete gene mapping')
        ensembl=mapping['ensembl_gene_id'].to_numpy(str)
        bindings['gene_mapping_sha256']=sha256(gene_mapping)
    positions=pd.Index(ensembl).get_indexer(table['ensembl_gene_id'].astype(str))
    if (positions<0).any(): raise ValueError('CopyKAT output contains foreign genes')
    spot_positions=np.array([i for i,s in enumerate(axes['spot_ids']) if str(s) in table.columns])
    if not len(spot_positions) or not len(positions): raise ValueError('Empty CopyKAT calls')
    native=table[axes['spot_ids'][spot_positions].tolist()].to_numpy(dtype=np.float64).T
    if not np.isfinite(native).all(): raise ValueError('Nonfinite native calls')
    scores=np.full(shape,np.nan,np.float64); mask=np.zeros(shape,bool)
    scores[np.ix_(spot_positions,positions)]=native
    mask[np.ix_(spot_positions,positions)]=True
    output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output/'native.npz',**axes,scores=scores,callable_mask=mask)
    manifest={'kind':'copykat_native_baseline','version':'1.2.5','signal_units':'CopyKAT native logFT-relative score; not log2',
        'observation_sha256':sha256(observation),'arrays_file':'native.npz','arrays_sha256':sha256(output/'native.npz'),
        'protocol_sha256':sha256(run/'protocol.json'),'terminal_sha256':sha256(run/'container-terminal.json'),
        'native_source_sha256':sha256(files[0]),'image':IMAGE,'called_genes':len(positions),
        'called_spots':len(spot_positions),'input_shape':list(shape),**bindings,**image_binding}
    write_json(output/'manifest.json',manifest)
    return str(output/'manifest.json')


def load_native(manifest, observation, axes):
    manifest=Path(manifest).resolve()
    meta=json.loads(manifest.read_text())
    path=(manifest.parent/meta['arrays_file']).resolve()
    if (meta.get('kind')!='copykat_native_baseline' or not path.is_relative_to(manifest.parent)
        or meta['arrays_sha256']!=sha256(path) or meta['observation_sha256']!=sha256(observation)):
        raise ValueError('Frozen CopyKAT baseline integrity failure')
    with np.load(path,allow_pickle=False) as data:
        for key in AXES:
            if not np.array_equal(data[key],axes[key]): raise ValueError('CopyKAT axis drift: '+key)
        return data['scores'],data['callable_mask']


def score_simulation(observation,truth,prediction,baseline):
    from .evaluators import validate_bundle
    om,obs,pm,pred,tm,actual=validate_bundle(observation,prediction,truth)
    from .binning import is_binned_prediction, bounded_gene_prediction_view
    if is_binned_prediction(pm):
        if om.get("real_data") or om.get("origin") != "simulation":
            raise ValueError("Gene-domain scoring projection is restricted to bounded simulations")
        pred=bounded_gene_prediction_view(pm,pred,obs,max_entries=8_000_000)
    scores,mask=load_native(baseline,observation,obs)
    eligible=obs['count_mask']&~obs['reference_mask'][:,None]
    candidate,copykat,coverage=matched_scores(pred['relative_cna'],pred['callable_mask'],scores,mask,eligible)
    domain=mask&eligible
    signal=actual['relative_signal'][domain]
    threshold=POLICY['log2_altered_threshold']
    states=np.where(signal>threshold,1,np.where(signal<-threshold,-1,0))
    valid=eligible&pred['callable_mask']
    # Negative-control guards are in the candidate's declared log2 units only.
    negative=pred['relative_cna'][valid]-actual['relative_signal'][valid]
    return {'family':tm['recipe'],'seed':tm['seed'],'scenario':tm['scenario'],'failure':None,
        'candidate':native_metrics(signal,states,candidate),'CopyKAT':native_metrics(signal,states,copykat),
        **coverage,'negative_rmse':float(np.sqrt(np.mean(negative**2))),
        'negative_altered_fraction':float(np.mean(np.abs(pred['relative_cna'][valid])>threshold)),
        'baseline_manifest_sha256':sha256(baseline),'truth_manifest_sha256':sha256(truth),
        'prediction_manifest_sha256':sha256(prediction),
        **({'output_resolution':'bin','genes_per_bin':pm.get('genes_per_bin',25),
            'scoring_space':'fixed_gene_reference_projection'} if is_binned_prediction(pm) else {})}
