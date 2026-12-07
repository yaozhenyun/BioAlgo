"""Truth-free bounded row view for semantic probes of full human-gene worlds."""
from pathlib import Path
import numpy as np

from .autonomous_semantics import MAX_ENTRIES
from .observations import ObservationReader
from .util import read_json,sha256,write_json


def prepare_semantic_view(observation,output):
    observation,output=Path(observation).resolve(),Path(output).resolve()
    meta=read_json(observation)
    if meta.get('origin')!='simulation' or meta.get('storage_format','npz')!='npz':
        raise ValueError('Semantic view requires a public simulated NPZ input')
    with ObservationReader(observation) as reader:
        n,g=reader.shape; limit=min(n,48,MAX_ENTRIES//g)
        if limit<4: raise ValueError('Too many genes for a bounded semantic view')
        ref=reader.axes['reference_mask']
        positive=np.any((reader.axes['counts']>0)&reader.axes['count_mask'],axis=1)
        references=np.flatnonzero(ref&positive); others=np.flatnonzero(~ref&positive)
        if not len(references) or not len(others): raise ValueError('Semantic view needs positive reference and nonreference rows')
        nr=min(len(references),max(1,limit//6)); no=min(len(others),limit-nr)
        def spread(indices,count):
            return indices[np.linspace(0,len(indices)-1,count,dtype=int)]
        rows=np.sort(np.r_[spread(references,nr),spread(others,no)])
        arrays={k:reader.axes[k].copy() for k in ('gene_ids','chromosomes','starts','ends')}
        for key in ('counts','count_mask','spot_ids','section_ids','reference_mask','coordinates','morphology_features'):
            if key in reader.axes: arrays[key]=reader.axes[key][rows].copy()
    output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output/'observations.npz',**arrays)
    np.save(output/'source_rows.npy',rows,allow_pickle=False)
    result={**meta,'id':meta['id']+'-semantic-view','arrays_file':'observations.npz',
        'arrays_sha256':sha256(output/'observations.npz'),'prepared_shape':[len(rows),g],
        'source_files':{'semantic_view_source_manifest':{'path':str(observation),'sha256':sha256(observation)},
                        'semantic_view_rows':{'path':'source_rows.npy','sha256':sha256(output/'source_rows.npy'),
                            'scope':'Bounded rows for input-contract tests; all genes retained; not performance evaluation'}}}
    return str(write_json(output/'manifest.json',result))
