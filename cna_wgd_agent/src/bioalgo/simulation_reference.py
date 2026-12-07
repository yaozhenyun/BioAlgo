"""Empirical normal-RNA reference fitting; no patient benchmark truth is read."""
from pathlib import Path
import json
import hashlib

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from .util import sha256, write_json

VERSION = '2.0.0'


def read_10x(path):
    with h5py.File(path,'r') as h:
        m = h['matrix']
        counts = sparse.csc_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),shape=tuple(m['shape'][:])).T.tocsr()
        ids = m['features/id'][:].astype(str)
        barcodes = m['barcodes'][:].astype(str)
    if len(set(ids))!=len(ids) or (counts.data<0).any() or not np.equal(counts.data,np.floor(counts.data)).all():
        raise ValueError('Unique genes and nonnegative integer source counts required')
    return counts,ids,barcodes


def fit_reference(counts_file, annotation_file, output, *, source_url, seed=271828, max_fit_spots=1600, factors=6):
    """Fit on deterministic training spots; preserve held-out observations for QC.

    Continuous factors are empirical expression states, NOT annotated cell types.
    Coordinates are Ensembl/BioMart-style one-based inclusive; exported zero-based.
    """
    output = Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    counts_file,annotation_file = Path(counts_file).resolve(),Path(annotation_file).resolve()
    x,ids,barcodes = read_10x(counts_file)
    ann = pd.read_csv(annotation_file,sep='\t',dtype={'chromosome':str})
    ann = ann[ann.chromosome.isin([str(i) for i in range(1,23)])].copy()
    # CopyKAT joins by Ensembl but deduplicates symbols: freeze a one-to-one panel.
    ann = ann.dropna(subset=['gene_id','symbol']).drop_duplicates('gene_id').drop_duplicates('symbol')
    ann = ann[ann.gene_id.isin(ids)]
    ann['chrom_number'] = ann.chromosome.astype(int)
    ann['start'] = ann.start_1based.astype(np.int64)-1
    ann['end'] = ann.end_inclusive.astype(np.int64)
    ann = ann.sort_values(['chrom_number','start','end','gene_id']).reset_index(drop=True)
    if len(ann)<7000 or (ann.start<0).any() or (ann.end<=ann.start).any():
        raise ValueError('Reference needs >=7000 valid annotated autosomal genes')
    col = pd.Index(ids).get_indexer(ann.gene_id)
    x = x[:,col]
    depth = np.asarray(x.sum(axis=1)).ravel()
    # Hash assignment cannot change when source row order changes.
    bucket = np.array([int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%10 for s in barcodes])
    qc = (depth>=2000)&(np.diff(x.indptr)>=1000)
    train = np.flatnonzero(qc&(bucket<6))
    held = np.flatnonzero(qc&(bucket>=6))
    rng = np.random.default_rng(seed)
    if len(train)<200 or len(held)<100:
        raise ValueError('Insufficient independent training/held-out reference spots')
    train = np.sort(rng.choice(train,min(max_fit_spots,len(train)),replace=False))
    held = np.sort(rng.choice(held,min(600,len(held)),replace=False))
    raw = x[train].toarray().astype(np.float64)
    libs = raw.sum(axis=1)
    norm = raw/libs[:,None]*10000
    # Panel selection uses training expression only; retain all adequately assayed genes.
    keep = (raw>0).mean(axis=0)>=.01
    raw,norm,ann = raw[:,keep],norm[:,keep],ann.loc[keep].reset_index(drop=True)
    libs = raw.sum(axis=1)
    norm = raw/libs[:,None]*10000
    mean = norm.mean(axis=0)
    log = np.log1p(norm)
    center = log.mean(axis=0)
    svd = TruncatedSVD(n_components=factors,random_state=seed)
    scores = svd.fit_transform(log-center).astype(np.float32)
    loadings = svd.components_.astype(np.float32)
    effect = np.exp(np.clip(scores@loadings,-2,2))
    effect_center = effect.mean(axis=0)
    effect /= effect_center
    expected = libs[:,None]*(mean/mean.sum())[None,:]*effect
    expected *= libs[:,None]/expected.sum(axis=1,keepdims=True)
    numerator = np.mean((raw-expected)**2-expected,axis=0)
    denominator = np.mean(expected**2,axis=0)
    phi_raw = np.maximum(numerator/np.maximum(denominator,1e-10),0)
    # Stabilize low-information genes toward the empirical median, not fixed noise.
    weight = raw.sum(axis=0)/(raw.sum(axis=0)+100)
    phi = np.clip(weight*phi_raw+(1-weight)*np.median(phi_raw),.01,3)
    predicted_zero = np.mean((1+expected*phi)**(-1/phi),axis=0)
    observed_zero = (raw==0).mean(axis=0)
    extra_zero = np.clip((observed_zero-predicted_zero)/np.maximum(1-predicted_zero,1e-6),0,.5)
    genes = ann[['gene_id','symbol','chromosome','start','end']]
    if len(genes)<7000 or len(set(genes.chromosome))!=22:
        raise ValueError('Filtered panel must retain all 22 autosomes and >=7000 genes')
    genes.to_csv(output/'genes.tsv',sep='\t',index=False)
    np.savez_compressed(output/'parameters.npz',mean=mean.astype(np.float32),dispersion=phi.astype(np.float32),
        extra_zero=extra_zero.astype(np.float32),factor_scores=scores,factor_loadings=loadings,
        factor_center=effect_center.astype(np.float32),library_sizes=libs.astype(np.int64))
    sparse.save_npz(output/'training_counts.npz',sparse.csr_matrix(raw.astype(np.int32)))
    held_counts = x[held][:,keep].astype(np.int32)
    sparse.save_npz(output/'heldout_counts.npz',held_counts)
    np.savez_compressed(output/'source_split.npz',training_barcodes=barcodes[train],heldout_barcodes=barcodes[held],
                        source_gene_indices=col[keep])
    meta = {'simulator_version':VERSION,'kind':'empirical_normal_rna_reference','source_url':source_url,
        'source_counts_sha256':sha256(counts_file),'annotation_sha256':sha256(annotation_file),
        'annotation_source':'CopyKAT 1.2.5 full.anno; Ensembl hg38 one-based inclusive converted to zero-based half-open',
        'genome_build':'GRCh38','fit_seed':seed,'training_spots':len(train),'heldout_spots':len(held),
        'genes':len(genes),'autosomes':22,'factors':factors,'source_shape':list(x.shape),
        'fit_method':'library-normalized empirical means; log-expression SVD states; shrunk NB residual MOM and excess-zero estimate',
        'limitations':['One healthy kidney FFPE donor, not a universal tumor or cell-type model.',
                       'Held-out spots share a donor; this is predictive QC, not independent-donor validation.',
                       'Excess-zero and dispersion fits are approximate, not exact ZINB maximum likelihood.',
                       'No P6 benchmark expression or DNA used for fitting.'],
        'files':{p.name:sha256(p) for p in sorted(output.iterdir()) if p.is_file()}}
    write_json(output/'manifest.json',meta)
    return {'status':'completed','profile':str(output/'manifest.json'),'genes':len(genes),
            'training_spots':len(train),'heldout_spots':len(held)}


def load_reference(path):
    path = Path(path).resolve()
    if path.is_dir(): path /= 'manifest.json'
    meta = json.loads(path.read_text())
    if meta['kind']!='empirical_normal_rna_reference': raise ValueError('Wrong reference type')
    for name,digest in meta['files'].items():
        file = (path.parent/name).resolve()
        if not file.is_relative_to(path.parent) or sha256(file)!=digest:
            raise ValueError('Reference integrity failure: '+name)
    genes = pd.read_csv(path.parent/'genes.tsv',sep='\t',dtype={'chromosome':str})
    with np.load(path.parent/'parameters.npz',allow_pickle=False) as a: params = dict(a)
    train = sparse.load_npz(path.parent/'training_counts.npz')
    return meta,genes,params,train
