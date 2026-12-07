"""Version 2: empirical human-gene, spatial, lineage-aware count simulation.

Source-inspired matrix simulator, not a reproduction of SpaCNA or a BAM simulator.
All genotype/history/mixing/nuisance parameters remain evaluator-only.
"""
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np

from .simulation import _opaque
from .simulation_reference import VERSION, load_reference
from . import simulation_reference
from .util import sha256, write_json

SCENARIOS = ('no_cna','cna','mixed','wgd','low_depth','reference_contamination',
             'transcriptional','batch','ambient','nonidentifiable')
FAMILIES = ('empirical_nb','empirical_resample')


def apply_genomic_event(copies, chromosomes, starts, ends, event):
    """Apply physical half-open intervals by gene midpoint; never cross chromosomes."""
    a=np.asarray(copies).copy()
    if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all() or (a<0).any() or not np.equal(a,np.floor(a)).all():
        raise ValueError('Nonnegative integer allele copies required')
    if event['kind']=='wgd': return a*2
    if event['start']<0 or event['end']<=event['start']:
        raise ValueError('Invalid physical event interval')
    mid=(np.asarray(starts)+np.asarray(ends))//2
    mask=(np.asarray(chromosomes).astype(str)==str(event['chromosome']))&(mid>=event['start'])&(mid<event['end'])
    allele=int(event.get('allele',0))
    if allele not in (0,1): raise ValueError('Invalid homolog')
    kind=event['kind']
    amount=event.get('copies',1)
    if kind in ('gain','loss') and (not np.isfinite(amount) or amount<1 or int(amount)!=amount):
        raise ValueError('Event copies must be positive integers')
    if kind=='gain': a[mask,allele]+=int(amount)*(a[mask,allele]>0)
    elif kind=='loss': a[mask,allele]=np.maximum(0,a[mask,allele]-int(amount))
    elif kind=='cnloh':
        total=a[mask].sum(axis=1)
        surviving=a[mask,0]>0
        a[mask,0]=np.where(surviving,total,0)
        a[mask,1]=np.where(surviving,0,total)
    else: raise ValueError('Unknown genomic event')
    return a


def random_event(rng, genes, kind, scale):
    chromosome=str(rng.integers(1,23))
    sub=genes[genes.chromosome==chromosome]
    lo,hi=int(sub.start.min()),int(sub.end.max())
    if scale=='chromosome': left,right=lo,hi
    else:
        span=int((hi-lo)*rng.uniform(.2,.65)) if scale=='broad' else int(np.exp(rng.uniform(np.log(1e6),np.log(8e6))))
        span=min(max(span,100000),hi-lo)
        left=int(rng.integers(lo,max(lo+1,hi-span+1)))
        right=left+span
    return {'kind':kind,'chromosome':chromosome,'start':left,'end':right,
            'allele':int(rng.integers(0,2)),'copies':1,'scale':scale}


def make_lineage(rng,genes,scenario,wgd_history=None,wgd_event_clones=None):
    if wgd_event_clones is not None:
        if wgd_history is not None or any(type(c) is not int or c not in (1,2,3) for c in wgd_event_clones) or len(set(wgd_event_clones))!=len(wgd_event_clones):
            raise ValueError('Explicit WGD event clones must be unique tumor lineage nodes; do not combine with wgd_history')
    g=len(genes)
    parents=[None,0,1,int(rng.choice([1,2]))]
    histories=[[] for _ in parents]
    copies=np.ones((4,g,2),dtype=np.int16)
    active=scenario not in ('no_cna','transcriptional','nonidentifiable')
    for clone in range(1,4):
        own=[]
        if active:
            for j in range(5 if clone==1 else 3):
                own.append(random_event(rng,genes,'gain' if j%2==0 else 'loss',
                                        ('chromosome','broad','focal')[j%3]))
            if clone==2: own.append(random_event(rng,genes,'cnloh','broad'))
        do_wgd=(scenario=='wgd') if wgd_history is None else bool(wgd_history)
        event_here = clone in wgd_event_clones if wgd_event_clones is not None else (do_wgd and clone==1)
        if event_here:
            # Prior losses persist through WGD; the final event can occur afterwards.
            own.insert(max(0,len(own)-1),{'kind':'wgd'})
        histories[clone]=histories[parents[clone]]+own
        for event in histories[clone]:
            copies[clone]=apply_genomic_event(copies[clone],genes.chromosome,genes.start,genes.end,event)
    return parents,histories,copies


def spatial_mixture(rng,n,sections,mixed):
    section_index=np.arange(n)%sections
    coords=np.empty((n,2))
    centers=np.array([[.2,.2],[.8,.2],[.2,.8],[.8,.8]])+rng.normal(0,.06,(4,2))
    fractions=np.empty((n,4))
    ref=np.zeros(n,bool)
    for section in range(sections):
        indices=np.flatnonzero(section_index==section)
        width=int(np.ceil(np.sqrt(len(indices))))
        xy=np.column_stack((np.arange(len(indices))%width,np.arange(len(indices))//width))/max(width-1,1)
        xy=np.clip(xy+rng.normal(0,.01,xy.shape),0,1)
        coords[indices]=xy*55*max(width-1,1)
        shifted=centers+rng.normal(0,.025,centers.shape)
        distance=((xy[:,None,:]-shifted[None,:,:])**2).sum(axis=2)
        weights=np.exp(-(distance-distance.min(axis=1,keepdims=True))/.045)
        weights/=weights.sum(axis=1,keepdims=True)
        labels=np.argmin(distance,axis=1)
        fractions[indices]=weights if mixed else np.eye(4)[labels]
        candidates=indices[labels==0]
        selected=rng.choice(candidates,min(len(candidates),max(8,len(indices)//8)),replace=False)
        ref[selected]=True
        fractions[selected]=[1,0,0,0]
    return coords,section_index,fractions,ref


def sample_nb(rng,mean,dispersion,zero_probability):
    """Mean-preserving extra zeros; marginal expectation is the requested mean."""
    q=np.asarray(zero_probability)
    if (np.asarray(mean)<0).any() or (np.asarray(dispersion)<=0).any() or (q<0).any() or (q>=1).any():
        raise ValueError('Invalid NB parameters')
    corrected=np.asarray(mean)/(1-q)
    size=1/np.asarray(dispersion)
    values=rng.negative_binomial(size,size/(size+corrected))
    return np.where(rng.random(values.shape)<q,0,values)


def generate_human_world(output, profile, *, seed=1, scenario='mixed', family='empirical_nb',
                         split='development',n_spots=400,n_sections=2,supplied_reference=True,
                         morphology='unrelated',wgd_history=None,wgd_event_clones=None):
    if scenario not in SCENARIOS or family not in FAMILIES: raise ValueError('Unknown scenario or family')
    if split not in ('calibration','training','development','evaluation'): raise ValueError('Unknown split')
    if morphology not in ('unrelated','informative','misregistered'): raise ValueError('Unknown morphology')
    if n_sections<1 or n_spots<40*n_sections: raise ValueError('Need >=40 spots per section')
    meta,genes,p,train=load_reference(profile)
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    public,private=output/'observations',output/'evaluator_only'
    public.mkdir(); private.mkdir()
    split_code={'calibration':101,'training':202,'development':303,'evaluation':404}[split]
    # Family is intentionally omitted: same biological world can test both generators.
    rngs=[np.random.default_rng(s) for s in np.random.SeedSequence([seed,split_code]).spawn(8)]
    identity,spatial,biology,state,depth_rng,noise,morph_rng,allelic_rng=rngs
    parents,histories,alleles=make_lineage(biology,genes,scenario,wgd_history,wgd_event_clones)
    total=alleles.sum(axis=2)
    g=len(genes)
    spots,section_names=_opaque(identity,n_spots,'s'),_opaque(identity,n_sections,'q')
    mixed=scenario in ('mixed','low_depth','reference_contamination','ambient','batch')
    coords,section_index,fractions,reference=spatial_mixture(spatial,n_spots,n_sections,mixed)
    if scenario=='reference_contamination':
        contaminated=np.flatnonzero(reference)[::3]
        fractions[contaminated]=[.6,.4,0,0]
    public_reference=reference if supplied_reference else np.zeros(n_spots,bool)
    mean=p['mean'].astype(float)
    response=np.ones(g) if scenario=='nonidentifiable' else biology.uniform(.75,1,g)
    dosage=np.maximum(total/2,.025)**response[None,:]
    normal_prob=mean/mean.sum()
    genomic=mean[None,:]*(fractions@dosage)
    relative=np.log2((genomic/genomic.sum(axis=1,keepdims=True))/normal_prob).astype(np.float32)
    # Empirical latent expression states have smooth spatial scores, independent of clone identity.
    sampled_scores=p['factor_scores'][state.integers(0,len(p['factor_scores']),n_spots)].astype(float)
    smooth_basis=np.column_stack((np.sin(coords[:,0]/200),np.cos(coords[:,1]/200)))
    mixing=state.normal(0,.15,(2,sampled_scores.shape[1]))*np.std(p['factor_scores'],axis=0)
    sampled_scores=.85*sampled_scores+smooth_basis@mixing
    factor=np.exp(np.clip(sampled_scores@p['factor_loadings'],-2,2))/p['factor_center']
    batch=state.normal(0,.12 if scenario=='batch' else .025,(n_sections,g))
    program=np.zeros((n_spots,g),dtype=np.float32)
    if scenario=='transcriptional':
        # A chromosome-correlated regulatory confound, without any DNA CNA.
        event=random_event(state,genes,'gain','broad')
        midpoint=(genes.start.to_numpy()+genes.end.to_numpy())//2
        selected=(genes.chromosome.to_numpy()==event['chromosome'])&(midpoint>=event['start'])&(midpoint<event['end'])
        program[:,selected]=(.7*(fractions[:,1]+fractions[:,2]))[:,None]
    libraries=depth_rng.choice(p['library_sizes'],n_spots).astype(float)
    if scenario=='low_depth': libraries*=.2
    ambient_fraction=depth_rng.uniform(.05,.2,n_spots) if scenario=='ambient' else np.zeros(n_spots)
    counts=np.empty((n_spots,g),dtype=np.int32)
    rna_weights=np.empty((n_spots,4),dtype=np.float32)
    resampled=state.integers(0,train.shape[0],n_spots)
    # Allele observations are separate optional diagnostic data, never silently supplied to RNA-only jobs.
    alt=np.empty((n_spots,g),dtype=np.int16)
    informative=np.empty((n_spots,g),dtype=np.int16)
    snp_mask=allelic_rng.random(g)<.3
    allele_bias=allelic_rng.normal(0,.12,g)
    for i in range(n_spots):
        base=mean*factor[i]*np.exp(program[i])
        if family=='empirical_resample':
            row=train.getrow(resampled[i]).toarray().ravel().astype(float)
            base=(.8*row/max(row.sum(),1)+.2*normal_prob)*mean.sum()*np.exp(program[i])
        masses=(dosage*base).sum(axis=1)
        rna_weights[i]=fractions[i]*masses/np.dot(fractions[i],masses)
        rate=base*(fractions[i]@dosage)*np.exp(batch[section_index[i]])
        prob=rate/rate.sum()
        prob=(1-ambient_fraction[i])*prob+ambient_fraction[i]*normal_prob
        if family=='empirical_nb':
            counts[i]=sample_nb(noise,prob*libraries[i],p['dispersion'],p['extra_zero'])
        else:
            counts[i]=noise.multinomial(max(1,int(libraries[i])),prob)
        # Synthetic gene-level allelic coverage; NOT actual SNP positions or BAM reads.
        d=np.minimum(allelic_rng.binomial(counts[i],.05)*snp_mask,30000).astype(np.int16)
        homolog=fractions[i]@alleles[:,:,1]
        tc=fractions[i]@total
        baf=np.divide(homolog,tc,out=np.full(g,.5),where=tc>0)
        baf=(1-ambient_fraction[i])*baf+ambient_fraction[i]*.5
        baf=np.clip(baf,1e-5,1-1e-5)
        baf=1/(1+np.exp(-(np.log(baf/(1-baf))+allele_bias)))
        latent=allelic_rng.beta(baf*60,(1-baf)*60)
        informative[i]=d
        alt[i]=allelic_rng.binomial(d,latent).astype(np.int16)
    features=morph_rng.normal(0,1,(n_spots,6)).astype(np.float32)
    if morphology!='unrelated':
        features[:,0]+=np.mean(np.abs(relative),axis=1)*3
        features[:,1]+=sampled_scores[:,0]/max(np.std(sampled_scores[:,0]),1e-8)*.5
        if morphology=='misregistered': features=features[morph_rng.permutation(n_spots)]
    ids=genes.gene_id.to_numpy(str)
    axes={'spot_ids':spots,'section_ids':section_names[section_index],'gene_ids':ids,
          'chromosomes':genes.chromosome.to_numpy(str),'starts':genes.start.to_numpy(np.int64),
          'ends':genes.end.to_numpy(np.int64)}
    np.savez_compressed(public/'observations.npz',**axes,counts=counts,coordinates=coords,
                        reference_mask=public_reference,count_mask=np.ones(counts.shape,bool),morphology_features=features)
    obs_id='obs_'+hashlib.sha256(counts.tobytes()+spots.tobytes()+public_reference.tobytes()).hexdigest()[:16]
    public_manifest={'schema_version':'1.0','id':obs_id,'origin':'simulation','arrays_file':'observations.npz',
        'arrays_sha256':sha256(public/'observations.npz'),'genome_build':'GRCh38','interval_convention':'0-based-half-open',
        'coordinate_units':'micrometre','counts_units':'integer_gene_counts','morphology_kind':'synthetic_features',
        'information_tier':'supplied_reference' if supplied_reference else 'reference_free',
        'reference_provenance':'Declared normal calibration spots; contamination is possible; exclude from independent tumor evaluation.' if supplied_reference else 'none',
        'morphology_transform':np.eye(3).tolist(),'missing_resources':['actual H&E','raw sequencing reads'],
        'prepared_shape':list(counts.shape)}
    write_json(public/'manifest.json',public_manifest)
    clone_prob=dosage*mean[None,:]
    clone_profiles=np.log2((clone_prob/clone_prob.sum(axis=1,keepdims=True))/normal_prob).astype(np.float32)
    wgd=np.array([any(e['kind']=='wgd' for e in h) for h in histories])
    wgd_section=np.array([bool(np.any(wgd&(fractions[section_index==j].sum(axis=0)>0))) for j in range(n_sections)])
    np.savez_compressed(private/'truth.npz',**axes,relative_signal=relative,allele_copy=alleles,total_copy=total,
        clone_profiles=clone_profiles,clone_ids=np.arange(4),clone_labels=fractions.argmax(axis=1),
        cell_fractions=fractions,rna_weights=rna_weights,tumor_label=fractions[:,1:].sum(axis=1)>=.5,
        pure_mask=fractions.max(axis=1)>=.8,wgd_clone=wgd,wgd_section_ids=section_names,wgd_section=wgd_section,
        section_index=section_index,gene_dosage_response=response,baseline_expression=mean,
        intended_library_size=libraries,ambient_fraction=ambient_fraction)
    np.savez_compressed(private/'allelic_diagnostic.npz',allele_alt=alt,allele_depth=informative,
                        gene_ids=ids,spot_ids=spots,snp_mask=snp_mask,mapping_logit_bias=allele_bias)
    truth_manifest={'schema_version':'1.0','arrays_file':'truth.npz','observation_id':obs_id,
        'origin':'simulation','genome_build':'GRCh38','signal_units':'log2_relative_expression',
        'simulator_version':VERSION,'recipe':family,'provenance_label':'SOURCE_INSPIRED_EMPIRICAL_EXTENSION',
        'empirical_parameters':True,'profile_manifest_sha256':sha256(Path(profile)/'manifest.json' if Path(profile).is_dir() else profile),
        'scenario':scenario,'seed':seed,'split':split,'history':histories,'clone_parent':parents,
        'wgd_event_clones':wgd_event_clones,
        'event_interval_assignment':'gene midpoint in physical half-open interval on the same chromosome',
        'wgd_definition':'historical event in contributing ancestry; not final ploidy',
        'wgd_target_unit':'clone' if wgd_event_clones is not None else 'section','mixture_truth_units':'cell_fraction','pure_threshold':.8,'tumor_threshold':.5,
        'morphology_assumption':morphology,'count_model':{'family':family,'depth':'empirical library draw, independent of clone/WGD',
        'dispersion':'fitted gene-specific NB inverse size','zero_inflation':'fitted excess zeros, mean-compensated'},
        'relative_truth':'dosage-driven relative RNA composition before expression-state, batch, ambient and technical noise',
        'allelic_diagnostic':'synthetic gene-level beta-binomial auxiliary; not provided to RNA-only predictors, not a phased BAM simulator',
        'scientific_status':'empirical matrix-level simulator; realism must be assessed on held-out reference observations',
        'source_locators':['https://doi.org/10.1038/s41467-026-72284-0','https://github.com/hxj5/stCNASim',
                           'https://bioconductor.org/packages/release/bioc/vignettes/splatter/inst/doc/splatter.html']}
    write_json(private/'manifest.json',truth_manifest)
    result={'status':'completed','observation_manifest':str(public/'manifest.json'),'truth_manifest':str(private/'manifest.json'),
            'scenario':scenario,'seed':seed,'split':split,'n_spots':n_spots,'n_genes':g,'family':family,
            'generator_sha256':sha256(Path(__file__)),
            'reference_loader_sha256':sha256(Path(simulation_reference.__file__)),
            'simulator_version':VERSION,'reference_condition':public_manifest['information_tier']}
    write_json(output/'generation.json',result)
    return result


def generate_human_nonidentifiable_pair(output,profile,*,seed=17,**kwargs):
    """Exact RNA-only observational equality despite different WGD histories."""
    root=Path(output)
    worlds=[generate_human_world(root/name,profile,seed=seed,scenario='nonidentifiable',wgd_history=wgd,
                                 morphology='unrelated',**kwargs) for name,wgd in [('a',False),('b',True)]]
    left,right=[Path(w['observation_manifest']) for w in worlds]
    with np.load(left.parent/'observations.npz',allow_pickle=False) as a,np.load(right.parent/'observations.npz',allow_pickle=False) as b:
        for key in a.files:
            if not np.array_equal(a[key],b[key]): raise AssertionError('WGD observation coupling failed: '+key)
    shutil.copyfile(left.parent/'observations.npz',right.parent/'observations.npz')
    shutil.copyfile(left,right)
    return worlds
