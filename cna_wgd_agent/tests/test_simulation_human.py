"""Scientific invariants; small fixture tests do not replace the real-reference QC suite."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from bioalgo.observations import ObservationReader
from bioalgo.simulation_human import apply_genomic_event, sample_nb, generate_human_world, generate_human_nonidentifiable_pair
from bioalgo.simulation_reference import load_reference
from bioalgo.util import sha256, write_json


def test_real_nested_gene_intervals_do_not_shrink_evaluated_event():
    from bioalgo.evaluators.e1 import segments
    result=segments([.5,.5,.5],['1','1','1'],[0,100,200],[1000,150,300])
    assert len(result)==1
    assert result[0]['start']==0 and result[0]['end']==1000


@pytest.fixture
def profile(tmp_path):
    folder=tmp_path/'profile'
    folder.mkdir()
    # Small explicit test fixture only; production fitting enforces >=7000 real genes.
    g=88
    pd.DataFrame({'gene_id':['fixture'+str(i) for i in range(g)],
        'symbol':['f'+str(i) for i in range(g)],'chromosome':np.repeat(np.arange(1,23),4),
        'start':np.tile(np.arange(4)*10000000,g//4),'end':np.tile(np.arange(4)*10000000+10000,g//4)}).to_csv(folder/'genes.tsv',sep='\t',index=False)
    rng=np.random.default_rng(3)
    np.savez(folder/'parameters.npz',mean=rng.uniform(1,10,g),dispersion=np.full(g,.2),
        extra_zero=np.full(g,.1),factor_scores=rng.normal(size=(20,3)),
        factor_loadings=rng.normal(0,.02,(3,g)),factor_center=np.ones(g),library_sizes=np.full(20,5000))
    sparse.save_npz(folder/'training_counts.npz',sparse.csr_matrix(rng.poisson(5,(20,g))))
    write_json(folder/'manifest.json',{'kind':'empirical_normal_rna_reference',
        'files':{p.name:sha256(p) for p in folder.iterdir()}})
    return folder


def test_physical_boundaries_loss_persistence_and_cnloh():
    chrom=np.array(['1','1','1','2'])
    starts=np.array([0,100,200,100]); ends=starts+100
    def event(kind,**kwargs):
        return {'kind':kind,'chromosome':'1','start':150,'end':250,'allele':1,**kwargs}
    original=np.ones((4,2),int)
    lost=apply_genomic_event(original,chrom,starts,ends,event('loss'))
    assert np.array_equal(lost,[[1,1],[1,0],[1,1],[1,1]])
    doubled=apply_genomic_event(lost,chrom,starts,ends,{'kind':'wgd'})
    gained=apply_genomic_event(doubled,chrom,starts,ends,event('gain'))
    assert np.array_equal(gained[1],[2,0])
    loh=apply_genomic_event(original,chrom,starts,ends,event('cnloh'))
    assert np.array_equal(loh.sum(axis=1),original.sum(axis=1))
    assert np.array_equal(loh[1],[2,0])
    assert (original==1).all()
    for value in [-1,0,1.5,float('nan')]:
        with pytest.raises(ValueError): apply_genomic_event(original,chrom,starts,ends,event('gain',copies=value))


def test_mean_preserving_zero_inflated_nb_moments():
    mu,phi,q=4.,.3,.2
    x=sample_nb(np.random.default_rng(100),np.full(200000,mu),phi,q)
    # Var = mu + ((phi+q)/(1-q))*mu^2 after extra-zero compensation.
    assert x.mean()==pytest.approx(mu,rel=.012)
    assert x.var()==pytest.approx(mu+(phi+q)/(1-q)*mu**2,rel=.025)
    assert (x==0).mean()>q


def test_reference_file_tampering_is_detected(profile):
    load_reference(profile)
    with (profile/'genes.tsv').open('a') as stream: stream.write('\n')
    with pytest.raises(ValueError,match='integrity'): load_reference(profile)


def test_exact_wgd_nonidentifiability(profile,tmp_path):
    pair=generate_human_nonidentifiable_pair(tmp_path/'pair',profile,n_spots=80)
    a,b=[np.load(Path(w['truth_manifest']).parent/'truth.npz') for w in pair]
    assert not a['wgd_clone'].any()
    assert b['wgd_clone'][1:].all()
    assert np.all(a['total_copy'][1:]*2==b['total_copy'][1:])
    with ObservationReader(pair[0]['observation_manifest']) as reader:
        assert 'relative_signal' not in reader.axes and 'clone_labels' not in reader.axes
    a.close(); b.close()


def test_reproducibility_family_independence_and_rna_mass(profile,tmp_path):
    worlds=[generate_human_world(tmp_path/name,profile,n_spots=80,seed=22,scenario='mixed',family=family)
            for name,family in [('a','empirical_nb'),('b','empirical_nb'),('c','empirical_resample')]]
    obs=[np.load(Path(w['observation_manifest']).parent/'observations.npz') for w in worlds]
    truth=[np.load(Path(w['truth_manifest']).parent/'truth.npz') for w in worlds]
    for key in obs[0].files: assert np.array_equal(obs[0][key],obs[1][key])
    assert not np.array_equal(obs[0]['counts'],obs[2]['counts'])
    assert np.array_equal(truth[0]['allele_copy'],truth[2]['allele_copy'])
    assert np.array_equal(truth[0]['cell_fractions'],truth[2]['cell_fractions'])
    assert np.allclose(truth[0]['rna_weights'].sum(axis=1),1)
    assert np.max(np.abs(truth[0]['rna_weights']-truth[0]['cell_fractions']))>.001
    assert np.all(truth[0]['rna_weights'][truth[0]['cell_fractions']==0]==0)
    for item in obs+truth: item.close()


def test_transcriptional_confound_has_no_dna_cna_and_split_changes_noise(profile,tmp_path):
    worlds=[generate_human_world(tmp_path/split,profile,n_spots=80,seed=8,scenario='transcriptional',split=split)
            for split in ['development','evaluation']]
    with np.load(Path(worlds[0]['truth_manifest']).parent/'truth.npz') as truth:
        assert (truth['total_copy']==2).all()
        assert np.abs(truth['relative_signal']).max()<1e-6
    with np.load(Path(worlds[0]['observation_manifest']).parent/'observations.npz') as a, np.load(Path(worlds[1]['observation_manifest']).parent/'observations.npz') as b:
        assert not np.array_equal(a['counts'],b['counts'])
    with pytest.raises(FileExistsError):
        generate_human_world(tmp_path/'development',profile,n_spots=80)
