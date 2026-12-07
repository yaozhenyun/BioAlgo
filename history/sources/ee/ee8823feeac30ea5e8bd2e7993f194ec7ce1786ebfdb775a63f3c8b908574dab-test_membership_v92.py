from pathlib import Path
import runpy
import json
import hashlib
import numpy as np
import pytest
from bioalgo import workers, development_branches

R=Path(__file__).resolve().parents[1]
refine=runpy.run_path(str(R/'segment_refinement.py'))['refine']

def fixture(n=48):
    rng=np.random.default_rng(73)
    a=dict(bin_chromosomes=np.repeat(['1','2'],16),spot_ids=np.array([f's{i:03d}' for i in range(n)]),
           coordinates=rng.normal(size=(n,2)),section_ids=np.repeat('A',n),spatial_valid_mask=np.ones(n,bool))
    return a

def test_null_or_missing_signal_has_no_spatial_split():
    a=fixture()
    z=np.zeros((48,32))
    assert set(refine(a,z,np.ones_like(z,bool),np.ones(48,bool)))=={0}
    assert set(refine(a,z,np.zeros_like(z,bool),np.ones(48,bool)))=={-1}

def test_signed_cna_recovers_distant_groups_and_order_is_equivariant():
    a=fixture()
    y=np.arange(48)%2
    rng=np.random.default_rng(47)
    z=rng.normal(0,.02,(48,32))
    z[:,4:12]+=y[:,None]*1.8
    z[:,20:28]-=y[:,None]*1.4
    allowed=np.arange(48)>2
    groups=refine(a,z,np.isfinite(z),allowed)
    def coassign(g):return g[:,None]==g
    assert np.array_equal(coassign(groups[allowed]),coassign(y[allowed]))
    assert np.all(groups[~allowed]==-1)
    permutation=rng.permutation(48)
    b={k:(v[permutation] if k!='bin_chromosomes' else v) for k,v in a.items()}
    reordered=refine(b,z[permutation],np.isfinite(z[permutation]),allowed[permutation])
    assert np.array_equal(coassign(groups[permutation]),coassign(reordered))

def test_packet_reaches_parent_and_denovo_only_receives_method_design():
    prompt,files=workers.dual_development_context('parent',1,'developer','',{})
    card=json.loads(files[workers.PARENT_PARTITION_REFERENCE])['segment_refinement']
    assert card['source']==(R/'segment_refinement.py').read_text()
    assert hashlib.sha256(card['source'].encode()).hexdigest()==card['source_sha256']
    assert 'selectable control' in prompt
    blind,files=workers.dual_development_context('denovo',1,'developer','',{})
    assert not files and 'reference-free observation arm' in blind
    assert 'segment_refinement' not in blind and 'v91' not in blind.lower()
    assert card['source'] not in blind

def test_case_counts_do_not_change_merit_or_expose_qualification():
    cases=[dict(id=str(i),reference_mode='supplied',stratum='distributional',status='evaluated',
                predicted_clones=k,matched_clones=h) for i,(k,h) in enumerate([(0,0),(1,0),(3,2)])]
    obs=dict(measurement_identity=dict(candidate_id='r',code_sha256='a'*64),gates={'checks':{}},
             wgd=dict(cases=cases,by_reference={'supplied':{}},metrics={}),
             consumed_validation={'private_qualification':1})
    out=development_branches.development_profile(obs)
    assert out['membership_diagnostics']['supplied']==dict(cases=3,zero_group_cases=1,single_group_cases=1,
        multiple_group_cases=1,unmatched_predictions=2,cases_with_match=1,predicted=4,matched=2)
    assert 'private_qualification' not in str(out)
    assert development_branches.compare_profiles(out,out)['closer_to_gate']==[]
