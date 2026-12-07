
from pathlib import Path
import subprocess
import sys
import numpy as np
from bioalgo import partition_specialist as ps


def test_same_and_distinct_region_fates_are_independent_of_numeric_ids():
    # Two sections; one repeated tumour clone, a separate tumour, and a normal region.
    sections=np.repeat([8,8,31,31],6)
    proposed=np.repeat([25,300,25,99],6)
    truth={'pure_mask':np.ones(24,bool),'clone_labels':np.repeat([5,11,5,0],6)}
    labels=np.repeat([43,43,43,-1],6)
    stats=ps.proposal_transition_counts(proposed,{'linked':labels},sections,truth)['linked']
    assert stats['interpretable_regions']==4 and stats['normal_regions_assigned']==0
    assert stats['within_distinct_tumour_pairs_grouped']==stats['within_distinct_tumour_pairs']==1
    assert stats['across_distinct_tumour_pairs_grouped']==stats['across_distinct_tumour_pairs']==1
    assert stats['across_same_tumour_pairs_grouped']==stats['across_same_tumour_pairs']==1
    assert stats['tumour_regions_unassigned']==stats['tumour_regions_split_or_partially_assigned']==0
    order=np.arange(23,-1,-1)
    rr=ps.proposal_transition_counts(proposed[order],{'linked':labels[order]},sections[order],{k:v[order] for k,v in truth.items()})
    assert rr['linked']==stats


def test_drop_fragment_and_insufficient_truth_support_are_counted_separately():
    proposed=np.repeat([1,5,9,10,18],5)
    dest=np.array([-1]*5+[7,7,7,9,9]+[57,57,57,57,4]+[2]*5+[23]*5)
    truth={'pure_mask':np.array([True]*19+[False]+[True]*5),
           'clone_labels':np.array([3]*5+[19]*5+[0,0,0,0,3]+[2]*5+[1,1,1,2,2])}
    st=ps.proposal_transition_counts(proposed,{'returned':dest},np.zeros(25),truth)['returned']
    assert st['interpretable_regions']==3 and st['other_regions']==2
    assert st['tumour_regions_unassigned']==1 and st['tumour_regions_split_or_partially_assigned']==1
    assert st['normal_regions_assigned']==1 and st['within_distinct_tumour_pairs_grouped']==0
    assert st['within_distinct_tumour_pairs']==1
    assert ps.proposal_transition_counts(proposed,{},np.zeros(25),truth)=={}


def test_module_driver_writes_optional_linked_labels_and_preserves_return(tmp_path):
    (tmp_path/'partition_head.py').write_text("import numpy as np\ndef partition(obs):\n    a=np.arange(len(obs['spot_ids']),dtype=np.int64)\n    report_membership('proposed',a)\n    report_membership('linked',a//2)\n    report_membership('joined',a//3)\n    report_membership('admitted',a//4)\n    return a//3,np.zeros(len(a),dtype=bool)\n")
    (tmp_path/'driver.py').write_text(ps.DRIVER)
    n=15
    np.savez(tmp_path/'in.npz',spot_ids=np.arange(n))
    subprocess.run([sys.executable,str(tmp_path/'driver.py'),'--input',str(tmp_path/'in.npz'),'--output',str(tmp_path/'out.npz')],check=True)
    arrays={};values=ps.stage_measurements(tmp_path,n,None,sections=np.zeros(n),arrays=arrays)
    assert set(values)==set(arrays)=={'proposed','linked','joined','admitted'}
    assert np.array_equal(arrays['linked'],np.arange(n)//2)
    assert np.array_equal(ps.read_output(tmp_path/'out.npz',n)[0],np.arange(n)//3)


def test_reference_feedback_depends_on_intermediate_recovery_and_fitted_tumour_contamination():
    import copy
    score={'results':{'inferred':{'planned':4,'scored':4,'groups':0,'truth':12}},
           'membership_stages':{'inferred':{'proposed':{'matched':7}}},
           'background':{'inferred':{'pure_tumour':100,'pure_tumour_in_fitted_reference':72}}}
    context=ps.ambiguous_reference_feedback(score)
    assert context['matched_before_confirmation']==7 and context['pure_tumour_spots_in_fitted_background']==72
    for path,key,value in [('results','scored',3),('results','groups',2),('background','pure_tumour_in_fitted_reference',2)]:
        adjusted=copy.deepcopy(score);adjusted[path]['inferred'][key]=value
        assert ps.ambiguous_reference_feedback(adjusted) is None
    score['membership_stages']['inferred']['proposed']['matched']=0
    assert ps.ambiguous_reference_feedback(score) is None
