from copy import deepcopy
from bioalgo.partition_pilot import faithful_control

def test_full_runtime_memberships_and_references_are_checked_in_both_modes():
    row = dict(planned=2,compared=2,identical_partitions=2,reference_masks_changed=0,
               module_matches=3,full_candidate_matches=3)
    packet = dict(supplied={'planned':2},inferred={'planned':2},
                  module_comparison={'module':'chosen','by_reference':{'supplied':row,'inferred':row}})
    assert faithful_control(packet,'chosen')
    assert not faithful_control(packet,'other')
    for mode in ('supplied','inferred'):
        for key, value in [('compared',1),('reference_masks_changed',1),('identical_partitions',1)]:
            bad = deepcopy(packet)
            bad['module_comparison']['by_reference'][mode] = dict(row, **{key:value})
            assert not faithful_control(bad,'chosen')
    assert not faithful_control(None,'chosen')

def test_control_is_promoted_only_on_a_measured_gain_without_regressions():
    from bioalgo.partition_pilot import should_promote_control
    def result(hit, pred, neg=0):
        counts = dict(planned=2,evaluated=2,matched=hit,predicted=pred,truth=6)
        negative = dict(planned=2,evaluated=2,called=neg)
        return dict(supplied=counts,inferred=counts,null=negative,transcriptional=negative)
    assert should_promote_control(result(0,2),result(3,4))
    assert not should_promote_control(result(2,3),result(3,8))
    assert not should_promote_control(result(2,3),result(3,4,1))
    assert not should_promote_control(result(2,3),result(2,3))
