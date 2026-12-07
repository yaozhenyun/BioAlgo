import numpy as np
import pytest
from bioalgo import partition_specialist as specialist


def test_group_transfer_survives_label_permutation_and_distinguishes_merging_and_loss():
    before = [9,9,9,9, 4,4,4,4, 8,8, 7,7, -1,-1]
    after =  [3,3,3,-1, 3,3,3,3, 0,2, -1,-1, 2,-1]
    counts = specialist.group_transfer_counts(before, after)
    assert counts == dict(module_groups=4, entirely_lost=1, split_across_outputs=1,
                          joined_into_shared_output=2, majority_in_one_output=2, spots_lost=3, spots_added=1)
    relabeled = np.array(after)
    for old, new in [(3,190),(0,911),(2,75)]:
        relabeled[np.array(after)==old] = new
    assert specialist.group_transfer_counts(before, relabeled) == counts


def test_group_transfer_handles_empty_cases_and_rejects_different_axes():
    assert specialist.group_transfer_counts([-1,-1], [8,8])['spots_added'] == 2
    assert specialist.group_transfer_counts([9,4], [-1,-1])['entirely_lost'] == 2
    assert specialist.group_transfer_counts([], [])['module_groups'] == 0
    with pytest.raises(ValueError):
        specialist.group_transfer_counts([1], [1,2])
