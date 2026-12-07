"""Search counts each shared observation once; acceptance itself is untouched."""
import copy

import pytest

from bioalgo.copykat_campaign_runtime import search_merit


def gate(local_passed, shared_passed):
    shared = {'semantics': True, **{'real_' + str(i): i < shared_passed - 1 for i in range(8)}}
    children = {}
    for seed, number in enumerate(local_passed):
        children[str(seed)] = {'checks': {**shared, **{'simulation_' + str(i): i < number for i in range(9)}},
                               'simulation_improvements': {'PCC': .02, 'Macro_AUC': .01}}
    return {'checks': shared, 'per_seed': children}


def test_shared_three_failures_do_not_become_nine_failures():
    # a2's check counts: seed had19/27 local checks and9/9 shared checks;
    # r2 had27/27 local checks and6/9 shared checks. Same P6 measured once.
    seed, revision = gate([8, 6, 5], 9), gate([9, 9, 9], 6)
    untouched = copy.deepcopy([seed, revision])
    assert search_merit(seed)[0] == pytest.approx(28 / 36)
    assert search_merit(revision)[0] == pytest.approx(33 / 36)
    assert search_merit(revision) > search_merit(seed)
    assert [seed, revision] == untouched


def test_seed_specific_failures_still_count_separately():
    first = gate([9, 9, 9], 9)
    second = gate([9, 8, 9], 9)
    assert search_merit(first)[0] == 1
    assert search_merit(second)[0] == pytest.approx(35 / 36)


def test_shared_results_cannot_disagree_between_seed_copies():
    document = gate([9, 9, 9], 9)
    document['per_seed']['1']['checks']['real_0'] = False
    with pytest.raises(ValueError, match='Inconsistent shared'):
        search_merit(document)


def test_weakest_simulation_margin_and_single_panel_compatibility():
    document = gate([9, 9, 9], 9)
    document['per_seed']['2']['simulation_improvements']['PCC'] = -.02
    assert search_merit(document) == (1, -.02)
    assert search_merit(document['per_seed']['0']) == (1, .01)
    assert search_merit(None) == (-1, -1)


def test_supplemental_failure_affects_parent_selection_but_does_not_rewrite_gate():
    completed = gate([9, 9, 9], 9)
    completed["qualified"] = True
    completed["checks"].update(supplemental_copykat_region_execution=True,
                               supplemental_copykat_mean_PCC_noninferiority=True)
    failed = copy.deepcopy(completed)
    failed["qualified"] = False
    failed["checks"]["supplemental_copykat_region_execution"] = False
    unchanged = copy.deepcopy([completed, failed])
    assert search_merit(completed) == (1., .01)
    assert search_merit(failed)[0] == pytest.approx(37 / 38)
    assert search_merit(completed) > search_merit(failed)
    assert [completed, failed] == unchanged


@pytest.mark.parametrize("seed_count", [1, 3])
def test_shared_supplemental_check_counts_once_even_when_copied_to_seeds(seed_count):
    document = gate([9] * seed_count, 9)
    document["checks"]["supplemental_copykat_region_execution"] = False
    expected = (9 + 9 * seed_count) / (10 + 9 * seed_count)
    assert search_merit(document)[0] == pytest.approx(expected)
    for child in document["per_seed"].values():
        child["checks"]["supplemental_copykat_region_execution"] = False
    assert search_merit(document)[0] == pytest.approx(expected)


def test_supplemental_top_level_and_seed_copy_cannot_disagree():
    document = gate([9, 9, 9], 9)
    document["checks"]["supplemental_copykat_region_execution"] = True
    document["per_seed"]["1"]["checks"]["supplemental_copykat_region_execution"] = False
    with pytest.raises(ValueError, match="Inconsistent shared supplemental"):
        search_merit(document)


def test_single_panel_supplemental_check_is_not_counted_twice():
    document = gate([9], 9)["per_seed"]["0"]
    document["checks"]["supplemental_copykat_region_execution"] = False
    assert search_merit(document)[0] == pytest.approx(18 / 19)
