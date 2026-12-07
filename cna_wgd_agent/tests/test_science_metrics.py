import json
from pathlib import Path
import numpy as np
import pytest

from bioalgo.evaluators import e1, e2, e3, e4, e5, evaluate_bundle, validate_bundle
from bioalgo.morphology import patch_alignment_error
from bioalgo.reference import load_arrays, run_reference
from bioalgo.simulation import apply_events, generate_world, generate_nonidentifiable_pair, sample_zinb


def test_event_arithmetic_and_persistent_loss():
    initial = np.ones((6, 2), int)
    final = apply_events(initial, [{"kind": "loss", "start": 1, "end": 3, "allele": 1},
                                   {"kind": "wgd"}, {"kind": "gain", "start": 1, "end": 3, "allele": 1}])
    assert np.array_equal(final[1:3], [[2, 0], [2, 0]])
    restored = apply_events(final, [{"kind": "restore", "start": 1, "end": 2, "allele": 1}])
    assert restored[1, 1] == 1
    assert np.all(initial == 1)


def test_e1_known_arrays_events_and_missingness():
    y = np.array([[0., .5, .5, -.6, 0.]])
    chrom, start, end = np.array(["1"] * 5), np.arange(5) * 100, (np.arange(5) + 1) * 100
    perfect = e1.evaluate(y, y, chrom, start, end)
    assert perfect["pearson"] == pytest.approx(1)
    assert perfect["gain_f1"] == perfect["loss_f1"] == perfect["altered_region_iou_bp"] == 1
    assert perfect["event_matching_recall"] == 1 and perfect["boundary_error_bp"] == 0
    mask = np.array([[True, True, False, True, True]])
    missing = e1.evaluate(y, y, chrom, start, end, mask)
    assert missing["coverage"] == .8 and missing["outside_common_intersection"] == 1
    constant = e1.evaluate(y, np.zeros_like(y), chrom, start, end)
    assert constant["pearson"] is None and constant["constant_prediction"]
    assert constant["boundary_error_bp"] is None and constant["event_matching_recall"] == 0


def test_paper_profile_function_reproduction_against_known_macro_sweep():
    from sklearn.metrics import f1_score
    labels = np.array([-1, -1, 0, 0, 1, 1])
    scores = np.array([-.7, -.1, -.2, .2, .1, .7])
    expected = max(f1_score(labels, np.where(scores < loss, -1, np.where(scores > gain, 1, 0)), average="macro")
                   for loss in [-.7, -.2, -.1, 0] for gain in [0, .1, .2, .7])
    result = e1.paper_profile_metrics(labels, labels.astype(float), scores)
    assert result["Max_Macro_F1"] == pytest.approx(expected)
    assert result["threshold_status"].startswith("oracle")
    frozen = e1.paper_profile_metrics(labels, labels.astype(float), scores, frozen_thresholds=(-.25, .25))
    assert frozen["Frozen_Macro_F1"] == pytest.approx(f1_score(labels, [-1, 0, 0, 0, 0, 1], average="macro"))
    absent = e1.paper_profile_metrics([0, 0], [0, 0], [0, 0])
    assert absent["Max_Macro_F1"] == 1 and absent["Gain_AUC"] is None


def test_reciprocal_event_matching_one_to_one():
    truth = [{"chromosome": "1", "start": 0, "end": 100, "state": 1}, {"chromosome": "1", "start": 120, "end": 200, "state": 1}]
    pred = [{"chromosome": "1", "start": 10, "end": 100, "state": 1}]
    result = e1.match_events(truth, pred)
    assert result["matched_events"] == 1
    assert result["event_matching_recall"] == .5
    assert result["boundary_error_bp"] == 5


def test_e2_calibration_exclusion_and_abstention():
    result = e2.evaluate([0, 0, 1, 1], [.8, .1, .9, np.nan], calibration_mask=[1, 0, 0, 0])
    assert result["n_eligible"] == 3 and result["n_callable"] == 2
    assert result["mcc"] == 1 and result["coverage"] == pytest.approx(2 / 3)
    assert result["failure_aware_accuracy"] == pytest.approx(2 / 3)


def test_e3_clone_permutations_and_unmatched_profiles():
    result = e3.evaluate([0, 0, 1, 1], [5, 5, 9, 9], [[0, 0, 0], [.5, -.5, 0]],
                         [[.5, -.5, 0], [0, 0, 0], [2, 2, 2]], predicted_clone_ids=[9, 5, 10])
    assert result["ari"] == result["nmi"] == result["v_measure"] == 1
    assert result["matched_profile_rmse"] == 0 and result["extra_predicted_clones"] == 1
    assert result["branch_discriminative_intervals"] == 2


def test_e4_multisection_known_array():
    result = e4.evaluate([0, 1, 0, 1], [8, 9, 8, 9], ["a", "a", "b", "b"], np.array([[0, 0], [1, -1], [0, 0], [1, -1]]))
    assert result["n_cross_section_pairs"] == 4
    assert result["same_clone_consistency"] == result["different_clone_specificity"] == 1
    assert result["matched_clone_section_profile_rmse"] == 0
    assert result["tree_status"].startswith("unsupported")


def test_e4_partial_missingness_preserves_denominators():
    result = e4.evaluate([0, 0], [0, 0], ["a", "b"], np.array([[0., np.nan], [1., 2.]]))
    assert result["matched_clone_section_profile_rmse"] == 1
    assert result["profile_common_interval_counts"] == [1]
    json.dumps(result, allow_nan=False)


def test_e5_absent_classes_probabilities_and_unsupported():
    assert e5.evaluate([0, 0], [.1, .2])["auc"] is None
    perfect = e5.evaluate([0, 1], [0, 1])
    assert perfect["auc"] == 1 and perfect["brier"] == 0
    assert e5.evaluate([0, 1])["coverage"] == 0
    with pytest.raises(ValueError, match="Probability"):
        e5.evaluate([0, 1], [.1, 2.])


def test_registration_landmarks():
    result = patch_alignment_error([[0, 0], [1, 2]], [[10, 5], [12, 9]], [[2, 0, 10], [0, 2, 5], [0, 0, 1]])
    assert result["mean_error_pixels"] == 0


def test_zinb_mean_variance_convention():
    # Large deterministic draw verifies size versus inverse-size, not a noisy performance claim.
    draw = sample_zinb(np.random.default_rng(45), np.full(100_000, 10.), dispersion=.2, dropout=0)
    assert abs(draw.mean() - 10) < .12
    assert abs(draw.var() - 30) < .8


def test_world_and_reference_integrated(tmp_path):
    world = generate_world(tmp_path / "world", 7, "wgd", n_spots=32, n_genes=60)
    om, obs = load_arrays(world["observation_manifest"])
    tm, truth = load_arrays(world["truth_manifest"])
    assert np.issubdtype(obs["counts"].dtype, np.integer) and np.all(obs["counts"] >= 0)
    assert np.all(truth["total_copy"] == truth["allele_copy"].sum(axis=2))
    assert not any(x in om for x in ("seed", "scenario", "truth_manifest", "wgd"))
    assert np.allclose(truth["rna_weights"].sum(axis=1), 1)
    prediction = run_reference(world["observation_manifest"], tmp_path / "prediction", "spatial")
    results = evaluate_bundle(world["observation_manifest"], world["truth_manifest"], prediction)
    assert set(results) >= {"E1", "E2", "E3", "E4", "E5"}
    assert results["E5"]["status"] == "unsupported"
    assert results["E1"]["coverage"] == 1
    json.dumps(results, allow_nan=False)


def test_exact_observation_pair_and_consistent_inference(tmp_path):
    worlds = generate_nonidentifiable_pair(tmp_path, seed=8, n_spots=24, n_genes=30)
    _, left = load_arrays(worlds[0]["observation_manifest"])
    _, right = load_arrays(worlds[1]["observation_manifest"])
    assert all(np.array_equal(left[k], right[k]) for k in left)
    _, a_truth = load_arrays(worlds[0]["truth_manifest"])
    _, b_truth = load_arrays(worlds[1]["truth_manifest"])
    assert not a_truth["wgd_section"].any() and b_truth["wgd_section"].all()
    assert np.all(b_truth["allele_copy"][0] == 1)
    pa = run_reference(worlds[0]["observation_manifest"], tmp_path / "pa")
    pb = run_reference(worlds[1]["observation_manifest"], tmp_path / "pb")
    _, a = load_arrays(pa)
    _, b = load_arrays(pb)
    assert all(np.array_equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("corruption", ["spot_ids", "starts", "callable_mask", "genome_build", "signal_units"])
def test_bundle_rejects_contract_corruption(tmp_path, corruption):
    world = generate_world(tmp_path / "world", 2, n_spots=24, n_genes=30)
    prediction = Path(run_reference(world["observation_manifest"], tmp_path / "prediction"))
    manifest, arrays = load_arrays(prediction)
    if corruption in {"genome_build", "signal_units"}:
        manifest[corruption] = "invalid"
        prediction.write_text(json.dumps(manifest), encoding="utf-8")
    else:
        if corruption == "spot_ids":
            arrays[corruption] = arrays[corruption][::-1]
        elif corruption == "starts":
            arrays[corruption][0] += 1
        else:
            arrays[corruption] = arrays[corruption].astype(int)
        np.savez_compressed(prediction.parent / "predictions.npz", **arrays)
    with pytest.raises(ValueError):
        validate_bundle(world["observation_manifest"], prediction, world["truth_manifest"])


def test_split_streams_and_depth_pair(tmp_path):
    a = generate_world(tmp_path / "a", 19, "depth_matched", wgd_history=False, n_spots=24, n_genes=30)
    b = generate_world(tmp_path / "b", 19, "depth_matched", wgd_history=True, n_spots=24, n_genes=30)
    c = generate_world(tmp_path / "c", 19, "depth_matched", split="evaluation", n_spots=24, n_genes=30)
    _, aa = load_arrays(a["observation_manifest"])
    _, bb = load_arrays(b["observation_manifest"])
    _, cc = load_arrays(c["observation_manifest"])
    assert np.array_equal(aa["counts"].sum(axis=1), bb["counts"].sum(axis=1))
    assert not np.array_equal(aa["spot_ids"], cc["spot_ids"])
    result = e5.evaluate_wgd_cohort([a, b])
    assert result["library_size_only_diagnostic"]["auc"] == .5
    assert result["n_independent_seed_units"] == 1


def test_reference_free_condition_and_observation_identity(tmp_path):
    a = generate_world(tmp_path / "a", 16, "cna", n_spots=24, n_genes=30)
    b = generate_world(tmp_path / "b", 16, "cna", n_spots=24, n_genes=30, supplied_reference=False)
    am, aa = load_arrays(a["observation_manifest"])
    bm, bb = load_arrays(b["observation_manifest"])
    assert np.array_equal(aa["counts"], bb["counts"])
    assert not bb["reference_mask"].any() and bm["information_tier"] == "reference_free"
    assert am["id"] != bm["id"]
    prediction = run_reference(b["observation_manifest"], tmp_path / "p")
    result = evaluate_bundle(b["observation_manifest"], b["truth_manifest"], prediction)
    assert result["E2"]["calibration_labels_excluded"] == 0
