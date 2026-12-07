"""Offline delivery and input-boundary regressions; no model or candidate execution."""
from copy import deepcopy
import json
import re

import numpy as np
import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo import copykat_multimodal_runtime as runtime
from bioalgo.autonomous_semantics import _reference_output_check, reference_edge_probes
from bioalgo.binning import build_gene_bins
from bioalgo.copykat_protocol import matched_scores
from bioalgo.design_review import DesignReviewContext, design_review_packet
from bioalgo.provider import ProviderError
from test_copykat_campaign_flow import framework
from test_copykat_multimodal_campaign import multimodal
from test_supplemental_campaign_flow import supplemental
from test_denovo_campaign import denovo


def resources(text, scope):
    match = re.search(r"<configured_" + scope + r"_resources>(.*?)</configured_" + scope + r"_resources>", text, re.S)
    assert match, scope
    return json.loads(match.group(1))


@pytest.mark.parametrize("primary_cap,supplemental_cap,primary_memory,secondary_memory,timeout", [
    (1_230_000, 5_670_000, "5g", "9g", 601),
    (7_890_000, 12_340_000, "7g", "12g", 797),
])
def test_exact_execution_configuration_reaches_idea_developer_and_both_reviews(
    supplemental, denovo, monkeypatch, primary_cap, supplemental_cap,
    primary_memory, secondary_memory, timeout,
):
    # Both fixtures share framework. Their scripted workers and measurement
    # doubles exercise the real controller, binding packets and seals only.
    f = supplemental
    root, config, _, _, _, _ = denovo
    config.update(max_rounds=1, maximum_dense_entries=primary_cap,
                  candidate_execution_limits={"memory_limit": primary_memory, "cpu_limit": 2},
                  candidate_timeout_seconds=timeout)
    config["supplemental_real"].update(maximum_dense_entries=supplemental_cap,
        candidate_execution_limits={"memory_limit": secondary_memory, "cpu_limit": 2},
        candidate_timeout_seconds=timeout + 100)
    f.options["image_gain"] = False
    observed = {"primary_prepare": [], "primary_execution": [], "supplemental_prepare": [], "roles": []}
    old_prepare, old_real = runtime.prepare_multimodal_inputs, runtime.evaluate_multimodal_real
    old_supplemental, old_worker = campaign.prepare_supplemental_real, campaign.DeepAgentsWorker.run

    def prepare(*args, **kwargs):
        observed["primary_prepare"].append(deepcopy(kwargs))
        return old_prepare(*args, **kwargs)

    def real(*args, **kwargs):
        observed["primary_execution"].append(deepcopy({k: kwargs[k] for k in ("limits", "timeout")}))
        return old_real(*args, **kwargs)

    def prepare_supplemental(*args, **kwargs):
        observed["supplemental_prepare"].append(deepcopy(kwargs))
        return old_supplemental(*args, **kwargs)

    def worker(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        files = initial_files or {}
        if role == "idea_generator":
            label, text = "idea", files["task_contract.md"]
        elif role == "developer":
            label, text = "developer", files["development_task.md"]
        elif role == "code_reviewer":
            label = "design_review" if kwargs.get("review_scope") == "fresh_design" else "implementation_review"
            text = files["task_contract.md"]
            if label == "design_review":
                # Validate the actual controller-built packet, rather than
                # checking that a policy sentence occurs in a prompt string.
                ctx = DesignReviewContext(files, kwargs["review_input_contract"], prompt)
                ctx.before_request([{"role": "user", "content": prompt}])
        else:
            return old_worker(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
        observed["roles"].append((label, resources(text, "primary"), resources(text, "supplemental")))
        return old_worker(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)

    monkeypatch.setattr(runtime, "prepare_multimodal_inputs", prepare)
    monkeypatch.setattr(runtime, "evaluate_multimodal_real", real)
    monkeypatch.setattr(campaign, "prepare_supplemental_real", prepare_supplemental)
    monkeypatch.setattr(campaign.DeepAgentsWorker, "run", worker)
    result = campaign.run_campaign(root, config, "configured-domain-fixture")
    assert result["status"] == "not_qualified", result
    assert {row[0] for row in observed["roles"]} == {"idea", "developer", "design_review", "implementation_review"}
    assert len(observed["primary_prepare"]) == len(observed["supplemental_prepare"]) == 1
    assert observed["primary_execution"]
    primary_prepared = observed["primary_prepare"][0]
    secondary_prepared = observed["supplemental_prepare"][0]
    for _, primary, secondary in observed["roles"]:
        assert primary == {"scope": "primary_candidate_execution", "dense_preparation_scope": "primary_real_inputs_only",
            "maximum_dense_entries": primary_prepared["maximum_entries"],
            "candidate_execution_limits": primary_prepared["limits"], "candidate_timeout_seconds": timeout}
        assert secondary == {"scope": "supplemental_real_inputs",
            "maximum_dense_entries": secondary_prepared["maximum_entries"],
            "candidate_execution_limits": secondary_prepared["limits"],
            "candidate_timeout_seconds": secondary_prepared["timeout"]}
        assert primary["maximum_dense_entries"] == primary_cap
        assert secondary["maximum_dense_entries"] == supplemental_cap
        assert primary["candidate_execution_limits"] == {"memory_limit": primary_memory, "cpu_limit": 2}
        assert secondary["candidate_execution_limits"] == {"memory_limit": secondary_memory, "cpu_limit": 2}
        assert secondary["candidate_timeout_seconds"] == timeout + 100
        for executed in observed["primary_execution"]:
            assert executed == {"limits": primary["candidate_execution_limits"], "timeout": primary["candidate_timeout_seconds"]}
    assert not f.replays and not f.verification_calls


def test_bound_review_packet_rejects_a_changed_cap():
    from bioalgo.copykat_cohort import cohort_policy
    files = {"experiment.json": '{"specification":{"resources":"Unmeasured"}}',
             "task_contract.md": campaign.campaign_candidate_contract(cohort_policy(), 603, maximum_dense_entries=1234567)}
    packet, binding = design_review_packet(files)
    changed = dict(files, **{"task_contract.md": files["task_contract.md"].replace('1234567', '7654321')})
    with pytest.raises(ProviderError):
        DesignReviewContext(changed, binding, packet)


def sparse_observed_input():
    return {"counts": np.array([[5, 0, 0, 0], [0, 0, 0, 0], [999, 0, 0, 0],
                                [999, 0, 0, 0], [0, 0, 4, 0]]),
            "count_mask": np.array([[1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0],
                                    [0, 1, 1, 1], [0, 0, 1, 0]], dtype=bool),
            "reference_mask": np.array([1, 0, 0, 0, 0], dtype=bool)}


def test_sparse_zero_median_is_positive_depth_and_masks_do_not_create_depth():
    arrays = sparse_observed_input()
    positive = ((arrays["counts"] > 0) & arrays["count_mask"]).any(axis=1)
    assert positive.tolist() == [True, False, False, False, True]
    assert np.median(arrays["counts"][0, arrays["count_mask"][0]]) == 0
    calls = arrays["count_mask"] & positive[:, None]
    prediction = (np.zeros(calls.shape), calls)
    check = _reference_output_check(arrays, prediction)
    assert check["status"] == "passed" and check["behaviour"] == "valid_inference"
    assert check["called_entries"] == 5
    for row in (1, 2, 3):
        bad = calls.copy()
        bad[row, 1] = True
        invalid = _reference_output_check(arrays, (prediction[0], bad))
        assert invalid["status"] == "failed" and invalid["called_entries_in_zero_depth_rows"] == 1
    altered = deepcopy(arrays)
    altered["counts"][~altered["count_mask"]] = 12345
    assert _reference_output_check(altered, prediction) == check


def test_singleton_and_empty_reference_abstention_is_valid_but_cannot_pass_coverage():
    arrays = sparse_observed_input()
    probes, info = reference_edge_probes(arrays)
    assert info["source_positive_depth_reference_spots"] == 1
    assert info["truth_used"] is info["accuracy_evaluated"] is False
    for name, probe in probes.items():
        assert np.array_equal(probe["counts"], arrays["counts"])
        assert np.array_equal(probe["count_mask"], arrays["count_mask"])
        assert int(probe["reference_mask"].sum()) == (1 if name == "single-reference" else 0)
        signal = np.zeros(probe["counts"].shape)
        calls = np.zeros(signal.shape, dtype=bool)
        check = _reference_output_check(probe, (signal, calls))
        assert check["status"] == "passed" and check["behaviour"] == "explicit_abstention"
        positive = ((probe["counts"] > 0) & probe["count_mask"]).any(axis=1)
        domain = probe["count_mask"] & positive[:, None]
        with pytest.raises(ValueError, match="drops frozen CopyKAT-called entries"):
            matched_scores(signal, calls, signal, domain, domain)


@pytest.mark.parametrize("lengths,genes_per_bin", [([1, 3, 9], 4), ([25, 26, 49], 25), ([2, 2, 1], 50)])
def test_host_bin_shape_preserves_partial_chromosome_bins(lengths, genes_per_bin):
    chromosomes = np.concatenate([np.repeat(str(i + 1), length) for i, length in enumerate(lengths)])
    genes = len(chromosomes)
    axes = {"gene_ids": np.array([f"g{i}" for i in range(genes)]), "chromosomes": chromosomes,
            "starts": np.arange(genes), "ends": np.arange(genes) + 1}
    bins = build_gene_bins(axes, genes_per_bin)
    width = len(bins["bin_ids"])
    assert width == sum((length + genes_per_bin - 1) // genes_per_bin for length in lengths)
    assert width <= genes and bins["bin_gene_counts"].sum() == genes
    assert np.all(bins["bin_gene_counts"] > 0)
