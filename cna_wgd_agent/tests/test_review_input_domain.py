"""Reachable multimodal exporter inputs and actual controller review delivery."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest

from bioalgo import copykat_capabilities, copykat_campaign
from bioalgo.review_input_domain import implementation_input_domain_files, DOMAIN_REVIEW_INSTRUCTIONS
from bioalgo.copykat_multimodal import multimodal_policy
from test_copykat_campaign_flow import framework
from test_copykat_multimodal_campaign import multimodal


def test_policy_binds_complete_exporter_and_unchanged_frozen_science():
    files = implementation_input_domain_files("Frozen task contract")
    policy = json.loads(files["input-domain-policy.json"])
    source = Path(copykat_capabilities.__file__).read_bytes()
    assert files["input-exporter-source.txt"].encode() == source
    assert policy["exporter"]["sha256"] == hashlib.sha256(source).hexdigest()
    assert policy["frozen_multimodal_policy"] == multimodal_policy()
    assert files["task_contract.md"] == "Frozen task contract"
    assert set(policy["exporter"]["functions"]) == {
        "absent_image_arrays", "inspect_image_alignment", "multimodal_arrays", "prepare_capability_view"}
    for name, location in policy["exporter"]["functions"].items():
        assert source.decode().splitlines()[location["start"] - 1].startswith("def " + name + "(")
    assert policy["review_rule"] == DOMAIN_REVIEW_INSTRUCTIONS


def test_unverified_spatial_export_accepts_explicit_absence_and_rejects_image_combination(tmp_path):
    observation = tmp_path / "observation.json"
    arrays = {"spot_ids": np.array(["a", "b"]), "coordinates": np.array([[0., 0.], [3., 4.]]),
              "spatial_valid_mask": np.array([False, True])}
    metadata = {"source_quality_policy": "rna_only_spatial_unverified", "morphology_kind": "absent"}
    observation.write_text(json.dumps(metadata))
    result = copykat_capabilities.multimodal_arrays(observation, arrays)
    assert not bool(result["image_available"])
    assert result["image_rgb"].shape == (0, 0, 3)
    assert not result["image_mask"].any()
    assert np.array_equal(result["spatial_valid_mask"], arrays["spatial_valid_mask"])
    assert np.array_equal(result["coordinates"], arrays["coordinates"])
    assert np.array_equal(result["image_coordinates"], np.zeros((2, 2)))
    observation.write_text(json.dumps({**metadata, "morphology_kind": "actual_he"}))
    with pytest.raises(ValueError, match="absent image"):
        copykat_capabilities.multimodal_arrays(observation, arrays)
    observation.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="explicit validity mask"):
        copykat_capabilities.multimodal_arrays(observation, {k:v for k,v in arrays.items() if k != "spatial_valid_mask"})


def test_actual_controller_supplies_domain_context_to_implementation_review(multimodal, monkeypatch):
    fixture = multimodal
    fixture.options["image_gain"] = False
    fixture.config["max_rounds"] = 1
    old_run = copykat_campaign.DeepAgentsWorker.run
    seen = []
    def run(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        if role == "code_reviewer" and initial_files and "candidate_identity.json" in initial_files:
            policy = json.loads(initial_files["input-domain-policy.json"])
            assert policy["frozen_multimodal_policy"] == multimodal_policy()
            assert initial_files["input-exporter-source.txt"] == Path(copykat_capabilities.__file__).read_text()
            assert DOMAIN_REVIEW_INSTRUCTIONS in prompt
            assert "task_contract.md" in initial_files
            seen.append(policy["exporter"]["sha256"])
        return old_run(self, role, prompt, output, required_artifacts,
                       initial_files=initial_files, **kwargs)
    monkeypatch.setattr(copykat_campaign.DeepAgentsWorker, "run", run)
    result = copykat_campaign.run_campaign(fixture.root, fixture.config, "input-domain-delivery")
    assert result["status"] == "not_qualified"
    assert seen
    assert not fixture.verification_calls and not fixture.replays
