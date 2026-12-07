"""Candidate I/O regression for coordinates with and without an explicit mask."""
import json
from pathlib import Path

import numpy as np
import pytest

from bioalgo import copykat_capabilities, copykat_campaign, copykat_multimodal
from bioalgo.autonomous_semantics import _export_transport
from bioalgo.fixed_evaluation import evaluation_identity
from bioalgo.live import export_candidate_inputs
from bioalgo.review_input_domain import implementation_input_domain_files
from bioalgo.simulation import generate_world


def test_semantic_and_application_archives_agree_on_implicit_validity(tmp_path):
    world = generate_world(tmp_path / 'world', 19, 'cna', n_spots=24, n_genes=30)
    observation = Path(world['observation_manifest'])
    manifest = json.loads(observation.read_text())
    with np.load(observation.parent / manifest['arrays_file'], allow_pickle=False) as source:
        assert 'spatial_valid_mask' not in source
        original = {key: source[key] for key in source.files}
    semantic = _export_transport(tmp_path/'semantic', original, manifest, 'npz_multimodal_v2')
    ordinary = export_candidate_inputs(observation, tmp_path/'ordinary', io_contract='npz_multimodal_v2')
    for archive in (semantic, ordinary):
        with np.load(archive, allow_pickle=False) as saved:
            assert saved['spatial_valid_mask'].dtype == bool
            np.testing.assert_array_equal(saved['spatial_valid_mask'], np.ones(24, dtype=bool))
            np.testing.assert_array_equal(saved['coordinates'], original['coordinates'])
            np.testing.assert_array_equal(saved['counts'], original['counts'])
            assert not saved['image_available'] and not saved['image_mask'].any()


def test_explicit_mask_survives_export_and_unverified_rows_require_it(tmp_path):
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps({'morphology_kind':'absent', 'source_quality_policy':'rna_only_spatial_unverified'}))
    arrays = {'spot_ids':np.array(['a','b']), 'coordinates':np.array([[5.,2.],[0.,0.]])}
    with pytest.raises(ValueError, match='requires an explicit validity mask'):
        copykat_capabilities.multimodal_arrays(path, arrays)
    valid = np.array([True,False])
    actual = copykat_capabilities.multimodal_arrays(path, {**arrays, 'spatial_valid_mask':valid})
    np.testing.assert_array_equal(actual['spatial_valid_mask'], valid)
    assert not actual['image_available'] and not actual['image_mask'].any()


def test_bound_adapter_separates_fixed_result_identity(tmp_path):
    before = evaluation_identity(tmp_path, {}, {})
    bound = {'bioalgo.copykat_capabilities':{'sha256':'a'*64}}
    after = evaluation_identity(tmp_path, {'effective_workflow_sources':{'modules':bound}}, {})
    assert 'effective:bioalgo.copykat_capabilities' not in before['implementation']
    assert after['implementation']['effective:bioalgo.copykat_capabilities'] == 'a'*64


def test_model_and_reviewer_see_same_archive_contract():
    task = copykat_campaign._legacy_campaign_candidate_contract(copykat_multimodal.multimodal_policy(), 600)
    assert 'always includes a bool spatial_valid_mask' in task
    assert 'Coordinate validity and image_mask/image_available are independent' in task
    docs = implementation_input_domain_files(task)
    policy = json.loads(docs['input-domain-policy.json'])
    assert 'Candidate NPZ views include a boolean spatial_valid_mask' in '\n'.join(policy['invariants'])
    assert 'np.ones(n, dtype=bool)' in docs['input-exporter-source.txt']
