"""Small transport/provenance fixtures; never a claim of biological performance."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from bioalgo.copykat_capabilities import (absent_image_arrays, inspect_image_alignment,
    multimodal_arrays, prepare_capability_view, verify_image_pair, evaluate_reference_free,
    summarize_reference_rows, recompute_reference_free)
from bioalgo.live import export_candidate_inputs, MULTIMODAL_CANDIDATE_CONTRACT
from bioalgo.simulation import generate_world
from bioalgo.util import read_json, write_json, sha256


def real_fixture(tmp_path):
    world = generate_world(tmp_path / 'source', 13, 'cna', n_spots=24, n_genes=30)
    obs = Path(world['observation_manifest'])
    meta = read_json(obs)
    with np.load(obs.parent / meta['arrays_file'], allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    arrays['spot_ids'] = np.asarray([str(i) + 'x1' for i in range(24)])
    arrays['coordinates'] = np.c_[np.arange(24) + 2., np.full(24, 10.)]
    np.savez_compressed(obs.parent / meta['arrays_file'], **arrays)
    image = obs.parent / 'section.jpg'
    Image.fromarray(np.full((40, 40, 3), 150, dtype=np.uint8)).save(image)
    table = obs.parent / 'spot_data-selection-test.tsv'
    table.write_text('x\ty\tpixel_x\tpixel_y\n' + ''.join(f'{i}\t1\t{i+2}\t10\n' for i in range(24)))
    meta.update(origin='real', real_data=True, morphology_kind='actual_he', image_path=str(image),
                coordinate_units='source_full_resolution_image_pixel', arrays_sha256=sha256(obs.parent/meta['arrays_file']),
                source_files={image.name: {'name': str(image), 'sha256': sha256(image)},
                              table.name: {'name': str(table), 'sha256': sha256(table)}})
    write_json(obs, meta)
    return obs, arrays


def test_contract_optional_reference_and_actual_image():
    assert 'MUST infer a robust normal/reference' in MULTIMODAL_CANDIDATE_CONTRACT
    assert 'All-abstain output does not pass' in MULTIMODAL_CANDIDATE_CONTRACT
    assert 'otherwise explicitly abstain with a valid all-False' not in MULTIMODAL_CANDIDATE_CONTRACT
    absent = absent_image_arrays(4)
    assert absent['image_rgb'].shape == (0, 0, 3)
    assert not absent['image_available'] and not absent['image_mask'].any()


def test_legacy_export_stays_rna_and_v2_never_uses_synthetic_image(tmp_path):
    world = generate_world(tmp_path / 'world', 14, 'cna', n_spots=24, n_genes=30)
    legacy = export_candidate_inputs(world['observation_manifest'], tmp_path / 'legacy')
    new = export_candidate_inputs(world['observation_manifest'], tmp_path / 'v2', io_contract='npz_multimodal_v2')
    with np.load(legacy, allow_pickle=False) as a, np.load(new, allow_pickle=False) as b:
        assert 'coordinates' not in a.files and 'image_rgb' not in a.files
        assert not b['image_available']
        assert 'morphology_features' not in b.files
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])


def test_reference_view_preserves_rna_and_hides_only_calibration(tmp_path):
    obs, arrays = real_fixture(tmp_path)
    original_sha = sha256(obs)
    view = prepare_capability_view(obs, tmp_path / 'no-ref', reference_mode='inferred')
    with np.load(Path(view).parent / 'observations.npz', allow_pickle=False) as saved:
        assert not saved['reference_mask'].any()
        for key in ('counts', 'count_mask', 'gene_ids', 'coordinates'):
            np.testing.assert_array_equal(saved[key], arrays[key])
    assert sha256(obs) == original_sha
    assert read_json(view)['information_tier'] == 'rna_reference_free'


def test_actual_image_pair_bound_and_coordinates_exact(tmp_path):
    obs, arrays = real_fixture(tmp_path)
    inspection = inspect_image_alignment(obs)
    assert inspection['n_aligned_spots'] == 24
    image = multimodal_arrays(obs, arrays)
    assert image['image_available'] and image['image_mask'].all()
    np.testing.assert_array_equal(image['image_coordinates'], arrays['coordinates'])
    with_he = prepare_capability_view(obs, tmp_path / 'he', with_image=True)
    without = prepare_capability_view(obs, tmp_path / 'rna')
    assert verify_image_pair(with_he, without)['paired_inputs_verified']
    with pytest.raises(ValueError, match='actual-H&E'):
        verify_image_pair(without, without)
    meta = read_json(with_he)
    Image.fromarray(np.zeros((40, 40, 3), dtype=np.uint8)).save(meta['image_path'])
    with pytest.raises(ValueError, match='image changed'):
        verify_image_pair(with_he, without)


def test_unaligned_coordinates_and_unbound_images_rejected(tmp_path):
    obs, arrays = real_fixture(tmp_path)
    with pytest.raises(ValueError, match='coordinates differ'):
        inspect_image_alignment(obs, coordinates=arrays['coordinates'] + 1, spot_ids=arrays['spot_ids'])
    meta = read_json(obs)
    meta['source_files'] = {}
    write_json(obs, meta)
    with pytest.raises(ValueError, match='matching hashed acquisition'):
        multimodal_arrays(obs, arrays)


@pytest.mark.parametrize('defect',[None,'missing','integer','wrong_shape','undeclared','with_image'])
def test_explicit_spatial_validity_forwarding_and_validation(tmp_path,defect):
    obs,arrays=real_fixture(tmp_path)
    meta=read_json(obs)
    meta.update(morphology_kind='absent',source_quality_policy='rna_only_spatial_unverified')
    arrays['spatial_valid_mask']=np.arange(24)%2==0
    if defect=='missing': del arrays['spatial_valid_mask']
    if defect=='integer': arrays['spatial_valid_mask']=arrays['spatial_valid_mask'].astype(np.int8)
    if defect=='wrong_shape': arrays['spatial_valid_mask']=np.ones((24,1),bool)
    if defect=='undeclared': del meta['source_quality_policy']
    if defect=='with_image': meta['morphology_kind']='actual_he'
    write_json(obs,meta)
    if defect:
        with pytest.raises(ValueError,match='validity mask|spatial uncertainty'):
            multimodal_arrays(obs,arrays)
    else:
        exported=multimodal_arrays(obs,arrays)
        assert np.array_equal(exported['spatial_valid_mask'],arrays['spatial_valid_mask'])
        assert exported['spatial_valid_mask'].dtype==bool
        assert not exported['image_available']
        assert np.array_equal(exported['coordinates'],arrays['coordinates'])


def test_reference_free_execution_failure_cannot_be_capability_pass(tmp_path, monkeypatch):
    from bioalgo import real_execution
    world = generate_world(tmp_path / 'world', 15, 'cna', n_spots=24, n_genes=30)
    panel = {'cases': [{'id': 'tiny', 'family': 'empirical_nb', 'scenario': 'cna', 'seed': 15,
                       'baseline': 'unused', **world}]}
    monkeypatch.setattr(real_execution, 'apply_candidate', lambda *a, **k: {'status': 'failed', 'reason': 'fixture'})
    result = evaluate_reference_free(tmp_path, panel, {'id': 'fixture'}, tmp_path / 'result',
                                     image='fixture', limits={}, timeout=1)
    assert result['checks']['complete_cases']
    assert not result['checks']['execution'] and not result['checks']['positive_accuracy']
    assert not result['checks']['coverage'] and result['status'] == 'failed'


def test_multimodal_semantic_transport_has_explicit_absence(tmp_path):
    from bioalgo.autonomous_semantics import _export_transport
    _, arrays = real_fixture(tmp_path)
    path = _export_transport(tmp_path / 'transport', arrays, {}, 'npz_multimodal_v2')
    with np.load(path, allow_pickle=False) as saved:
        assert not saved['image_available'] and saved['image_rgb'].shape == (0, 0, 3)


def test_reference_gate_rejects_all_abstain_and_duplicate_case_inventory():
    rows = [{'id': name, 'scenario': scenario, 'application': {'status': 'completed'},
             'full_coverage': 0., 'candidate': {'PCC': None, 'Macro_AUC': None},
             'negative_rmse': 0., 'negative_altered_fraction': 0.}
            for name, scenario in [('positive', 'cna'), ('negative', 'no_cna')]]
    result = summarize_reference_rows(rows, ['positive', 'negative'])
    assert result['checks']['execution'] and result['checks']['complete_cases']
    assert not result['checks']['coverage'] and not result['checks']['positive_accuracy']
    assert result['status'] == 'failed'
    assert not summarize_reference_rows(rows, ['positive', 'positive'])['checks']['complete_cases']


def test_reference_recompute_rejects_changed_rna_before_trusting_metrics(tmp_path):
    world = generate_world(tmp_path / 'world', 19, 'cna', n_spots=24, n_genes=30)
    source = world['observation_manifest']
    view = prepare_capability_view(source, tmp_path / 'reference-free', reference_mode='inferred')
    vm = read_json(view)
    arrays_path = Path(view).parent / vm['arrays_file']
    with np.load(arrays_path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    arrays['counts'][0, 0] += 1
    np.savez_compressed(arrays_path, **arrays)
    vm['arrays_sha256'] = sha256(arrays_path)
    write_json(view, vm)
    case = {'id': 'changed', 'family': 'empirical_nb', 'scenario': 'cna', 'seed': 19,
            'baseline': 'unused', **world}
    forged = {**case, 'reference_free_observation': view, 'view_manifest_sha256': sha256(view),
              'source_observation_sha256': sha256(source), 'application': {'status': 'completed'}}
    with pytest.raises(ValueError, match='changed array'):
        recompute_reference_free(tmp_path, {'cases': [case]}, {'rows': [forged]}, tmp_path / 'audit',
                                 candidate={}, image='fixture', limits={}, timeout=1)
