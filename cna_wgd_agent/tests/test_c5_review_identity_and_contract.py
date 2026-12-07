"""C5 review identity recovery and exported-coordinate regressions; offline only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from bioalgo.review_evidence import ReviewEvidenceError, validate_review_evidence
from bioalgo.workers import DeepAgentsWorker
from test_analysis_submission import provider_for, tool_response, bound_tools

SOURCE = 'def identity(value):\n    return value\n'
FIXTURES = Path(__file__).parent / 'fixtures' / 'c5_review_identity'


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def finding(source=SOURCE, name='parent.py'):
    return {'id': 'B1', 'kind': 'source_violation', 'claim': 'Fixture unresolved input.',
            'source': {'name': name, 'sha256': digest(source), 'start': 1, 'end': 2},
            'reason': 'The supplied fixture does not define that input.',
            'limits': 'Static test fixture; no scientific inference.'}


def validate(doc, tmp_path, sources=None):
    return validate_review_evidence(doc, source_files=sources or {'parent.py': SOURCE},
                                   audit=[], worker_directory=tmp_path)


@pytest.mark.parametrize('bad_sha', ['a' * 60, 'a' * 63, '0' * 64, None, 123, 'A' * 64])
def test_bad_identity_is_rejected_with_exact_binding_without_mutating_draft(tmp_path, bad_sha):
    row = finding()
    row['source']['sha256'] = bad_sha
    other = deepcopy(row)
    other['id'] = 'B2'
    doc = {'blockers': [row, other], 'recommendations': []}
    before = deepcopy(doc)
    with pytest.raises(ReviewEvidenceError) as exc:
        validate(doc, tmp_path)
    message = str(exc.value)
    assert message.startswith('Expected initial source bindings (validation data):')
    assert message.count(digest(SOURCE)) == 1  # one identity, not one per finding
    assert '/blockers/0' in message and '/blockers/1' in message
    assert len(exc.value.errors) == 2
    assert SOURCE not in message and doc == before


def test_wrong_but_well_formed_identity_selects_only_named_approved_source(tmp_path):
    second = 'def another(value):\n    return value + 2\n'
    row = finding()
    row['source'].update(name='second.py')  # retains the other file's valid digest
    with pytest.raises(ReviewEvidenceError) as exc:
        validate({'blockers': [row], 'recommendations': []}, tmp_path,
                 {'parent.py': SOURCE, 'second.py': second})
    assert digest(second) in str(exc.value)
    assert digest(SOURCE) not in str(exc.value)
    assert 'second.py' in str(exc.value)


@pytest.mark.parametrize('name,source', [('unknown.py', SOURCE), ('../parent.py', SOURCE),
                                        ('parent.py', ''), ('parent.py', None)])
def test_unapproved_or_invalid_source_never_receives_identity_hint(tmp_path, name, source):
    row = finding()
    row['source'].update(name=name, sha256='wrong')
    with pytest.raises(ReviewEvidenceError) as exc:
        validate({'blockers': [row], 'recommendations': []}, tmp_path, {'parent.py': source})
    assert 'Expected initial source bindings' not in str(exc.value)


def test_changed_initial_source_does_not_accept_old_binding(tmp_path):
    row = finding()
    changed = SOURCE + '# different bound source\n'
    with pytest.raises(ReviewEvidenceError) as exc:
        validate({'blockers': [row], 'recommendations': []}, tmp_path, {'parent.py': changed})
    assert digest(changed) in str(exc.value)
    assert digest(SOURCE) not in str(exc.value)


@pytest.mark.parametrize('filename', ['submission-1.json', 'submission-2.json'])
def test_actual_c5_rejections_report_approved_identity(tmp_path, filename):
    source = (FIXTURES / 'parent-source.txt').read_text()
    doc = json.loads((FIXTURES / filename).read_text())
    before = deepcopy(doc)
    assert digest(source) == '41a764cfef97ed82451908a536716fb846d874b7b7b1cb6442ef79be0f6132ba'
    with pytest.raises(ReviewEvidenceError) as exc:
        validate(doc, tmp_path, {'parent.py': source})
    assert str(exc.value).startswith('Expected initial source bindings (validation data):')
    assert str(exc.value).count(digest(source)) == 1
    assert '/blockers/0' in str(exc.value)
    assert doc == before


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_exact_identity_reaches_next_forced_submission_request(tmp_path, monkeypatch, backend):
    provider = provider_for(tmp_path, monkeypatch)
    good = {'blockers': [finding()], 'recommendations': []}
    bad = deepcopy(good)
    bad['blockers'][0]['source']['sha256'] = 'f' * 63
    calls = []

    def transport(payload):
        calls.append(payload)
        assert bound_tools(payload, backend) == {'submit_review'}
        if len(calls) == 1:
            doc = bad
        else:
            instructions = payload.get('instructions', '')
            correction = instructions.split('Correct the specified items', 1)[0]
            assert 'REVIEW CORRECTION REQUIRED' in correction
            assert 'Expected initial source bindings' in correction
            assert digest(SOURCE) in correction
            assert 'parent.py' in correction
            assert not list((tmp_path / 'workers').glob('*/review.json'))
            doc = good  # a new mocked model submission, not a controller rewrite
        return tool_response(backend, 'submit_review', {'document': doc}, str(len(calls)))

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=2, timeout_seconds=60):
        result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
            'code_reviewer', 'Review the fixture.', tmp_path / 'workers',
            required_artifacts=['review.json'], initial_files={'parent.py': SOURCE},
            synthetic_probe_image='sha256:' + 'a' * 64)
    saved = json.loads((Path(result.workspace) / 'review.json').read_text())
    assert provider.request_count == len(calls) == 2
    assert saved['blockers'] == good['blockers']
    assert saved['controller_evidence']['items']['B1']['source_sha256'] == digest(SOURCE)
    assert (Path(result.workspace) / 'parent.py').read_text() == SOURCE
    assert bad['blockers'][0]['source']['sha256'] == 'f' * 63


def test_registration_and_resize_are_already_composed_in_exported_pixels(tmp_path, monkeypatch):
    from bioalgo import copykat_capabilities as capabilities
    from bioalgo.live import export_candidate_inputs
    from bioalgo.util import read_json, write_json, sha256
    from test_copykat_capabilities import real_fixture

    obs, arrays = real_fixture(tmp_path)
    meta = read_json(obs)
    positions = obs.parent / 'tissue_positions.csv'
    positions.write_text('barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n'
                        + ''.join(f'{spot},1,0,0,{y},{x}\n'
                                  for spot, (x, y) in zip(arrays['spot_ids'], arrays['coordinates'])))
    scales = obs.parent / 'scalefactors_json.json'
    write_json(scales, {'tissue_hires_scalef': 0.5})
    image = Path(meta['image_path'])
    meta.update(coordinate_to_hires_scale=0.5,
                source_files={x.name: {'name': str(x), 'sha256': sha256(x)}
                              for x in (image, positions, scales)})
    write_json(obs, meta)
    before = sha256(obs)
    monkeypatch.setattr(capabilities, 'MAX_IMAGE_EDGE', 20)
    exported = export_candidate_inputs(obs, tmp_path / 'export', io_contract='npz_multimodal_v2')
    with np.load(exported, allow_pickle=False) as saved:
        assert saved['image_rgb'].shape == (20, 20, 3)
        assert saved['image_mask'].all()
        # 0.5 source registration then 20/40 raster resize: applied once each.
        np.testing.assert_array_equal(saved['image_coordinates'], arrays['coordinates'] * 0.25)
        np.testing.assert_array_equal(saved['coordinates'], arrays['coordinates'])
        np.testing.assert_array_equal(saved['counts'], arrays['counts'])
        np.testing.assert_array_equal(saved['count_mask'], arrays['count_mask'])
    assert sha256(obs) == before


def test_fresh_review_receives_cross_context_checks_and_complete_contract(tmp_path, monkeypatch):
    from bioalgo.binning_contract import bin_candidate_contract
    from bioalgo.live import MULTIMODAL_CANDIDATE_CONTRACT
    from bioalgo.design_review import design_review_packet

    provider = provider_for(tmp_path, monkeypatch)
    files = {'experiment.json': '{"specification":{"image":"use image_coordinates directly"}}',
             'task_contract.md': bin_candidate_contract(MULTIMODAL_CANDIDATE_CONTRACT)}
    packet, contract = design_review_packet(files)
    calls = []

    def transport(payload):
        calls.append(payload)
        text = json.dumps(payload)
        assert 'check the complete current design and task contract' in text
        assert 'cite both conflicting' in text
        assert 'already applied source registration and downscaling' in text
        assert 'explicit migration map' in text
        assert 'preserve already explicit scientific definitions' in text
        return tool_response('json_action', 'submit_review',
                             {'document': {'blockers': [], 'recommendations': []}}, 'review')

    monkeypatch.setattr(provider, '_transport', transport)
    with provider.role_budget('code_reviewer', max_requests=1, timeout_seconds=60):
        result = DeepAgentsWorker(provider, 'json_action', explicit_submission=True).run(
            'code_reviewer', 'Review complete input.' + packet, tmp_path / 'workers',
            required_artifacts=['review.json'], initial_files=files,
            review_scope='fresh_design', review_input_contract=contract)
    assert len(calls) == provider.request_count == 1
    assert (Path(result.workspace) / 'task_contract.md').read_text() == files['task_contract.md']
