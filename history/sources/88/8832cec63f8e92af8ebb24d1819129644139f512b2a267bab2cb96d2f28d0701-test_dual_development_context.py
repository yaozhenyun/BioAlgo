"""Offline tests for lane-specific tasks and the provenance of the readout comparator."""
import ast
import hashlib
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import deepagents
from deepagents.middleware import summarization
import pytest

from bioalgo import copykat_campaign, workers
from bioalgo.developer_handoff import focused_developer_handoff


RELEASE = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('role', ['experiment_manager', 'developer', 'code_reviewer'])
def test_parent_reference_reaches_worker_workspace(tmp_path, monkeypatch, role):
    # Capture the real worker graph after it validates its initial-file allowlist.
    class GraphReady(Exception):
        pass

    def capture(**kwargs):
        raise GraphReady

    monkeypatch.setattr(deepagents, 'create_deep_agent', capture)
    monkeypatch.setattr(deepagents, 'register_harness_profile', lambda *a, **kw: None)
    monkeypatch.setattr(workers, 'responses_chat_model', lambda *a, **kw: None)
    monkeypatch.setattr(summarization, 'create_summarization_middleware', lambda *a, **kw: None)
    artifacts = {'experiment_manager': ['experiment.json'], 'developer': ['candidate.py', 'design.md'],
                 'code_reviewer': ['review.json']}[role]
    start = {'archive.json': '[]'} if role == 'experiment_manager' else {}
    prompt, files = workers.dual_development_context('parent', 1, role, 'Approved task.', start)
    assert 'final CNA output' in prompt
    if role == 'developer':
        prompt, files, context = focused_developer_handoff(prompt, files, None)
        assert workers.PARENT_CNA_REFERENCE in files['development_task.md']
    runner = workers.DeepAgentsWorker(SimpleNamespace(configured=True, role_budget_snapshot=lambda: None),
                                       explicit_submission=True)
    with pytest.raises(GraphReady):
        runner.run(role, prompt, tmp_path, required_artifacts=artifacts, initial_files=files)
    paths = list(tmp_path.rglob(workers.PARENT_CNA_REFERENCE))
    assert len(paths) == 1
    assert hashlib.sha256(paths[0].read_bytes()).hexdigest() == workers._PARENT_CNA_REF_SHA


def test_reference_sources_match_recorded_candidate_and_feedback():
    packet = json.loads((RELEASE/'evidence/parent-cna-reference.json').read_bytes())
    runs = RELEASE.parents[2]/'external_runs/cna_wgd_agent'
    for name in ('readout_comparator', 'previous_parent_comparator', 'launch_seed_development_origin'):
        item = packet[name]
        run = runs/item['run_id']
        tag = item['candidate_id']
        fb = run/('seed/feedback.json' if tag == 'seed' else tag + '-feedback.json')
        raw = fb.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == item['feedback_sha256']
        measured = json.loads(raw)
        assert measured['measurement_identity']['code_sha256'] == item['code_sha256']
        assert item['finite_matched_WGD'] == measured['wgd']['metrics']['clones_scored']
        for key, actual in [('primary_equal_patient', measured['gates']['real_copykat_comparisons']),
                            ('supplemental_equal_patient', measured['supplemental_copykat']['real_copykat_comparisons'])]:
            assert item[key] == {m: actual[m]['candidate'] for m in ('PCC', 'Macro_AUC')}
    ref = packet['readout_comparator']
    archive = runs/ref['run_id']/'archive'/(ref['candidate_id'] + '.json')
    source = Path(json.loads(archive.read_bytes())['code']['path']).read_bytes()
    assert hashlib.sha256(source).hexdigest() == ref['code_sha256']
    lines = source.decode('utf-8').splitlines()
    excerpts = packet['readout_source_excerpts']
    assert set(excerpts) == {'residuals', 'genomic_smooth', 'spatial_estimate'}
    for name, entry in excerpts.items():
        assert entry['source'] == '\n'.join(lines[entry['source_line']-1:entry['end_line']])
        assert ast.parse(entry['source']).body[0].name == name


def test_fresh_and_later_paths_are_separate(monkeypatch):
    def deny(path):
        raise AssertionError('unexpected historical comparator read')
    monkeypatch.setattr(Path, 'read_bytes', deny)
    for role in ('idea_generator', 'experiment_manager', 'developer', 'code_reviewer', 'performance_analyst'):
        for rnd in (1, 3):
            text, files = workers.dual_development_context('denovo', rnd, role, 'task', {})
            assert 'multiple group-local split and merge' in text
            assert 'common reference calibration' in text
            assert workers.PARENT_CNA_REFERENCE not in text and not files
    text, files = workers.dual_development_context('parent', 2, 'experiment_manager', 'task', {})
    assert 'hold it fixed' in text and files == {}
    assert workers.dual_development_context('parent', 0, 'performance_analyst', 'task', {}) == ('task', {})


def test_role_guidance_is_wired_into_model_stage():
    module = ast.parse(Path(copykat_campaign.__file__).read_text())
    entry = next(n for n in ast.walk(module) if isinstance(n, ast.FunctionDef) and n.name == 'model_stage')
    call = next(n for n in ast.walk(entry) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == 'dual_development_context')
    assert [arg.id for arg in call.args] == ['route', 'round_index', 'role', 'prompt', 'initial']
    assert 'dual_development_guidance' in ast.unparse(entry)
    assert call.lineno < next(n.lineno for n in ast.walk(entry) if isinstance(n, ast.Call)
                              and isinstance(n.func, ast.Name) and n.func.id == 'focused_developer_handoff')


def test_studio_denovo_contract_excludes_old_feedback(monkeypatch):
    from bioalgo import engineering_limits
    monkeypatch.setattr(engineering_limits, 'unrestricted', lambda: True)
    guide = runpy.run_path(str(RELEASE/'studio/planning_guidance.py'))
    original = guide['BASE_DEPENDENCIES'] + ' ' + guide['BASE_ENCODER_GUIDANCE']
    monkeypatch.setattr(copykat_campaign, 'campaign_candidate_contract', lambda: original)
    with guide['install'](copykat_campaign, candidate_image=guide['RESNET_CANDIDATE_IMAGE'], source_free=True):
        clean = copykat_campaign.campaign_candidate_contract()
    with guide['install'](copykat_campaign, candidate_image=guide['RESNET_CANDIDATE_IMAGE']):
        parent = copykat_campaign.campaign_candidate_contract()
    assert 'resnet18-v1-7-pooled.onnx' in clean and '0.569912' not in clean
    assert guide['RUNTIME_FEASIBILITY_BRIEF'] not in clean
    assert '0.569912' in parent and guide['RUNTIME_FEASIBILITY_BRIEF'] in parent
