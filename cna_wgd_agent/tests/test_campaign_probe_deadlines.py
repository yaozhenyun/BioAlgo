"""Cooperative deadlines prevent launching remaining probe jobs; no Docker."""
from pathlib import Path
import pytest

from bioalgo import autonomous_semantics as semantics
from bioalgo import copykat_ambiguity as ambiguity
from bioalgo import copykat_campaign as campaign
from bioalgo.campaign_limits import RoundDeadline, RoundDeadlineExceeded
from bioalgo.util import write_json
from test_autonomous_semantics import audit_input, IMAGE
from test_copykat_campaign_flow import framework


def test_semantics_stops_before_second_probe_and_caps_first_timeout(tmp_path, audit_input, monkeypatch):
    clock = [0.0]; deadline = RoundDeadline(10, clock=lambda: clock[0]); executions = []
    def execute(directory, arrays, meta, candidate, *, image, timeout):
        executions.append((directory.name, timeout))
        clock[0] = 11
        record = {'status': 'completed'}
        write_json(directory/'case.json', record)
        return record, None
    monkeypatch.setattr(semantics, '_execute_case', execute)
    observation, candidate = audit_input
    with pytest.raises(RoundDeadlineExceeded):
        semantics.audit_semantics(tmp_path, candidate, observation, tmp_path/'deadline-audit', IMAGE,
                                 timeout=120, deadline=deadline)
    assert executions == [('original', 10)]
    assert not (tmp_path/'deadline-audit/zero-depth').exists()


@pytest.mark.parametrize('expires', ['generation', 'first_application'])
def test_ambiguity_checks_before_each_application(tmp_path, monkeypatch, expires):
    profile = tmp_path/'profile'; write_json(profile/'manifest.json', {})
    clock = [0.0]; deadline = RoundDeadline(10, clock=lambda: clock[0]); calls = []
    def generate(*args, **kwargs):
        if expires == 'generation':
            clock[0] = 11
        return [{'observation_manifest': 'first'}, {'observation_manifest': 'second'}]
    def apply(observation, candidate, output, **kwargs):
        calls.append((observation, kwargs['timeout']))
        clock[0] = 11
        return {'status': 'failed'}
    monkeypatch.setattr(ambiguity, 'generate_human_nonidentifiable_pair', generate)
    monkeypatch.setattr(ambiguity, 'verify_pair', lambda _: {'different_wgd_truth_verified': True})
    monkeypatch.setattr(ambiguity, 'apply_candidate', apply)
    with pytest.raises(RoundDeadlineExceeded):
        ambiguity.audit_ambiguity(tmp_path, profile, {'id': 'fixture'}, tmp_path/'audit',
                                  image='fixture', limits={}, timeout=120, deadline=deadline)
    assert calls == ([] if expires == 'generation' else [('first', 10)])


def test_controller_passes_shared_deadline_and_caps_real_application(framework, monkeypatch):
    root, config, _, _ = framework; config['max_rounds'] = 1
    class Deadline:
        def __init__(self, seconds):
            pass
        def remaining(self):
            return 7
        def execution_timeout(self, requested):
            return min(requested, 7)
    monkeypatch.setattr(campaign, 'RoundDeadline', Deadline)
    observed = {'semantic': [], 'ambiguity': [], 'real': []}
    real, semantic, ambiguous = campaign.apply_candidate, campaign.audit_semantics, campaign.audit_ambiguity
    def real_capture(*args, **kwargs):
        observed['real'].append(kwargs['timeout'])
        return real(*args, **kwargs)
    def semantic_capture(*args, **kwargs):
        observed['semantic'].append(kwargs['deadline'])
        return semantic(*args, **kwargs)
    def ambiguity_capture(*args, **kwargs):
        observed['ambiguity'].append(kwargs['deadline'])
        return ambiguous(*args, **kwargs)
    monkeypatch.setattr(campaign, 'apply_candidate', real_capture)
    monkeypatch.setattr(campaign, 'audit_semantics', semantic_capture)
    monkeypatch.setattr(campaign, 'audit_ambiguity', ambiguity_capture)
    result = campaign.run_campaign(root, config, 'deadline-propagation')
    assert result['status'] == 'not_qualified', result
    assert observed['real'] == [7, 7]
    assert observed['semantic'] == observed['ambiguity']
    assert len(observed['semantic']) == 2
    assert all(isinstance(d, Deadline) for d in observed['semantic'])


def test_replay_caps_receipt_timeout_and_stops_before_next_job(tmp_path, monkeypatch):
    clock = [0.0]; deadline = RoundDeadline(10, clock=lambda: clock[0]); calls = []
    observation = write_json(tmp_path/'observation.json', {})
    validation = {'rows': [{'family': f, 'scenario': 'cna', 'observation_manifest': str(observation),
                           'prediction': 'original'} for f in ('empirical_nb', 'empirical_resample')]}
    def apply(*args, **kwargs):
        calls.append(kwargs['timeout']); clock[0] = 11
        return {'status': 'completed', 'prediction': 'replay'}
    def stage(name, inputs, operation):
        assert inputs['timeout_seconds'] == 10
        return operation(tmp_path/name)
    def checked(app, inputs):
        assert inputs['timeout_seconds'] == 10
    monkeypatch.setattr(campaign, 'apply_candidate', apply)
    monkeypatch.setattr(campaign, 'check_application', checked)
    monkeypatch.setattr(campaign, 'arrays_path', lambda path: path)
    monkeypatch.setattr(campaign, 'compare_archives', lambda *a, **k: None)
    with pytest.raises(RoundDeadlineExceeded):
        campaign.replay_candidate({'code_sha256': 'a'*64}, validation, {'prediction': 'original'},
                                 observation, stage, 'r1', image='image', limits={}, timeout=600, deadline=deadline)
    assert calls == [10]
