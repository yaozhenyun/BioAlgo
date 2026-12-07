"""Controller fixtures assert actual role inputs; no model or candidate jobs."""
from pathlib import Path

import pytest

from bioalgo.autonomous_context import machine_contract
from bioalgo.provider import ProviderError
from bioalgo.util import read_json, sha256, write_json
from test_autonomous_controller import ControllerHarness


def test_analyst_receives_evaluated_code_design_fixed_baseline_and_machine_contract(tmp_path, monkeypatch):
    harness = ControllerHarness(tmp_path, monkeypatch, ['coverage', 'good'])
    result = harness.run()
    assert result['status'] == 'qualified'
    developers = [call for call in harness.model_calls if call['role'] == 'developer']
    analysts = [call for call in harness.model_calls if call['role'] == 'performance_analyst']
    assert len(developers) == 2 and len(analysts) == 1
    frozen = tmp_path / 'runs/fixture-controller/stages/baseline-source/attempt-000/candidate.py'
    frozen_source = frozen.read_text()
    first_code = Path(harness.generated_sources[0][0])
    first_design = first_code.with_name('design.md').read_text()
    assert developers[0]['initial_files'] == {'candidate.py': frozen_source, 'baseline.py': frozen_source}
    assert developers[1]['initial_files'] == {'candidate.py': first_code.read_text(), 'baseline.py': frozen_source}
    analyst = analysts[0]
    assert analyst['initial_files'] == {'candidate.py': first_code.read_text(),
                                      'design.md': first_design, 'baseline.py': frozen_source}
    for token in ('Your only output is analysis.md', 'read-only', 'Do not edit',
                  'concrete code and result evidence', '"simulation_cna_threshold": 0.25',
                  'log2_relative_expression', '"memory_limit": "8g"', '"cpu_limit": 1',
                  '"simulation_timeout_seconds": 180', '"real_timeout_seconds": 60',
                  '"planned":2', '"defined":2', 'custom gain/loss thresholds',
                  'abstaining on entries the frozen baseline', 'coordinate_ties'):
        assert token in analyst['prompt'], token
    assert sha256(frozen) == harness.config['baseline']['code_sha256']
    release = read_json(result['release'])
    final_source = Path(harness.generated_sources[-1][0])
    assert release['candidate_sha256'] == sha256(final_source)
    assert release['manual_candidate_postprocessing'] is False
    assert (Path(result['release']).parent / 'candidate.py').read_text() == final_source.read_text()


def test_machine_contract_reports_immutable_scoring_and_tied_coordinate_guarantees():
    contract = machine_contract({'execution_limits': {'memory_limit': '8g', 'cpu_limit': 1},
                                'qualification': {'simulation_mean_coverage_min': .97}},
                               {'timeout_seconds': 600})
    scoring = contract['scoring']
    assert scoring['simulation_cna_threshold'] == .25
    assert scoring['gain_rule'] == 'relative_cna > 0.25'
    assert scoring['loss_rule'] == 'relative_cna < -0.25'
    assert scoring['qualification_policy']['simulation_mean_coverage_min'] == .97
    assert 'Preserve all entries called by the frozen baseline' in scoring['coverage_policy']
    ties = contract['inputs']['coordinate_ties']
    for phrase in ('complete start/end interval', 'opaque gene_ids differ',
                   'complete callable_mask', 'canonical bin axis', 'not biological labels'):
        assert phrase in ties


def test_generation_timeout_preserves_science_context_and_predecessor_across_resume(tmp_path, monkeypatch):
    from bioalgo import workers
    harness = ControllerHarness(tmp_path, monkeypatch, ['coverage', 'timeout', 'good'])
    worker_type = workers.DeepAgentsWorker
    original = worker_type.run
    interrupted = False
    partial = []

    def run(self, role, prompt, workspace, **kwargs):
        nonlocal interrupted
        developer_count = len([call for call in harness.model_calls if call['role'] == 'developer'])
        if role == 'developer' and developer_count == 2 and not interrupted:
            interrupted = True
            raise RuntimeError('Fixture interruption after recorded timeout')
        try:
            return original(self, role, prompt, workspace, **kwargs)
        except ProviderError:
            incomplete = Path(workspace) / 'session/candidate.py'
            incomplete.write_text('# Incomplete timed-out generation must never become a predecessor\n')
            partial.append(incomplete)
            raise

    monkeypatch.setattr(worker_type, 'run', run)
    stopped = harness.run()
    assert stopped['status'] == 'blocked' and stopped['category'] == 'RuntimeError'
    folder = tmp_path / 'runs/fixture-controller'
    receipt_path = folder / 'round-002-generation-failed.json'
    receipt = read_json(receipt_path)
    assert receipt['category'] == 'timeout' and receipt['incomplete_worker_artifacts_ignored'] is True
    context = receipt['scientific_feedback']
    assert len(context['development']) == 21 and context['gates']['qualified'] is False
    assert context['analysis'] and 'model_generation_failure' not in context
    receipt_hash = sha256(receipt_path)
    prior_calls = list(harness.model_calls)
    prior_batches = list(harness.batches)
    resumed = harness.run()
    assert resumed['status'] == 'qualified'
    assert harness.model_calls[:len(prior_calls)] == prior_calls
    assert [call['role'] for call in harness.model_calls[len(prior_calls):]] == ['developer', 'code_reviewer']
    assert harness.batches[:len(prior_batches)] == prior_batches
    developers = [call for call in harness.model_calls if call['role'] == 'developer']
    assert developers[1]['prompt'] == developers[2]['prompt']
    assert developers[1]['initial_files'] == developers[2]['initial_files']
    assert 'measured performance improvement' in developers[2]['prompt']
    assert developers[2]['initial_files']['candidate.py'] == Path(harness.generated_sources[0][0]).read_text()
    assert developers[2]['initial_files']['candidate.py'] != partial[0].read_text()
    assert sha256(receipt_path) == receipt_hash


def test_generation_failure_feedback_hash_is_checked_before_resume(tmp_path, monkeypatch):
    harness = ControllerHarness(tmp_path, monkeypatch, ['coverage', 'timeout'])
    assert harness.run()['status'] == 'not_qualified'
    receipt_path = tmp_path / 'runs/fixture-controller/round-002-generation-failed.json'
    receipt = read_json(receipt_path)
    receipt['scientific_feedback']['analysis'] = 'Modified after original attempt'
    write_json(receipt_path, receipt)
    calls = len(harness.model_calls)
    resumed = harness.run()
    assert resumed['status'] == 'blocked' and resumed['category'] == 'ValueError'
    assert 'context or predecessor changed' in resumed['reason']
    assert len(harness.model_calls) == calls


def test_legacy_parent_source_and_new_bin_revisions_have_distinct_contracts(tmp_path, monkeypatch):
    harness = ControllerHarness(tmp_path, monkeypatch, ['coverage', 'good'])
    harness.config['genes_per_bin'] = 7
    result = harness.run()
    assert result['status'] == 'qualified'
    folder = tmp_path / 'runs/fixture-controller'
    baseline = read_json(folder / 'stages/baseline-source/attempt-000/result.json')
    assert baseline.get('output_resolution', 'gene') == 'gene'
    for path in sorted(folder.glob('round-*-candidate.json')):
        candidate = read_json(path)['candidate']
        assert candidate['output_resolution'] == 'bin' and candidate['genes_per_bin'] == 7
    for call in harness.model_calls:
        if call['role'] in {'developer', 'code_reviewer', 'performance_analyst'}:
            assert '7 consecutive genes per bin' in call['prompt']
            assert 'with shapes equal to counts' not in call['prompt']
