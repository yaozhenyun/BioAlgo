"""Explicit assessment fixtures; never evidence of algorithm performance."""
import json
from pathlib import Path
import runpy
import sys

import pytest

from bioalgo.util import sha256


def fixture_batch(tmp_path):
    root = Path(__file__).resolve().parents[1]
    plan = json.loads((root / 'QUALITY_ACCEPTANCE_PLAN.json').read_text())
    plan['independent_evaluation'].update(seeds=[11, 13], scenarios=['no_cna', 'cna'])
    freeze, batch, audit = [tmp_path / p for p in ['freeze', 'batch', 'audit']]
    for path in [freeze, batch, audit]:
        path.mkdir()
    (freeze / 'candidate.py').write_text('# Explicit fixture, never executed\n')
    digest = sha256(freeze / 'candidate.py')
    (freeze / 'acceptance_plan.json').write_text(json.dumps(plan))
    (freeze / 'freeze.json').write_text(json.dumps({'candidate_sha256': digest,
        'acceptance_plan_sha256': sha256(freeze / 'acceptance_plan.json')}))
    (batch / 'manifest.json').write_text(json.dumps({**plan['independent_evaluation'],
        'candidates': [{'id': 'fixture', 'code_sha256': digest}]}))
    rows = []
    for name in ['fixture', 'rna-reference']:
        for seed in [11, 13]:
            for scenario in ['no_cna', 'cna']:
                rows.append({'candidate': name, 'seed': seed, 'scenario': scenario, 'failure': None,
                             'E1': {'rmse': .2 if name == 'fixture' else .4, 'coverage': 1.,
                                    'gain_f1': (.6 if name == 'fixture' else .4) if scenario == 'cna' else 0.,
                                    'loss_f1': (.6 if name == 'fixture' else .4) if scenario == 'cna' else 0.,
                                    'predicted_events': 1}})
    (batch / 'results.json').write_text(json.dumps(rows))
    (batch / 'summary.json').write_text('[]')
    (audit / 'manifest.json').write_text(json.dumps({'candidate_sha256': digest}))
    (audit / 'result.json').write_text(json.dumps({'execution_failures': 0, **{k: True for k in [
        'zero_depth_abstention', 'gene_permutation_equivariance', 'masked_count_invariance',
        'masked_entries_uncallable', 'all_zero_input_abstention']}}))
    argv = ['assess', '--batch', str(batch), '--freeze', str(freeze), '--input-audit', str(audit),
            '--candidate', 'fixture', '--output', str(tmp_path / 'assessment')]
    return root, argv, batch, freeze, rows


def test_assessment_excludes_null_scenarios_from_detection_denominator(tmp_path, monkeypatch):
    root, argv, *_ = fixture_batch(tmp_path)
    monkeypatch.setattr(sys, 'argv', argv)
    runpy.run_path(str(root / 'scripts/assess_frozen_candidate.py'), run_name='__main__')
    result = json.loads((tmp_path / 'assessment/assessment.json').read_text())
    assert result['status'] == 'qualified_engineering_benchmark'
    assert result['gain_f1'] == .6
    assert result['independent_seeds'] == 2 and result['worlds_per_method'] == 4


@pytest.mark.parametrize('defect', ['changed_code', 'missing_world', 'zero_coverage'])
def test_assessment_cannot_qualify_invalid_evidence(tmp_path, monkeypatch, defect):
    root, argv, batch, freeze, rows = fixture_batch(tmp_path)
    if defect == 'changed_code':
        (freeze / 'candidate.py').write_text('# Different code\n')
    elif defect == 'missing_world':
        (batch / 'results.json').write_text(json.dumps(rows[:-1]))
    else:
        for row in rows:
            if row['candidate'] == 'fixture':
                row['E1'].update(coverage=0., rmse=None, gain_f1=None, loss_f1=None)
        (batch / 'results.json').write_text(json.dumps(rows))
    monkeypatch.setattr(sys, 'argv', argv)
    if defect != 'zero_coverage':
        with pytest.raises(ValueError):
            runpy.run_path(str(root / 'scripts/assess_frozen_candidate.py'), run_name='__main__')
    else:
        runpy.run_path(str(root / 'scripts/assess_frozen_candidate.py'), run_name='__main__')
        assert json.loads((tmp_path / 'assessment/assessment.json').read_text())['status'] == 'not_qualified'
