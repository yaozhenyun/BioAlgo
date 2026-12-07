from copy import deepcopy
import json
from pathlib import Path

import pytest
import yaml

from bioalgo import copykat_campaign, wgd_task


@pytest.mark.parametrize('coverage', [False, None])
def test_sparse_calibration_does_not_raise_search_merit(coverage, monkeypatch):
    checks = {'wgd_calibration': True, 'wgd_output_contract': True}
    if coverage is not None:
        checks['wgd_coverage'] = coverage
    gate = {'wgd': {}, 'cna_only_gate': {}, 'checks': checks, 'passed': False}
    before = deepcopy(gate)
    failed_calibration = deepcopy(gate)
    failed_calibration['checks']['wgd_calibration'] = False
    monkeypatch.setattr(copykat_campaign, 'cna_search_merit', lambda _: (0.625, 0.375))
    assert copykat_campaign.search_merit(gate) == copykat_campaign.search_merit(failed_calibration)
    assert gate == before


def test_calibration_still_rewards_sufficient_coverage(monkeypatch):
    gate = {'wgd': {}, 'cna_only_gate': {}, 'passed': True,
            'checks': {'wgd_coverage': True, 'wgd_calibration': True}}
    monkeypatch.setattr(copykat_campaign, 'cna_search_merit', lambda _: (0.625, 0.375))
    assert copykat_campaign.search_merit(gate) == pytest.approx((0.7, 0.375))
    gate['checks']['wgd_calibration'] = False
    assert copykat_campaign.search_merit(gate) == pytest.approx((0.6, 0.375))


def test_cna_only_search_merit_is_preserved(monkeypatch):
    gate = {'passed': False}
    def base(value):
        assert value is gate
        return (0.625, 0.375)
    monkeypatch.setattr(copykat_campaign, 'cna_search_merit', base)
    assert copykat_campaign.search_merit(gate) == (0.625, 0.375)


def test_replay_of_two_native_v86_parent_decisions():
    root = Path(__file__).resolve().parents[1]
    a, b = json.loads((root/'evidence/frozen-parent-ranking-fixture.json').read_text())
    assert (a['round'], b['round']) == (2, 4)
    assert b['recorded_merit'][0] > a['recorded_merit'][0]
    assert not a['gate']['qualified'] and not b['gate']['qualified']
    assert a['gate']['checks']['wgd_calibration'] is False
    assert b['gate']['checks']['wgd_calibration'] is True
    assert b['gate']['checks']['wgd_coverage'] is False
    assert copykat_campaign.search_merit(a['gate']) == pytest.approx(a['recorded_merit'])
    assert copykat_campaign.search_merit(b['gate']) == pytest.approx(a['recorded_merit'])
    assert yaml.safe_load((root/'dual.yaml').read_text())['resolved_search_merit_version'] == copykat_campaign.JOINT_WGD_SEARCH_MERIT_VERSION
    assert wgd_task.VERSION == 'joint-cna-wgd-subclone-v2'
