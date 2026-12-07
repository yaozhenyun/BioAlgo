"""Exercise the developer handoff against an actual independently scored draft."""
import json
import runpy
from pathlib import Path

import pytest

from bioalgo import partition_pilot
from bioalgo.workers import dual_development_context

RELEASE = Path(__file__).resolve().parents[1]
SERVER = RELEASE.parents[2]
DENOVO = SERVER / 'external_runs/cna_wgd_agent/studio-20261205T085117Z-bb7c0e98-denovo'


def saved(stage):
    return json.loads((DENOVO / 'stages' / stage / 'complete.json').read_text())['result']


def test_revised_developer_receives_real_source_measurement():
    old = {'scope':'frozen_literature_only', 'measurements_available':False}
    first = saved('round-001-partition-pilot-initial')
    revised = saved('round-001-partition-pilot-revision')
    packet = partition_pilot.revision_evidence(old, revised, first)
    assert packet['measurements_available'] is True
    assert packet['planning_evidence'] == old and old['measurements_available'] is False
    assert packet['candidate_sha256'] == revised['candidate_sha256']
    assert packet['previous_trial']['candidate_sha256'] != packet['candidate_sha256']
    assert packet['partition_pilot']['supplied']['matched'] == 0
    assert packet['partition_pilot']['stages']['manual_on_reported_screen']['matched'] == 8
    assert partition_pilot.needs_second_edit(first, revised)
    better = {**revised, 'supplied':{**revised['supplied'], 'matched':1}}
    assert not partition_pilot.needs_second_edit(first, better)
    partial = {**revised, 'null':{**revised['null'], 'evaluated':0}}
    assert not partition_pilot.needs_second_edit(first, partial)


@pytest.mark.parametrize('lane,role',[('parent','experiment_manager'),('denovo','idea_generator'),
                                        ('parent','developer'),('denovo','code_reviewer')])
def test_reviewed_design_authorizes_grouping_alternative(lane,role):
    prompt,_ = dual_development_context(lane,1,role,'study',{})
    assert partition_pilot.ADAPTIVE_DESIGN in prompt


def test_registry_capacity_preserves_command_bound(tmp_path):
    scope = runpy.run_path(str(RELEASE/'studio_dispatch_v2.py'))
    registry = SERVER/'runtime/studio-control-config.json'
    fixture = tmp_path/'registry.json'
    raw = registry.read_bytes()
    fixture.write_bytes(raw + b' ' * max(0, 40000-len(raw)))
    scope['load_config'].__globals__['CONFIG'] = fixture
    assert scope['load_config']() == json.loads(raw)
    fixture.write_bytes(b' ' * 65537)
    with pytest.raises(ValueError, match='Invalid dispatcher registry'):
        scope['load_config']()


def test_supplied_failure_is_revised_even_if_inferred_finds_one():
    parent = SERVER/'external_runs/cna_wgd_agent/studio-20261205T085117Z-bb7c0e98-parent'
    pilot = json.loads((parent/'stages/round-001-partition-pilot-initial/complete.json').read_text())['result']
    assert pilot['supplied']['matched'] == 0 and pilot['inferred']['matched'] == 1
    assert partition_pilot.needs_second_edit(pilot, pilot)
