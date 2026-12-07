"""Exercise the pilot on the exact v96 archived CLI outputs without candidate re-execution."""
from pathlib import Path
import json

from bioalgo import partition_pilot


def test_pilot_will_revise_archived_collapse(tmp_path, monkeypatch):
    release = Path(__file__).resolve().parents[1]
    run = release.parents[2] / 'external_runs/cna_wgd_agent/studio-20261204T141727Z-679278a4-denovo'
    def result(stage):
        return json.loads((run/'stages'/stage/'complete.json').read_text())['result']
    wgd = result('round-001-wgd')
    cna = result('round-001-development')
    positive_apps = {r['case_id']:r['application'] for r in wgd['results']}
    apps = {c['observation_manifest']:positive_apps[c['id']] for c in wgd['panel']['cases']}
    apps.update({r['observation_manifest']:r['application'] for r in cna['rows']})
    monkeypatch.setattr(partition_pilot, 'apply_candidate', lambda observation, *args, **kw: apps[observation])
    panel = {'split':cna['split'], 'cases':cna['rows']}
    packet = partition_pilot.measure(wgd['panel'],panel,{'code_sha256':wgd['candidate_sha256']},tmp_path,None,None,60,None)
    assert packet['supplied']['truth'] == packet['inferred']['truth'] == 12
    assert packet['supplied']['matched'] == packet['inferred']['matched'] == 0
    assert packet['reachable'] == 0 and packet['stages']['manual_on_broad_screen']['matched'] > 0
    assert packet['null'] == dict(planned=2,evaluated=2,called=0)
    assert partition_pilot.needs_revision(packet)
    packet['null']['evaluated'] = 0
    assert partition_pilot.priority(packet) is None


def test_qualification_excluded_from_pilot():
    import pytest
    with pytest.raises(ValueError):
        partition_pilot.examples({'split':'qualification'}, {'split':'development'})
