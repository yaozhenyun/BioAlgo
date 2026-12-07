import hashlib
import json
from pathlib import Path

import yaml

from bioalgo.copykat_campaign import search_merit
from bioalgo.dual_campaign import lane_configurations
from bioalgo.real_execution import validate_candidates


RELEASE = Path(__file__).resolve().parents[1]
ROOT = RELEASE.parents[2]
PROJECT = ROOT/'cna_wgd_agent'
OLD = RELEASE.parent/'cna-wgd-analyst-handoff-20261130-r1'


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def configuration(directory):
    return yaml.safe_load((directory/'dual.yaml').read_text())


def test_native_parent_seed_preserves_measured_source():
    provenance = read(RELEASE/'evidence/parent-seed-provenance.json')
    for key in ('measured_source', 'seed_source', 'decision', 'feedback',
                'native_candidate_contract', 'search_comparison'):
        binding = provenance[key]
        assert digest(binding['path']) == binding['sha256']
    decision = read(provenance['decision']['path'])
    feedback = read(provenance['feedback']['path'])
    assert decision['measurements']['status'] == 'measured'
    assert decision['measurements']['correctness'] == 'passed'
    assert decision['decision']['qualification'] == 'not_claimed'
    assert feedback['gates']['qualified'] is False

    cfg = configuration(RELEASE)
    seed, = validate_candidates(PROJECT, [cfg['seed_candidate']])
    assert cfg['seed_candidate'] == provenance['seed_config']
    assert Path(seed['code_artifact']) == Path(provenance['seed_source']['path'])
    assert seed['code_sha256'] == decision['candidate']['code_sha256'] == feedback['measurement_identity']['code_sha256']
    assert seed['code_sha256'] == provenance['measured_source']['sha256']
    native = read(provenance['native_candidate_contract']['path'])['candidate']
    fields = ('io_contract', 'origin', 'output_resolution', 'genes_per_bin', 'arguments')
    assert {k: seed[k] for k in fields} == {k: native[k] for k in fields}


def test_warm_parent_uses_earliest_maximum_under_current_search():
    previous = read(RELEASE/'evidence/frozen-parent-ranking-fixture.json')
    first, later = previous
    assert [first['round'], later['round']] == [2, 4]
    assert search_merit(first['gate']) == search_merit(later['gate'])
    assert first['gate']['wgd']['metrics']['clones_scored'] > later['gate']['wgd']['metrics']['clones_scored']
    assert configuration(RELEASE)['seed_candidate']['id'] == 'v86-parent-round-002-development'


def test_lane_expansion_keeps_fresh_route_and_frozen_gates():
    before = configuration(OLD)
    after = configuration(RELEASE)
    assert before.pop('resolved_search_merit_version') != after.pop('resolved_search_merit_version')
    old_lanes = lane_configurations(before)
    new_lanes = lane_configurations(after)
    assert old_lanes['denovo'] == new_lanes['denovo']
    assert 'seed_candidate' not in new_lanes['denovo']
    assert new_lanes['parent']['seed_candidate'] == after['seed_candidate']
    old_lanes['parent'].pop('seed_candidate')
    new_lanes['parent'].pop('seed_candidate')
    assert old_lanes['parent'] == new_lanes['parent']
