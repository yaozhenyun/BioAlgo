"""Integration checks for the selected parent and the blind second lane."""
from pathlib import Path
import ast
import hashlib
import json

import yaml
from bioalgo.dual_campaign import lane_configurations

RELEASE = Path(__file__).resolve().parents[1]
PREVIOUS = RELEASE.parent / 'cna-wgd-dual-development-20261130-r1'
PROJECT = RELEASE.parents[2] / 'cna_wgd_agent'


def load_json(path):
    return json.loads(path.read_bytes())


def test_native_lane_configuration_binds_measured_seed_only_to_parent():
    prior = yaml.safe_load((PREVIOUS / 'dual.yaml').read_bytes())
    current = yaml.safe_load((RELEASE / 'dual.yaml').read_bytes())
    proof = load_json(RELEASE / 'evidence/parent-seed-provenance.json')
    assert current['seed_candidate'] == proof['seed_config']
    assert all(current.get(k) == prior[k] for k in prior if k not in {'seed_candidate', 'engineering_limits'})
    lanes = lane_configurations(current)
    seed = lanes['parent']['seed_candidate']
    selected = load_json(Path(proof['decision']['path']))['decision']['retained_version']
    assert selected == dict(candidate_id='round-001', correctness='passed', code_sha256=seed['code_sha256'])
    source = PROJECT / seed['code_artifact']
    assert source.read_bytes() == Path(proof['measured_source']['path']).read_bytes()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == seed['code_sha256']
    assert lanes['denovo']['dual_development_guidance'] is True
    assert not {'seed_candidate','lessons_file','research_synthesis'}.intersection(lanes['denovo'])
    assert all(lane['max_rounds'] == 5 for lane in lanes.values())


def test_official_scoring_and_qualification_functions_are_inherited():
    def functions(release):
        source = (release / 'workflow/copykat_campaign.py').read_text()
        tree = ast.parse(source)
        protected = {'search_merit', 'measure_uncached', 'measure', 'fixed_wgd_qualification'}
        return {f.name: ast.dump(f, include_attributes=False) for f in ast.walk(tree)
                if isinstance(f, ast.FunctionDef) and f.name in protected}

    inherited = functions(PREVIOUS)
    assert len(inherited) == 4
    assert functions(RELEASE) == inherited

def test_membership_preservation_aligned_spots_and_clone_names(monkeypatch):
    import numpy as np
    from bioalgo import subclone_partition as part
    rows = {
        'p': (['c', 'a', 'b'], [8, 7, 8]),
        'equivalent': (['a', 'b', 'c'], [42, 53, 53]),
        'change': (['a', 'b', 'c'], [42, -1, 53]),
        'axis': (['d', 'a', 'b'], [8, 7, 8]),
    }
    monkeypatch.setattr(part, 'sha256', lambda p: p)
    monkeypatch.setattr(part, 'array_archive_paths',
                        lambda p: ({'observation_manifest_sha256': 'obs'}, p, p))
    monkeypatch.setattr(part, '_axis', lambda p, name: np.array(rows[p][0 if name == 'spot_ids' else 1]))
    monkeypatch.setattr(part, '_members', lambda p: {'clone_labels'})
    def b(p):
        return {'prediction': p, 'prediction_manifest_sha256': p, 'observation_sha256': 'obs'}
    parent = {('real', n): b('p') for n in range(4)}
    new = {('real', i): b(p) for i, p in enumerate(['equivalent', 'change', 'axis'])}
    out = part.membership_comparison(parent, new)
    assert out['domains']['real'] == {'cases': 4, 'unchanged': 1, 'changed': 1, 'unpaired': 2}
    assert out['used_for_acceptance'] is False
