"""Sealed release orchestration; scorers/jobs are fixtures, never executed."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from functools import partial

import pytest
from bioalgo import copykat_release as release
from bioalgo.autonomous_runtime import Journal
from bioalgo.autonomy_seal import CampaignSeal, verify_events
from bioalgo.copykat_protocol import FAMILIES, SCENARIOS
from bioalgo.util import write_json, read_json, sha256
from test_copykat_protocol import passing_evidence


def fixture_panel(path, seed, split):
    """Real panel receipts and unique bindings; no biological arrays or jobs."""
    path = Path(path)
    journal = Journal(path / 'cases')
    cases = []
    for family in FAMILIES:
        for scenario in SCENARIOS:
            key = f'{seed}-{family}-{scenario}'
            def operation(out, family=family, scenario=scenario, key=key):
                case = {'id': key, 'seed': seed, 'family': family, 'scenario': scenario}
                for field, digest in (('observation_manifest', 'observation_sha256'),
                                      ('truth_manifest', 'truth_sha256'), ('baseline', 'baseline_sha256')):
                    artifact = write_json(out / (field + '.json'), {'seed': seed, 'family': family, 'scenario': scenario})
                    case[field] = str(artifact)
                    case[digest] = sha256(artifact)
                return case
            cases.append(journal.stage(key, {'seed': seed, 'family': family, 'scenario': scenario}, operation))
    panel = {'kind': 'copykat_v2_panel', 'status': 'completed', 'seeds': [seed], 'split': split, 'cases': cases}
    write_json(path / 'manifest.json', panel)
    return panel


@pytest.fixture
def saved(tmp_path, monkeypatch):
    root = tmp_path
    # Use the fixture's real project root when resolving its real files. This
    # avoids thousands of irrelevant DrvFS source-directory stats; all resolver
    # validation and file hashing still execute unchanged.
    from bioalgo import util, copykat_release_scope
    from bioalgo.paths import resolve_artifact
    resolver = partial(resolve_artifact, root=root)
    monkeypatch.setattr(util, 'resolve_artifact', resolver)
    monkeypatch.setattr(copykat_release_scope, 'resolve_artifact', resolver)
    folder = root / 'run'
    panels = [fixture_panel(root / f'panel-{seed}', seed, 'development' if index == 0 else 'evaluation')
              for index, seed in enumerate((206003, 306007, 306108))]
    paths = [root / f'panel-{seed}' / 'manifest.json' for seed in (206003, 306007, 306108)]
    config = {'development_panel': str(paths[0]), 'regression_panels': [str(p) for p in paths[1:]],
              'qualification_seed': 406007}
    candidate = {'code_sha256': 'fixture'}
    seal = CampaignSeal(folder)
    seal.create(config, paths)
    journal = Journal(folder / 'stages')
    def stage(name, result=None, *, operation=None, inputs=None, log=True):
        if log:
            seal.append('stage_started', {'name': name})
        value = journal.stage(name, inputs or {}, operation or (lambda _: deepcopy(result)))
        if log:
            seal.append('stage_completed', {'name': name, 'receipt_sha256': sha256(folder / 'stages' / name / 'complete.json')})
        return value
    def prepare_real(out):
        obs = write_json(out / 'observation.json', {})
        protocol = write_json(out / 'protocol.json', {'datasets': [{'observation': str(obs)}]})
        return {'protocol': str(protocol)}
    prepared = stage('real-inputs', operation=prepare_real)
    observation = Path(read_json(prepared['protocol'])['datasets'][0]['observation'])
    qualification = stage('round-001-qualification-panel',
        operation=lambda out: fixture_panel(out / 'panel', 406007, 'evaluation'),
        inputs={'seed': 406007, 'candidate_sha256': candidate['code_sha256']})
    _, real = passing_evidence()
    metric_truth = {}
    def batch(panel_list, split):
        rows = []
        templates, _ = passing_evidence()
        for panel in panel_list:
            for case, template in zip(panel['cases'], templates):
                measured = deepcopy(template)
                measured['seed'] = case['seed']
                prediction = 'prediction-' + case['id']
                metric_truth[prediction] = measured
                row = {**deepcopy(measured), **deepcopy(case), 'prediction': prediction,
                       'application': {'status': 'completed', 'prediction': prediction, 'job': {'spec': {'timeout': 60}}}}
                rows.append(row)
        return {'rows': rows, 'seeds': [s for p in panel_list for s in p['seeds']], 'split': split}
    stages = {'development': batch(panels, 'development'), 'qualification': batch([qualification], 'evaluation'),
              'semantics': {'status': 'passed'}, 'ambiguity': {'status': 'passed'},
              'real': {'status': 'completed', 'prediction': 'real-prediction', 'job': {'spec': {'timeout': 60}}}}
    checked = []
    monkeypatch.setattr(release, 'check_application', lambda app, inputs: checked.append((app, inputs)))
    monkeypatch.setattr(release, 'score_simulation', lambda obs, truth, pred, base: deepcopy(metric_truth[pred]))
    monkeypatch.setattr(release, 'score_real', lambda *a: deepcopy(real))
    def persist():
        for name, result in stages.items():
            stage('round-001-' + name, result)
    def verify():
        return release.verify_final_evidence(root, folder, 'round-001', candidate,
            observation, 'domain', {'status': 'passed'}, root / 'verification', image='image', limits={}, timeout=60)
    def run():
        persist()
        return verify()
    return SimpleNamespace(root=root, folder=folder, config=config, candidate=candidate, seal=seal,
        stages=stages, metrics=metric_truth, checked=checked, stage=stage, persist=persist, verify=verify, run=run)


def test_release_recomputes_exact_sealed_80_worlds_and_checks_every_application(saved):
    result = saved.run()
    assert result['status'] == 'verified'
    assert result['recomputed_worlds'] == 80
    assert len(saved.checked) == 81
    assert result['panel_scope']['development_seeds'] == [206003, 306007, 306108]
    assert result['panel_scope']['qualification_seeds'] == [406007]
    assert result['panel_scope']['qualification_attempts'] == 1
    assert 'separate historical audit' in result['panel_scope']['freshness_scope']
    assert set(result['gates']['development']['per_seed']) == {'206003', '306007', '306108'}


def test_final_evidence_is_valid_inside_unfinished_final_stage(saved):
    saved.persist()
    saved.seal.append('stage_started', {'name': 'round-001-final-evidence'})
    assert saved.verify()['status'] == 'verified'


def test_false_passing_summary_cannot_override_recomputed_scores(saved):
    for row in saved.metrics.values():
        row['candidate'] = dict(row['CopyKAT'])
    assert saved.stages['development']['rows'][0]['candidate']['PCC'] == .6
    result = saved.run()
    assert result['status'] == 'rejected'
    assert not result['gates']['qualification']['qualified']


def test_replaced_prediction_not_produced_by_application_is_rejected(saved):
    saved.stages['qualification']['rows'][0]['prediction'] = 'injected-prediction'
    with pytest.raises(ValueError, match='actual Docker output'):
        saved.run()


def test_semantics_flag_cannot_override_failed_saved_ambiguity(saved):
    saved.stages['ambiguity']['status'] = 'failed'
    assert saved.run()['status'] == 'rejected'


@pytest.mark.parametrize('batch', ['development', 'qualification'])
def test_altered_batch_seed_is_rejected_against_seal(saved, batch):
    saved.stages[batch]['seeds'] = [999]
    with pytest.raises(ValueError, match='seeds or split differ'):
        saved.run()


@pytest.mark.parametrize('change', ['missing', 'extra', 'duplicate', 'different_seed'])
def test_changed_case_inventory_is_rejected(saved, change):
    rows = saved.stages['development']['rows']
    if change == 'missing':
        rows.pop()
    elif change == 'extra':
        rows.append({**rows[0], 'scenario': 'unexpected'})
    elif change == 'duplicate':
        rows.append(deepcopy(rows[0]))
    else:
        rows[0]['seed'] = 999
    with pytest.raises(ValueError, match='cases differ from exact sealed panel'):
        saved.run()


@pytest.mark.parametrize('field', ['observation_manifest', 'truth_manifest', 'baseline'])
def test_same_content_from_different_case_path_is_rejected(saved, field):
    row = saved.stages['development']['rows'][0]
    changed = saved.root / ('replacement-' + field + '.json')
    changed.write_bytes(Path(row[field]).read_bytes())
    row[field] = str(changed)
    with pytest.raises(ValueError, match='case binding differs'):
        saved.run()


def test_missing_configured_panel_is_rejected(saved):
    Path(saved.config['regression_panels'][0]).unlink()
    with pytest.raises(FileNotFoundError):
        saved.run()


def test_changed_sealed_panel_manifest_is_rejected(saved):
    path = Path(saved.config['development_panel'])
    panel = read_json(path)
    panel['seeds'] = [999]
    write_json(path, panel)
    with pytest.raises(ValueError, match='differs from launch seal'):
        saved.run()


def test_changed_frozen_baseline_content_is_rejected(saved):
    path = Path(saved.stages['development']['rows'][0]['baseline'])
    write_json(path, {'replaced': True})
    with pytest.raises(ValueError, match='Panel source changed'):
        saved.run()


@pytest.mark.parametrize('name', ['development', 'qualification', 'real', 'semantics', 'ambiguity'])
def test_unlogged_receipt_is_not_release_evidence(saved, name):
    result = saved.stages.pop(name)
    saved.stage('round-001-' + name, result, log=False)
    with pytest.raises(ValueError, match='unique ordered sealed stage events'):
        saved.run()


def test_receipt_result_tampering_without_event_update_is_rejected(saved):
    saved.persist()
    path = saved.folder / 'stages/round-001-development/complete.json'
    receipt = read_json(path)
    receipt['result']['seeds'] = [999]
    write_json(path, receipt)
    with pytest.raises(ValueError, match='receipt differs from sealed completion'):
        saved.verify()


def test_matching_event_hash_cannot_hide_result_archive_disagreement(tmp_path):
    from bioalgo.copykat_release_scope import sealed_stage_receipt
    seal = CampaignSeal(tmp_path)
    seal.create({}, [])
    seal.append('stage_started', {'name': 'fixture'})
    Journal(tmp_path / 'stages').stage('fixture', {}, lambda _: {'status': 'failed'})
    path = tmp_path / 'stages/fixture/complete.json'
    receipt = read_json(path)
    receipt['result']['status'] = 'passed'
    write_json(path, receipt)
    seal.append('stage_completed', {'name': 'fixture', 'receipt_sha256': sha256(path)})
    with pytest.raises(ValueError, match='differs from archived result'):
        sealed_stage_receipt(tmp_path, 'fixture', verify_events(tmp_path))


@pytest.mark.parametrize('change', ['second_stage', 'second_attempt', 'resume', 'duplicate_start'])
def test_qualification_cannot_be_retried_or_reused_in_run(saved, change):
    stage = saved.folder / 'stages/round-001-qualification-panel'
    if change == 'second_stage':
        saved.seal.append('stage_started', {'name': 'round-002-qualification-panel'})
    elif change == 'second_attempt':
        (stage / 'attempt-001').mkdir()
    elif change == 'resume':
        write_json(stage / 'attempt-000/resumed-001.json', {})
    else:
        saved.seal.append('stage_started', {'name': 'round-001-qualification-panel'})
    with pytest.raises(ValueError, match='exactly one qualification-panel'):
        saved.run()


def test_missing_qualification_receipt_event_binding_is_rejected(saved):
    path = saved.folder / 'stages/round-001-qualification-panel/complete.json'
    receipt = read_json(path)
    receipt['result']['split'] = 'development'
    write_json(path, receipt)
    with pytest.raises(ValueError, match='receipt differs from sealed completion'):
        saved.run()


def test_prepared_real_receipt_is_also_event_bound(saved):
    path = saved.folder / 'stages/real-inputs/complete.json'
    receipt = read_json(path)
    receipt['result']['unsealed'] = True
    write_json(path, receipt)
    with pytest.raises(ValueError, match='receipt differs from sealed completion: real-inputs'):
        saved.run()
