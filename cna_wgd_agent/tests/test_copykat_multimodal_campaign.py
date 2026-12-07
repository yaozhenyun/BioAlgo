"""End-to-end v2 controller fixtures; no model APIs, Docker or scientific claim.

Extend the legacy orchestration fixture while keeping real controller gates,
stage receipts, visualization registration, fresh-panel selection and delivery
inventory. Only external execution/rendering and scientific measurements are
explicit test doubles.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo import copykat_capabilities, copykat_multimodal_runtime as runtime
from bioalgo import copykat_multimodal_release as release, copykat_real_suite, round_visualization
from bioalgo.autonomy_seal import verify_events
from bioalgo.campaign_limits import RoundDeadlineExceeded
from bioalgo.copykat_multimodal import VERSION, multimodal_policy
from bioalgo.provider import ProviderError
from bioalgo.util import read_json, sha256, write_json
from bioalgo.workers import WorkerResult
from test_copykat_campaign_flow import framework
from test_copykat_protocol import passing_evidence


@pytest.fixture
def multimodal(framework, monkeypatch, request):
    root, config, roles, checked_replays = framework
    config.update(campaign_version=VERSION, real_suite='suite.json', qualification_seed=456789)
    cohort = getattr(request, 'param', None) == 'cohort'
    patient_counts = {'P2': 3, 'P5': 3, 'P6': 1, 'P9': 3} if cohort else {'P2': 3, 'P6': 1}
    if cohort:
        from bioalgo.copykat_cohort import VERSION as COHORT_VERSION
        config['campaign_version'] = COHORT_VERSION
    config['seed_candidate']['io_contract'] = 'npz_multimodal_v2'
    options = {'missing_patient': None, 'image_gain': True, 'visualization_error': False,
               'partial_candidate': None, 'qualification_reference_failure': False}
    reference_calls, render_calls, verification_calls, all_applications = [], [], [], []
    sections = []
    for pid, count in patient_counts.items():
        for rep in range(1, count + 1):
            sid = f'{pid}-section-{rep}'
            observation = write_json(root / 'inputs' / (sid + '.json'), {'id': sid})
            domain = write_json(root / 'inputs' / (sid + '-domain.json'), {'fixture': True})
            sections.append({'id': sid, 'dataset_id': sid, 'patient_id': pid, 'observation': str(observation),
                             'domain': str(domain), 'observation_sha256': sha256(observation),
                             'domain_sha256': sha256(domain)})
    patients = []
    for pid in patient_counts:
        path = write_json(root / 'inputs' / (pid + '-frozen.json'), {'fixture': True})
        patients.append({'id': pid, 'frozen_manifest': str(path)})
    suite_path = write_json(root / 'suite.json', {'fixture': 'controller only'})
    suite = {'manifest': str(suite_path), 'protocol': str(root / 'protocol.json'),
             'sections': sections, 'patients': patients}
    monkeypatch.setattr(copykat_real_suite, 'load_real_suite', lambda *a, **k: deepcopy(suite))
    baseline_rows, _ = passing_evidence()
    development = {'split': 'development', 'seeds': [123], 'cases': [
        {'id': f'123-{r["family"]}-{r["scenario"]}', 'family': r['family'], 'scenario': r['scenario'],
         'seed': 123, 'observation_manifest': str(root / 'dense.json')} for r in baseline_rows]}
    monkeypatch.setattr(campaign, 'checked_panel', lambda *a: deepcopy(development))
    old_apply = campaign.apply_candidate

    def apply(observation, candidate, output, **kwargs):
        app = old_apply(observation, candidate, output, **kwargs)
        app.update(candidate_sha256=candidate['code_sha256'], io_contract=candidate['io_contract'])
        all_applications.append({'candidate': candidate['id'], 'observation': str(observation), 'output': str(output)})
        return app
    monkeypatch.setattr(campaign, 'apply_candidate', apply)
    old_evaluate = campaign.evaluate_panel

    def evaluate(root, panel, candidate, output, **kwargs):
        batch = old_evaluate(root, panel, candidate, output, **kwargs)
        batch['split'] = panel['split']
        for row in batch['rows']:
            row.update(id=f'{row["seed"]}-{row["family"]}-{row["scenario"]}',
                       application={'status': 'completed', 'candidate_sha256': candidate['code_sha256']})
        if candidate['id'] == options['partial_candidate'] and panel['split'] == 'development':
            # Match evaluate_panel's actual incremental path; the controller's
            # real recovery helper must find these already written rows.
            write_json(Path(output) / 'rows.json', batch['rows'][:1])
            raise RoundDeadlineExceeded('Fixture bounded interruption after one completed simulation')
        return batch
    monkeypatch.setattr(campaign, 'evaluate_panel', evaluate)

    def prepare_panel(*args, **kwargs):
        panel = deepcopy(development)
        panel.update(seeds=kwargs['seeds'], split='evaluation')
        for case in panel['cases']:
            case['seed'] = kwargs['seeds'][0]
            case['id'] = f'{case["seed"]}-{case["family"]}-{case["scenario"]}'
        return panel
    monkeypatch.setattr(campaign, 'prepare_panel', prepare_panel)

    def prepare(root, suite_path, output, **kwargs):
        prepared = {'kind': 'prepared_multimodal_real_suite_v2', 'sections': {},
                    'suite_manifest': str(suite_path), 'suite_sha256': sha256(suite_path)}
        for section in sections:
            sid = section['id']
            arms = {mode: str(write_json(Path(output) / sid / (mode + '.json'), {'id': sid, 'mode': mode}))
                    for mode in ('with_he', 'without_he')}
            prepared['sections'][sid] = {**section, **arms, 'pair': {'paired_inputs_verified': True}}
        return prepared
    monkeypatch.setattr(runtime, 'prepare_multimodal_inputs', prepare)

    def reference(root, panel, candidate, output, **kwargs):
        reference_calls.append({'candidate': candidate['id'], 'seeds': list(panel['seeds']), 'split': panel['split'],
                                'case_ids': [c['id'] for c in panel['cases']]})
        rows, _ = passing_evidence()
        for row in rows:
            row.update(seed=panel['seeds'][0], id=f'{panel["seeds"][0]}-{row["family"]}-{row["scenario"]}')
            view = write_json(Path(output) / row['id'] / 'observation.json', {'reference_mask': [], 'fixture': True})
            app = apply(view, candidate, Path(output) / row['id'] / 'application', **kwargs)
            row.update(reference_free_observation=str(view), observation_manifest=str(root / 'dense.json'),
                       prediction=app['prediction'], application=app)
        checks = dict.fromkeys(('complete_cases', 'execution', 'coverage', 'positive_accuracy', 'negative_controls'), True)
        if options['qualification_reference_failure'] and panel['split'] == 'evaluation':
            checks['positive_accuracy'] = False
        return {'status': 'passed' if all(checks.values()) else 'failed', 'checks': checks,
                'rows': rows, 'summary': {'planned': len(rows), 'measured': len(rows)}}
    monkeypatch.setattr(copykat_capabilities, 'evaluate_reference_free', reference)

    def real(root, suite_path, prepared, candidate, output, **kwargs):
        _, profile = passing_evidence()
        result = {'status': 'completed', 'patients': {}, 'applications': {},
                  'image_ablation': {'status': 'completed', 'patients': {}}}
        for pid in patient_counts:
            if pid == options['missing_patient']:
                continue
            result['patients'][pid] = deepcopy(profile)
            result['patients'][pid]['sections'] = [s['id'] for s in sections if s['patient_id'] == pid]
            without = dict(profile['candidate'])
            if options['image_gain']:
                without = {key: value - .03 for key, value in without.items()}
            result['image_ablation']['patients'][pid] = {'status': 'completed', 'paired_inputs_verified': True,
                'morphology_kind': 'actual_he', 'with_he': dict(profile['candidate']), 'without_he': without}
        result['paired_scores'] = {mode: {'status': 'completed', 'patients': {
            pid: {**deepcopy(patient), 'candidate': deepcopy(result['image_ablation']['patients'][pid][mode])}
            for pid, patient in result['patients'].items()}} for mode in ('with_he', 'without_he')}
        for sid, section in prepared['sections'].items():
            result['applications'][sid] = {mode: apply(section[mode], candidate, Path(output) / sid / mode, **kwargs)
                                           for mode in ('with_he', 'without_he')}
        return result
    monkeypatch.setattr(runtime, 'evaluate_multimodal_real', real)
    monkeypatch.setattr(runtime, 'real_report_cases', lambda measured, prepared: [
        {'id': sid + '-' + mode, 'patient_id': section['patient_id'],
         'prediction': measured.get('applications', {}).get(sid, {}).get(mode, {}).get('prediction')}
        for sid, section in prepared['sections'].items() for mode in ('with_he', 'without_he')])

    def verify(*args, **kwargs):
        verification_calls.append({'tag': args[2], 'candidate': args[3]['id']})
        return {'status': 'verified', 'gates': {}, 'fixture': 'scientific recomputation mocked'}
    monkeypatch.setattr(release, 'verify_multimodal_final_evidence', verify)

    def render(output, **kwargs):
        render_calls.append(deepcopy(kwargs))
        output = Path(output)
        manifest = write_json(output / 'manifest.json', {'fixture': True, 'candidate_id': kwargs['candidate_id'],
            'incumbent_id': kwargs['incumbent_id'], 'qualification_status': kwargs['qualification_status'],
            'simulation_case_count': len(kwargs['simulation_rows']), 'real_case_count': len(kwargs['real_cases'])})
        page = output / 'index.html'
        page.write_text('<p>Controller fixture: no scientific figures.</p>')
        return {'candidate_id': kwargs['candidate_id'], 'index_html': str(page), 'manifest': str(manifest),
                'manifest_sha256': sha256(manifest), 'figures': [],
                'case_count': len(kwargs['simulation_rows']) + len(kwargs['real_cases']),
                'worker_initial_files': {'report_context.json': json.dumps({'fixture': True})}}
    monkeypatch.setattr(round_visualization, 'render_round_report', render)

    def attach(report, output, **kwargs):
        path = write_json(Path(output) / 'interpretation.json', kwargs)
        return {'status': kwargs.get('status', 'completed'), 'manifest': str(path)}
    monkeypatch.setattr(round_visualization, 'attach_visualization_interpretation', attach)
    old_run = campaign.DeepAgentsWorker.run

    def run(self, role, prompt, output, required_artifacts, initial_files=None, **kwargs):
        if role != 'visualization_agent':
            return old_run(self, role, prompt, output, required_artifacts, initial_files=initial_files, **kwargs)
        roles.append(role)
        if options['visualization_error']:
            raise ProviderError('role_request_limit', 'Fixture visualization interpretation unavailable')
        output = Path(output)
        output.mkdir(parents=True)
        for name, content in (initial_files or {}).items():
            (output / name).write_text(content)
        path = output / 'visualization.md'
        path.write_text('Fixture narrative only; no scientific results claimed.')
        return WorkerResult('fixture', str(output), [{'path': str(path), 'sha256': sha256(path)}], 'fixture', 'fixture', {})
    monkeypatch.setattr(campaign.DeepAgentsWorker, 'run', run)
    return SimpleNamespace(root=root, config=config, roles=roles, replays=checked_replays, options=options,
        reference_calls=reference_calls, render_calls=render_calls, verification_calls=verification_calls,
        all_applications=all_applications)


def test_v2_two_patient_release_fresh_reference_panel_and_twelve_replays(multimodal):
    fixture = multimodal
    result = campaign.run_campaign(fixture.root, fixture.config, 'v2-release')
    assert result['status'] == 'qualified', result
    assert result['rounds'] == 2
    assert len(fixture.replays) == 12
    assert fixture.verification_calls == [{'tag': 'round-002', 'candidate': 'round-002'}]
    assert fixture.reference_calls[-1]['split'] == 'evaluation'
    assert fixture.reference_calls[-1]['seeds'] == [fixture.config['qualification_seed']]
    assert fixture.reference_calls[-1]['case_ids'] != fixture.reference_calls[0]['case_ids']
    assert all(call['split'] == 'development' for call in fixture.reference_calls[:-1])
    release_doc = read_json(result['release'])
    assert release_doc['policy'] == multimodal_policy()
    assert release_doc['candidate']['io_contract'] == 'npz_multimodal_v2'
    assert sha256(release_doc['generated_artifact']) == release_doc['candidate_sha256']
    folder = fixture.root / 'runs/v2-release'
    assert verify_events(folder)[-1]['event'] == 'qualified'
    from bioalgo.copykat_release import verify_delivery_identity
    _, verified, config = verify_delivery_identity(result['release'])
    assert verified['candidate_sha256'] == release_doc['candidate_sha256'] and config['campaign_version'] == VERSION


def test_visualization_role_order_index_and_pre_round_incumbent(multimodal):
    fixture = multimodal
    result = campaign.run_campaign(fixture.root, fixture.config, 'v2-visualization')
    assert result['status'] == 'qualified', result
    assert fixture.roles == ['researcher', 'visualization_agent',
        'experiment_manager', 'code_reviewer', 'developer', 'code_reviewer', 'visualization_agent', 'performance_analyst',
        'experiment_manager', 'code_reviewer', 'developer', 'code_reviewer', 'visualization_agent', 'visualization_agent']
    index = read_json(result['visualizations'])
    assert [r['candidate_id'] for r in index['reports']] == ['seed', 'round-001', 'round-002', 'round-002']
    assert index['reports'][2]['pre_round_incumbent_id'] == 'seed'
    assert index['reports'][2]['parent_id'] == 'round-001'
    assert result['latest_visualization'] == index['reports'][-1]['index_html']
    assert fixture.render_calls[-1]['qualification_status'] == 'qualified'
    assert all(len(call['real_cases']) == 8 for call in fixture.render_calls)


@pytest.mark.parametrize('defect', ['missing_p2', 'no_image_gain'])
def test_incomplete_patient_or_absent_gain_prevents_qualification(multimodal, defect):
    fixture = multimodal
    if defect == 'missing_p2':
        fixture.options['missing_patient'] = 'P2'
    else:
        fixture.options['image_gain'] = False
    result = campaign.run_campaign(fixture.root, fixture.config, 'v2-' + defect)
    assert result['status'] == 'not_qualified', result
    assert not fixture.replays and not fixture.verification_calls
    assert all(call['split'] == 'development' for call in fixture.reference_calls)
    feedback = read_json(fixture.root / 'runs' / ('v2-' + defect) / 'round-002-feedback.json')
    target = 'real_complete_patients' if defect == 'missing_p2' else 'real_he_measured_gain'
    assert feedback['gates']['checks'][target] is False


def test_fresh_reference_failure_cannot_reuse_passing_development_capability(multimodal):
    fixture = multimodal
    fixture.options['qualification_reference_failure'] = True
    result = campaign.run_campaign(fixture.root, fixture.config, 'v2-reference-rejected')
    assert result['status'] == 'not_qualified', result
    assert fixture.reference_calls[-1]['split'] == 'evaluation'
    assert not fixture.replays and not fixture.verification_calls
    feedback = read_json(fixture.root / 'runs/v2-reference-rejected/round-002-feedback.json')
    assert feedback['gates']['checks']['real_reference_free_positive_accuracy'] is True
    assert feedback['consumed_validation']['gates']['checks']['real_reference_free_positive_accuracy'] is False


def test_visualization_provider_error_keeps_registered_figures(multimodal):
    fixture = multimodal
    fixture.config['max_rounds'] = 1
    fixture.options['visualization_error'] = True
    result = campaign.run_campaign(fixture.root, fixture.config, 'v2-narrative-unavailable')
    assert result['status'] == 'not_qualified', result
    index = read_json(result['visualizations'])
    assert len(index['reports']) == 2
    assert all(Path(row['index_html']).is_file() for row in index['reports'])
    assert all(row['interpretation']['status'] == 'interpretation_unavailable' for row in index['reports'])
    assert fixture.roles.count('visualization_agent') == 2


def test_round_deadline_failure_reports_completed_partial_rows_without_new_model_call(multimodal):
    fixture = multimodal
    fixture.options['partial_candidate'] = 'round-001'
    result = campaign.run_campaign(fixture.root, fixture.config, 'v2-partial-deadline')
    assert result['status'] == 'blocked' and result['category'] == 'round_deadline', result
    assert not fixture.replays
    assert fixture.roles.count('visualization_agent') == 1  # Seed narrative only; partial presentation is deterministic.
    index = read_json(result['visualizations'])
    assert [row['candidate_id'] for row in index['reports']] == ['seed', 'round-001']
    partial = fixture.render_calls[-1]
    assert partial['qualification_status'] == 'partial_not_qualified'
    assert len(partial['simulation_rows']) == 1
    assert partial['simulation_rows'][0]['application']['candidate_sha256']
    assert Path(result['latest_visualization']).is_file()


def test_default_three_seed_multimodal_feedback_fits_routing_previews():
    """Default development plus two regression seeds must fit prompt previews.

    Numeric evidence is kept in full feedback; only explicit routing previews
    are compacted. This test catches v2 size growth without a campaign run.
    """
    from bioalgo.campaign_feedback import decision_summary, parent_decision_summary
    from bioalgo.copykat_capabilities import summarize_reference_rows
    from bioalgo.copykat_multimodal import assess_multimodal_development, real_feedback_view
    from bioalgo.copykat_campaign_runtime import aggregate_feedback
    baseline_rows, profile = passing_evidence()
    seeds = [206003, 306007, 306108]
    rows = []
    for seed in seeds:
        for original in baseline_rows:
            row = deepcopy(original)
            row.update(seed=seed, id=f'{seed}-{row["family"]}-{row["scenario"]}',
                       application={'status': 'completed'})
            rows.append(row)
    reference = summarize_reference_rows(rows, [row['id'] for row in rows])
    real = {'status': 'completed', 'patients': {pid: deepcopy(profile) for pid in ('P2', 'P6')},
            'reference_capability': reference,
            'image_ablation': {'status': 'completed', 'patients': {pid: {
                'status': 'completed', 'paired_inputs_verified': True, 'morphology_kind': 'actual_he',
                'with_he': dict(profile['candidate']), 'without_he': dict(profile['CopyKAT'])}
                for pid in ('P2', 'P6')}}}
    gate = assess_multimodal_development(rows, real, seeds=seeds, semantics_passed=True)
    feedback = {'gates': gate, 'real_public_selection': real_feedback_view(real),
                'development': aggregate_feedback(rows),
                'development_by_seed': {str(seed): aggregate_feedback([row for row in rows if row['seed'] == seed]) for seed in seeds}}
    preview = decision_summary(feedback)
    parent = parent_decision_summary({'gate_checks': gate['checks'], 'per_seed': gate['per_seed'],
                                      'real': feedback['real_public_selection']})
    assert len(preview) <= 14000 and len(parent) <= 14000
    assert json.loads(preview)['gates']['checks'] == gate['checks']
    assert feedback['real_public_selection']['reference_capability']['metrics']
    assert feedback['real_public_selection']['reference_capability']['by_seed']
