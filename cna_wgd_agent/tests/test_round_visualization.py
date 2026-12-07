import html
import json
from pathlib import Path

import numpy as np
import pytest

from bioalgo.round_visualization import (
    _sample_matrix, _bounded_interpretation_context, render_round_report, attach_visualization_interpretation,
)
from bioalgo.util import sha256, write_json


def fixture_case(root, *, offset=0., real=False):
    root.mkdir(parents=True)
    n, g = 8, 12
    axes = {'spot_ids': np.array([f's{i}' for i in range(n)]),
            'gene_ids': np.array([f'g{i}' for i in range(g)]),
            'chromosomes': np.array(['1'] * 6 + ['2'] * 6),
            'starts': np.arange(g) * 100, 'ends': np.arange(g) * 100 + 99}
    signal = np.tile(np.array([-.4] * 4 + [0.] * 4 + [.5] * 4), (n, 1))
    coordinates = np.c_[np.arange(n) % 4, np.arange(n) // 4].astype(float)
    np.savez_compressed(root / 'obs.npz', **axes, coordinates=coordinates,
                        counts=np.zeros((n, g), dtype=np.int32), reference_mask=np.zeros(n, dtype=bool))
    observation = write_json(root / 'observation.json', {'id': 'fixture', 'arrays_file': 'obs.npz',
        'arrays_sha256': sha256(root / 'obs.npz'), 'origin': 'real' if real else 'simulation',
        'morphology_kind': 'absent'})
    np.savez_compressed(root / 'truth.npz', relative_signal=signal)
    truth = write_json(root / 'truth.json', {'arrays_file': 'truth.npz', 'arrays_sha256': sha256(root / 'truth.npz')})
    np.savez_compressed(root / 'prediction.npz', **axes, relative_cna=signal + offset,
                        callable_mask=np.ones((n, g), dtype=bool))
    prediction = write_json(root / 'prediction.json', {'arrays_file': 'prediction.npz',
        'arrays_sha256': sha256(root / 'prediction.npz')})
    np.savez_compressed(root / 'baseline.npz', **axes, scores=signal * .1,
                        callable_mask=np.ones((n, g), dtype=bool))
    baseline = write_json(root / 'baseline.json', {'arrays_file': 'baseline.npz',
        'arrays_sha256': sha256(root / 'baseline.npz')})
    case = {'id': 'explicit-engineering-fixture', 'seed': 1, 'family': 'fixture', 'scenario': 'fixture',
            'observation_manifest': str(observation), 'truth_manifest': str(truth),
            'prediction': str(prediction), 'baseline': str(baseline),
            'candidate': {'PCC': .9, 'Gain_AUC': .8, 'Loss_AUC': .7, 'Macro_AUC': .75},
            'CopyKAT': {'PCC': .8, 'Gain_AUC': .7, 'Loss_AUC': .6, 'Macro_AUC': .65},
            'full_coverage': 1.}
    if real:
        table = root / 'aligned_cn.tsv'
        table.write_text('Chromosome\tStart\tEnd\tGT_Score\tCandidate_CN_Score\tCopyKAT_CN_Score\n'
                         '1\t0\t100\t1\t-0.4\t-0.04\n1\t100\t200\t2\t0\t0\n2\t0\t100\t3\t0.5\t0.05\n')
        case['aligned_cn_tsv'] = str(table)
    return case


def test_stream_matrix_does_not_load_full_archive(tmp_path, monkeypatch):
    matrix = np.arange(100 * 80, dtype=np.float64).reshape(100, 80)
    path = tmp_path / 'matrix.npz'
    np.savez_compressed(path, relative_cna=matrix)
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('full matrix loading forbidden'))
    result = _sample_matrix(path, 'relative_cna', np.array([2, 7, 90]), np.array([1, 12, 75]), matrix.shape)
    np.testing.assert_equal(result, matrix[np.ix_([2, 7, 90], [1, 12, 75])])
    with pytest.raises(ValueError, match='shape'):
        _sample_matrix(path, 'relative_cna', np.array([1]), np.array([1]), (10, 80))


def test_round_reports_fixed_prior_incumbent_and_truth(tmp_path, monkeypatch):
    from bioalgo import round_visualization as renderer
    save = renderer._save_figure
    color_ranges = []

    def inspect_figure(figure, output, stem, title, caption):
        if stem.endswith('-genome'):
            color_ranges.append([ax.images[0].norm.vmax for ax in figure.axes if ax.images])
            assert all(tick.get_rotation() == 90 for ax in figure.axes if ax.images for tick in ax.get_xticklabels())
        return save(figure, output, stem, title, caption)

    monkeypatch.setattr(renderer, '_save_figure', inspect_figure)
    case = fixture_case(tmp_path / 'inputs')
    seed = render_round_report(tmp_path / 'seed', candidate_id='seed', simulation_rows=[case])
    current = render_round_report(tmp_path / 'round', candidate_id='round-001', simulation_rows=[case],
                                   incumbent_id='seed', incumbent_report=seed)
    manifest = json.loads(Path(current['manifest']).read_text())
    assert manifest['pre_round_incumbent_id'] == 'seed'
    assert current['figures'] == 4
    assert color_ranges[-1] == pytest.approx([1., 1., 1., .25])  # Native CopyKAT is not log2.
    assert manifest['cases'][0]['display_sampling']['spots_displayed'] == 8
    assert manifest['cases'][0]['candidate_display']['sha256']
    page = Path(current['index_html']).read_text()
    assert 'simulated spot/gene signal' in page and 'native units/color range' in page
    assert '<details>' in page and 'loading="lazy"' in page
    assert 'No spatial' not in page  # real-only warning belongs to real DNA panel
    packet = current['worker_initial_files']['report_context.json']
    assert str(tmp_path) not in packet and 'relative_signal' not in packet
    with pytest.raises(ValueError, match='identity'):
        render_round_report(tmp_path / 'bad', candidate_id='round-002', incumbent_id='foreign', incumbent_report=seed)


def test_real_bulk_truth_is_patient_profile_not_spatial_truth(tmp_path, monkeypatch):
    from bioalgo import round_visualization as renderer
    save = renderer._save_figure

    def inspect_figure(figure, output, stem, title, caption):
        if stem.endswith('-dna'):
            assert all(tick.get_rotation() == 90 for tick in figure.axes[-1].get_xticklabels())
        return save(figure, output, stem, title, caption)

    monkeypatch.setattr(renderer, '_save_figure', inspect_figure)
    case = fixture_case(tmp_path / 'inputs', real=True)
    case.pop('truth_manifest')  # Real-data renderer never requests a per-spot truth array.
    report = render_round_report(tmp_path / 'report', candidate_id='fixture', real_cases=[case])
    manifest = json.loads(Path(report['manifest']).read_text())
    record = manifest['cases'][0]
    assert len(record['figures']) == 3
    assert record['truth_scope'].startswith('patient-level bulk DNA only')
    assert record['display_sampling']['histology'] == 'absent_or_withheld'
    assert not record['warnings']
    assert any(figure['id'].endswith('-dna') for figure in record['figures'])
    assert 'Real-data maps show predictions only' in Path(report['index_html']).read_text()


def test_verified_image_overlay_and_no_spatial_dna_claim(tmp_path, monkeypatch):
    from bioalgo import copykat_capabilities
    case = fixture_case(tmp_path / 'inputs', real=True)
    monkeypatch.setattr(copykat_capabilities, 'multimodal_arrays', lambda observation, axes: {
        'image_available': np.array(True), 'image_rgb': np.full((30, 40, 3), 200, np.uint8),
        'image_coordinates': axes['coordinates'] * 7})
    report = render_round_report(tmp_path / 'report', candidate_id='fixture', real_cases=[case])
    manifest = json.loads(Path(report['manifest']).read_text())
    assert manifest['cases'][0]['display_sampling']['histology'] == 'actual_source_verified'
    assert any(f['id'].endswith('-he') for f in manifest['cases'][0]['figures'])
    assert 'not H&E annotations or spatial DNA ground truth' in html.unescape(Path(report['index_html']).read_text())


def test_patient_aggregate_only_draws_dna_and_metrics_without_invented_spots(tmp_path):
    case = fixture_case(tmp_path / 'inputs', real=True)
    aggregate = {'id': 'P2-fixture-patient', 'patient_aggregate': True, 'aligned_cn_tsv': case['aligned_cn_tsv'],
                 'metrics': case, 'description': 'Fixture patient aggregate; no section receives bulk DNA labels.'}
    report = render_round_report(tmp_path / 'aggregate', candidate_id='fixture', real_cases=[aggregate])
    record = json.loads(Path(report['manifest']).read_text())['cases'][0]
    assert len(record['figures']) == 1 and record['figures'][0]['id'].endswith('-dna')
    assert not record['warnings']
    assert 'Fixture patient aggregate' in Path(report['index_html']).read_text()
    assert 'artificial aggregate spot map' in report['worker_initial_files']['report_context.json']


def test_frozen_baseline_report_never_labels_a_candidate_prediction(tmp_path):
    case = fixture_case(tmp_path / 'inputs', real=True)
    case.pop('prediction')
    case['candidate'] = {}
    case['status'] = 'baseline_only_no_candidate'
    Path(case['aligned_cn_tsv']).write_text('Chromosome\tStart\tEnd\tGT_Score\tCopyKAT_CN_Score\n'
        '1\t0\t100\t1\t-0.04\n2\t0\t100\t3\t0.05\n')
    report = render_round_report(tmp_path / 'baseline-only', candidate_id='fixed-baseline-only', real_cases=[case])
    record = json.loads(Path(report['manifest']).read_text())['cases'][0]
    assert not record['warnings']
    assert 'No new algorithm was executed' in Path(report['index_html']).read_text()


def test_large_interpretation_context_keeps_real_and_balances_simulation_groups():
    cases = [{'id': f'{family}-{scenario}-{mode}-{seed}', 'kind': 'simulation', 'family': family,
              'scenario': scenario, 'reference_mode': mode, 'description': 'fixture ' * 130}
             for family in ('nb', 'resample') for scenario in ('cna', 'negative', 'wgd')
             for mode in ('supplied', 'inferred') for seed in range(4)]
    cases += [{'id': f'real-{index}', 'kind': 'real', 'description': 'fixture ' * 130} for index in range(4)]
    packet = _bounded_interpretation_context({'cases': cases}, limit=24000)
    assert len(packet.encode('utf-8')) <= 24000
    context = json.loads(packet)
    assert context['n_cases_total'] == 52 and context['n_cases_included'] < 52
    selected = context['cases']
    assert len([case for case in selected if case['kind'] == 'real']) == 4
    simulation = [case for case in selected if case['kind'] == 'simulation']
    assert {case['family'] for case in simulation} == {'nb', 'resample'}
    assert {case['reference_mode'] for case in simulation} == {'supplied', 'inferred'}
    assert {case['scenario'] for case in simulation} == {'cna', 'negative', 'wgd'}


def test_failed_case_is_not_hidden_and_interpretation_never_mutates_render(tmp_path):
    report = render_round_report(tmp_path / 'report', candidate_id='failed-round', simulation_rows=[{
        'id': 'failed-case', 'failure': 'fixture execution failed /private/truth/SECRET_PAYLOAD', 'candidate': {'PCC': None}}])
    page = Path(report['index_html']).read_text()
    assert 'fixture execution failed' in page and 'unavailable' in page
    packet = report['worker_initial_files']['report_context.json']
    assert 'SECRET_PAYLOAD' not in packet and '/private/truth' not in packet
    before = {p.name: sha256(p) for p in Path(report['index_html']).parent.iterdir() if p.is_file()}
    companion = attach_visualization_interpretation(report, tmp_path / 'interpretation', status='model_failed')
    after = {p.name: sha256(p) for p in Path(report['index_html']).parent.iterdir() if p.is_file()}
    assert before == after
    assert 'deterministic figures' in Path(companion['index_html']).read_text()
    with pytest.raises(ValueError, match='outside'):
        attach_visualization_interpretation(report, tmp_path / 'report' / 'nested')


@pytest.mark.parametrize('backend', ['native', 'json_action'])
def test_visualization_role_has_only_reads_and_dedicated_submission(tmp_path, monkeypatch, backend):
    from bioalgo.provider import Provider
    from bioalgo.workers import DeepAgentsWorker
    monkeypatch.setenv('LLM_API_KEY', 'fixture-only')
    provider = Provider(tmp_path / 'requests.jsonl', request_limit=1, max_retries=0)
    narrative = 'Figure metrics-001 shows the fixture scores. Bulk DNA has no spot truth.'

    def transport(payload):
        if backend == 'native':
            names = {item['name'] for item in payload['tools']}
            output = [{'type': 'function_call', 'name': 'submit_visualization', 'call_id': 'submit',
                       'arguments': json.dumps({'content': narrative})}]
        else:
            names = {item.get('function', item)['name'] for item in
                     json.loads(payload['instructions'].split('Available tools:\n', 1)[1])}
            output = [{'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text',
                'text': json.dumps({'tool': 'submit_visualization', 'arguments': {'content': narrative}})}]}]
        assert names == {'ls', 'read_file', 'glob', 'grep', 'read_json', 'submit_visualization'}
        return {'status': 'completed', 'model': 'fixture', 'output': output, 'usage': {'total_tokens': 1}}

    monkeypatch.setattr(provider, '_transport', transport)
    result = DeepAgentsWorker(provider, backend, explicit_submission=True).run(
        'visualization_agent', 'Explain frozen figures.', tmp_path / 'workers',
        required_artifacts=['visualization.md'], initial_files={'report_context.json': '{}'})
    assert (Path(result.workspace) / 'visualization.md').read_text() == narrative
    assert result.audit['completion_basis'] == 'visualization_interpretation_submission'
    with pytest.raises(ValueError, match='only read-only'):
        DeepAgentsWorker(provider).run('visualization_agent', 'Bad', tmp_path / 'bad-workers',
            required_artifacts=['visualization.md'], initial_files={'truth.json': '{}'})
