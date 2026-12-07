"""Synthetic schema/transport fixtures, never evidence of real biological accuracy."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bioalgo.benchmark_outputs import export_optional_outputs
from bioalgo.simulation import generate_world
from bioalgo.util import read_json, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inputs(tmp_path):
    world = generate_world(tmp_path / 'world', 41, 'cna', n_spots=24, n_genes=30)
    obs = Path(world['observation_manifest'])
    om = read_json(obs)
    om.update(origin='real', real_data=True, genome_build='GRCh38')  # Test schema only; generated data remain a fixture.
    write_json(obs, om)
    with np.load(obs.parent / om['arrays_file'], allow_pickle=False) as source:
        axes = {key: source[key] for key in source.files}
    raw = tmp_path / 'raw'
    raw.mkdir()
    return obs, axes, raw


def table(raw, name, text, **metadata):
    path = raw / (name + '.tsv')
    path.write_text(text)
    return {'file': path.name, 'sha256': sha256(path), **metadata}


def export(inputs, tmp_path, outputs):
    obs, axes, raw = inputs
    write_json(raw / 'benchmark_outputs.json', {'schema_version': '1.0', 'outputs': outputs})
    return export_optional_outputs(obs, raw, tmp_path / 'exports', patient_id='fixture',
        section_id=str(axes['section_ids'][0]), candidate_sha256='f' * 64, candidate_origin='build_time_reference')


def all_outputs(inputs):
    _, axes, raw = inputs
    labels = 'Barcodes\tLabel\n' + ''.join(f'{spot}\t{i % 2}\n' for i, spot in enumerate(axes['spot_ids'][:-1]))
    return {
        'tumor_labels': table(raw, 'tumor', labels, label_definition='Fixture binary labels; not calibrated tumor inference'),
        'clone_labels': table(raw, 'clone', labels, label_definition='Fixture cluster IDs; no biological identity'),
        'segments': table(raw, 'segments', 'Unit\tChromosome\tStart\tEnd\n__sample__\t1\t0\t100000\n',
                          analysis_unit='sample', event_definition='Fixture called event'),
        'clone_profiles': table(raw, 'profiles', 'BinID\tClone_ID\tChromosome\tStart\tEnd\tCN_Score\n'
            'b0\ta\t1\t0\t100000\t0\nb1\ta\t1\t100000\t200000\t1\n'
            'b0\tb\t1\t0\t100000\t-1\nb1\tb\t1\t100000\t200000\t0\n',
            clone_definition='Fixture clones', binning_provenance='Fixture 100kb nonoverlapping bins', signal_units='log2_relative_expression')}


def test_all_families_export_with_host_identity_and_calibration(inputs, tmp_path):
    states = export(inputs, tmp_path, all_outputs(inputs))
    assert len(states) == 7 and all(s['status'] == 'completed' for s in states.values())
    obs, axes, _ = inputs
    label = read_json(states['tumor_normal']['manifest'])
    assert label['dataset_id'] == read_json(obs)['id']
    assert label['calibration_ids'] == axes['spot_ids'][axes['reference_mask']].tolist()
    assert label['observation_manifest_sha256'] == sha256(obs)
    frame = pd.read_csv(Path(states['tumor_normal']['manifest']).parent / 'labels.tsv', sep='\t')
    expected_ids = set(axes['spot_ids'][:-1]) & set(axes['spot_ids'][axes['section_ids'] == axes['section_ids'][0]])
    assert set(frame.Barcodes) == expected_ids
    segment = read_json(states['segmentation_accuracy']['manifest'])
    assert segment['eligible_units'] == [read_json(obs)['id']]
    assert pd.read_csv(Path(states['segmentation_accuracy']['manifest']).parent / 'segments.tsv', sep='\t').Unit.tolist() == [read_json(obs)['id']]


@pytest.mark.parametrize('bad', ['spoof_identity', 'barcode', 'hash', 'escape'])
def test_one_bad_output_does_not_hide_other_outputs(inputs, tmp_path, bad):
    outputs = all_outputs(inputs)
    _, _, raw = inputs
    if bad == 'spoof_identity':
        outputs['tumor_labels']['patient_id'] = 'forged'
    elif bad == 'barcode':
        outputs['tumor_labels'] = table(raw, 'tumor', 'Barcodes\tLabel\nnot-an-input\t1\n', label_definition='fixture')
    elif bad == 'hash':
        outputs['tumor_labels']['sha256'] = '0' * 64
    else:
        outside = tmp_path / 'outside.tsv'
        outside.write_text('Barcodes\tLabel\nx\t1\n')
        outputs['tumor_labels'].update(file='../outside.tsv', sha256=sha256(outside))
    states = export(inputs, tmp_path, outputs)
    assert states['tumor_normal']['status'] == 'failed'
    assert states['cna_resolution']['status'] == 'completed'


def test_unknown_sidecar_kind_cannot_smuggle_dna_evidence(inputs, tmp_path):
    states = export(inputs, tmp_path, {'loh_profile': {'allele_evidence': 'invented'}})
    assert all(s['status'] == 'failed' for s in states.values())


def test_absence_is_unsupported_not_pass(inputs, tmp_path):
    obs, axes, raw = inputs
    states = export_optional_outputs(obs, raw, tmp_path / 'out', patient_id='fixture',
        section_id=str(axes['section_ids'][0]), candidate_sha256='f' * 64, candidate_origin='build_time_reference')
    assert all(s['status'] == 'unsupported' for s in states.values())


def test_single_section_is_not_an_organ_comparison(inputs, tmp_path):
    obs, axes, _ = inputs
    axes['section_ids'][:] = axes['section_ids'][0]
    np.savez_compressed(obs.parent / read_json(obs)['arrays_file'], **axes)
    states = export(inputs, tmp_path, all_outputs(inputs))
    assert states['subclone_detection_organ']['status'] == 'unsupported'
    assert states['subclone_detection_in_slice']['status'] == 'completed'


def test_no_neutral_fill_for_incomplete_clone_profiles(inputs, tmp_path):
    outputs = all_outputs(inputs)
    raw = inputs[2]
    path = raw / outputs['clone_profiles']['file']
    path.write_text('\n'.join(path.read_text().splitlines()[:-1]) + '\n')
    outputs['clone_profiles']['sha256'] = sha256(path)
    states = export(inputs, tmp_path, outputs)
    assert states['subclone_genomic_profile']['status'] == 'failed'
    assert 'Missing clone/bin' in states['subclone_genomic_profile']['reason']


def test_spot_segments_not_promoted_to_bulk_accuracy(inputs, tmp_path):
    outputs = all_outputs(inputs)
    _, axes, raw = inputs
    outputs['segments'] = table(raw, 'segments', f'Unit\tChromosome\tStart\tEnd\n{axes["spot_ids"][0]}\t1\t0\t100000\n',
        analysis_unit='spot', event_definition='Fixture event')
    states = export(inputs, tmp_path, outputs)
    assert states['segmentation_accuracy']['status'] == 'unsupported'
    assert states['cna_resolution']['status'] == 'completed'


def test_overlapping_events_rejected(inputs, tmp_path):
    outputs = all_outputs(inputs)
    raw = inputs[2]
    outputs['segments'] = table(raw, 'segments', 'Unit\tChromosome\tStart\tEnd\n__sample__\t1\t0\t100\n__sample__\t1\t50\t150\n',
        analysis_unit='sample', event_definition='Fixture event')
    states = export(inputs, tmp_path, outputs)
    assert states['cna_resolution']['status'] == 'failed'
    assert 'Overlapping' in states['cna_resolution']['reason']


def test_empty_event_table_does_not_invent_events(inputs, tmp_path):
    outputs = all_outputs(inputs)
    outputs['segments'] = table(inputs[2], 'segments', 'Unit\tChromosome\tStart\tEnd\n',
        analysis_unit='sample', event_definition='No called events in fixture')
    states = export(inputs, tmp_path, outputs)
    assert states['cna_resolution']['status'] == 'completed'
    manifest = Path(states['cna_resolution']['manifest'])
    assert pd.read_csv(manifest.parent / 'segments.tsv', sep='\t').empty


def test_docker_optional_output_transport(inputs, tmp_path):
    """Opt-in actual Docker execution, still synthetic format validation only."""
    import os
    from bioalgo.real_execution import apply_candidate
    image = os.environ.get('BIOALGO_TEST_DOCKER_IMAGE')
    if not image:
        pytest.skip('Set BIOALGO_TEST_DOCKER_IMAGE for actual sandbox transport check')
    source = tmp_path / 'transport_fixture.py'
    source.write_text('''import argparse, hashlib, json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--input'); p.add_argument('--output'); a=p.parse_args()
out=Path(a.output).parent
with np.load(a.input, allow_pickle=False) as f:
    shape=f['counts'].shape
    np.savez_compressed(a.output, relative_cna=np.zeros(shape), callable_mask=np.ones(shape, bool))
    labels='Barcodes\\tLabel\\n'+''.join(str(s)+'\\t'+str(i%2)+'\\n' for i,s in enumerate(f['spot_ids']))
    profiles='BinID\\tClone_ID\\tChromosome\\tStart\\tEnd\\tCN_Score\\n'
    for clone in ('a','b'):
        for i in range(2):
            profiles+='g'+str(i)+'\\t'+clone+'\\t'+str(f['chromosomes'][i])+'\\t'+str(f['starts'][i])+'\\t'+str(f['ends'][i])+'\\t'+str(i-(clone=='b'))+'\\n'
    segments='Unit\\tChromosome\\tStart\\tEnd\\n__sample__\\t'+str(f['chromosomes'][0])+'\\t'+str(f['starts'][0])+'\\t'+str(f['ends'][0])+'\\n'
def record(name, text, **fields):
    path=out/(name+'.tsv'); path.write_text(text)
    return dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **fields)
outputs={
    'tumor_labels':record('tumor',labels,label_definition='Synthetic transport fixture labels, not biological inference'),
    'clone_labels':record('clones',labels,label_definition='Synthetic transport fixture clusters'),
    'segments':record('segments',segments,analysis_unit='sample',event_definition='Synthetic transport fixture event'),
    'clone_profiles':record('profiles',profiles,clone_definition='Synthetic fixture clones',binning_provenance='Two disjoint fixture gene intervals',signal_units='log2_relative_expression')}
(out/'benchmark_outputs.json').write_text(json.dumps(dict(schema_version='1.0',outputs=outputs)))
''')
    obs, axes, _ = inputs
    candidate = {'id': 'TransportFixture', 'code_artifact': str(source), 'code_sha256': sha256(source),
                 'origin': 'orchestration_fixture', 'io_contract': 'npz_v1', 'arguments': []}
    app = apply_candidate(obs, candidate, tmp_path / 'docker', image=image)
    assert app['status'] == 'completed', app
    assert app['job']['spec']['docker_user'] == f'{os.getuid()}:{os.getgid()}'
    command = app['job']['command']
    assert command[command.index('--user') + 1] == f'{os.getuid()}:{os.getgid()}'
    assert command[command.index('--cap-drop') + 1] == 'ALL'
    assert command[command.index('--network') + 1] == 'none'
    assert '--read-only' in command
    assert app['job']['resource_measurement']['status'] == 'captured'
    states = export_optional_outputs(obs, app['job']['output_dir'], tmp_path / 'docker-exports',
        patient_id='synthetic-fixture', section_id=str(axes['section_ids'][0]),
        candidate_sha256=candidate['code_sha256'], candidate_origin='orchestration_fixture')
    assert all(s['status'] == 'completed' for s in states.values()), states
    assert set(p.name for p in (tmp_path / 'docker/workspace').iterdir()) == {'candidate.py', 'input.npz'}


@pytest.mark.parametrize('other', ['absent', 'malformed'])
def test_panel_retains_method_exclusions_after_native_scoring(inputs, tmp_path, monkeypatch, other):
    from bioalgo import real_execution as rx
    from bioalgo.live import assemble_prediction
    obs, axes, raw = inputs
    protocol = write_json(tmp_path / 'protocol.json', {'schema_version': '1.0', 'image': 'fixture',
        'scope': 'Synthetic transport fixture only', 'required_tasks': ['cna_resolution'],
        'datasets': [{'id': 'fixture', 'observation': str(obs), 'patient_id': 'fixture',
            'section_id': str(axes['section_ids'][0]), 'evaluations': [{'task': 'cna_resolution'}]}]})
    monkeypatch.setattr(rx.subprocess, 'check_output', lambda *a, **k: 'sha256:' + 'a' * 64)
    source = tmp_path / 'fixture.py'
    source.write_text('# Never executed; explicit injected application fixture\n')
    candidates = [{'id': name, 'code_artifact': str(source), 'code_sha256': sha256(source),
                   'origin': 'build_time_reference'} for name in ('Good', 'Other')]

    def application(observation, candidate, output, **kwargs):
        raw_dir = output / 'raw'
        raw_dir.mkdir(parents=True)
        np.savez_compressed(raw_dir / 'predictions.npz', relative_cna=np.zeros(axes['counts'].shape),
                            callable_mask=np.ones(axes['counts'].shape, bool))
        prediction = assemble_prediction(obs, raw_dir / 'predictions.npz', output / 'prediction', candidate['id'], origin='build_time_reference')
        if candidate['id'] == 'Good' or other == 'malformed':
            unit = '__sample__' if candidate['id'] == 'Good' else 'forged-sample'
            spec = table(raw_dir, 'events', f'Unit\tChromosome\tStart\tEnd\n{unit}\t1\t0\t100000\n',
                         analysis_unit='sample', event_definition='Synthetic transport fixture event')
            write_json(raw_dir / 'benchmark_outputs.json', {'schema_version': '1.0', 'outputs': {'segments': spec}})
        app = {'status': 'completed', 'prediction': prediction, 'validation': {'performance_comparison_eligible': True},
               'job': {'output_dir': str(raw_dir), 'status': 'completed'}}
        write_json(output / 'application.json', app)
        return app

    monkeypatch.setattr(rx, 'apply_candidate', application)
    result = rx.run_real_panel(ROOT, rx.freeze_protocol(ROOT, protocol), candidates, tmp_path / 'panel')
    assert result['planned_pairs'] == result['completed_pairs'] == 2
    assert result['status'] == 'partial'
    suite = read_json(result['datasets'][0]['suite'])
    assert suite['evaluations'][0]['status'] == 'partial'
    states = suite['evaluations'][0]['candidate_export_states']
    assert states['Other']['status'] == ('unsupported' if other == 'absent' else 'failed')
    assert result['datasets'][0]['method_coverage'][0]['excluded_methods'] == ['Other']
    scored = read_json(tmp_path / 'panel/fixture/suite/cna-resolution/result.json')
    assert scored['methods']['Good']['n_events'] == 1
    assert scored['accuracy_score'] is None
