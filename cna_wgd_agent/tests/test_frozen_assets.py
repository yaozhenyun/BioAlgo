"""Frozen assets remain usable without source runs and still detect tampering."""
import json
from pathlib import Path
import shutil

import pytest

from bioalgo.copykat_panel import checked_panel
from bioalgo.copykat_protocol import FAMILIES, SCENARIOS
from bioalgo.copykat_real import checked_domain
from bioalgo.copykat_research import COPYKAT_COMMIT, load_research
from bioalgo.frozen_assets import ASSET_KIND, load_asset_manifest
from bioalgo.util import sha256, write_json


def project(path):
    (path / 'src/bioalgo').mkdir(parents=True)
    (path / 'pyproject.toml').write_text('')
    return path


def wrap(destination, kind, mappings):
    manifest = destination / 'manifest.json'
    manifest.rename(destination / 'source-manifest.json')
    write_json(manifest, {'kind': ASSET_KIND, 'asset_type': kind,
        'source_manifest_sha256': sha256(destination / 'source-manifest.json'),
        'relocations': mappings})
    return manifest


@pytest.fixture
def panel_asset(tmp_path):
    old = tmp_path / 'old/runs/panel'
    cases = []
    for family in FAMILIES:
        for scenario in SCENARIOS:
            identifier = f'1-{family}-{scenario}'
            case_root = old / 'cases' / identifier
            case = {'id': identifier, 'seed': 1, 'family': family, 'scenario': scenario}
            for field, digest in [('observation_manifest', 'observation_sha256'),
                                  ('truth_manifest', 'truth_sha256'), ('baseline', 'baseline_sha256')]:
                file = write_json(case_root / 'attempt-000' / (field + '.json'), {'value': field})
                case[field], case[digest] = str(file), sha256(file)
            write_json(case_root / 'complete.json', {'result': case, 'files': {
                str(p.relative_to(case_root)): sha256(p) for p in (case_root / 'attempt-000').iterdir()}})
            cases.append(case)
    meta = {'kind': 'copykat_v2_panel', 'status': 'completed', 'split': 'development',
            'seeds': [1], 'cases': cases}
    write_json(old / 'manifest.json', meta)
    assert checked_panel(old / 'manifest.json') == meta  # Legacy contract unchanged.
    root = project(tmp_path / 'project')
    destination = root / 'benchmarks/panel'
    shutil.copytree(old, destination)
    path = wrap(destination, 'panel', {str(old): 'benchmarks/panel'})
    shutil.rmtree(tmp_path / 'old')
    return root, path, meta


def test_panel_survives_source_run_deletion_and_project_relocation(panel_asset, tmp_path):
    root, manifest, original = panel_asset
    moved = tmp_path / 'moved'
    shutil.move(root, moved)
    manifest = moved / manifest.relative_to(root)
    checked = checked_panel(manifest)
    assert len(checked['cases']) == len(FAMILIES) * len(SCENARIOS)
    for case, source in zip(checked['cases'], original['cases']):
        assert case['baseline_sha256'] == source['baseline_sha256']
        assert Path(case['baseline']).is_relative_to(moved)
        assert 'runs' not in Path(case['baseline']).parts
    assert json.loads((manifest.parent / 'source-manifest.json').read_text()) == original


def test_relocated_panel_still_checks_receipt_payloads(panel_asset):
    _, manifest, _ = panel_asset
    case = checked_panel(manifest)['cases'][0]
    receipt = manifest.parent / 'cases' / case['id'] / 'complete.json'
    evidence = json.loads(receipt.read_text())
    target = receipt.parent / 'attempt-000/extra.bin'
    target.write_bytes(b'original')
    evidence['files']['attempt-000/extra.bin'] = sha256(target)
    write_json(receipt, evidence)
    target.write_bytes(b'changed')
    with pytest.raises(ValueError, match='stage artifact changed'):
        checked_panel(manifest)


@pytest.mark.parametrize('target', ['../escape', '/outside', 'runs/old'])
def test_unsafe_or_historical_relocation_is_rejected(panel_asset, target):
    _, manifest, _ = panel_asset
    wrapper = json.loads(manifest.read_text())
    wrapper['relocations'] = {'/old': target}
    write_json(manifest, wrapper)
    with pytest.raises(ValueError):
        checked_panel(manifest)


def test_source_manifest_tampering_is_rejected(panel_asset):
    _, manifest, _ = panel_asset
    with (manifest.parent / 'source-manifest.json').open('a') as handle:
        handle.write(' ')
    with pytest.raises(ValueError, match='source manifest changed'):
        checked_panel(manifest)


def test_root_fallback_cannot_resolve_unmigrated_runs(panel_asset):
    root, manifest, _ = panel_asset
    wrapper = json.loads(manifest.read_text())
    wrapper['relocations']['/old'] = '.'
    write_json(manifest, wrapper)
    _, resolve = load_asset_manifest(manifest, 'panel')
    with pytest.raises(ValueError, match='points into runs'):
        resolve('/old/runs/missing.json')


def test_research_uses_relocated_context_and_sources(tmp_path):
    root = project(tmp_path / 'project')
    destination = root / 'sources/research/frozen'
    context = write_json(destination / 'context.json', {'kind': 'public_copykat_campaign_evidence'})
    literature = write_json(destination / 'literature.json', {})
    source = root / 'src/bioalgo/example.py'
    source.write_text('# source\n')
    write_json(destination / 'manifest.json', {
        'context': '/old/runs/research/context.json', 'context_sha256': sha256(context),
        'source_files': {'/old/src/bioalgo/example.py': sha256(source)},
        'literature_sha256': sha256(literature), 'CopyKAT_commit': COPYKAT_COMMIT})
    manifest = wrap(destination, 'research', {'/old/runs/research': 'sources/research/frozen', '/old': '.'})
    package, files = load_research(manifest)
    assert package['kind'] == 'public_copykat_campaign_evidence'
    assert all(p.is_file() and p.is_relative_to(root) for p in files)
    source.write_text('# changed\n')
    with pytest.raises(ValueError, match='research source changed'):
        load_research(manifest)


def test_real_domain_keeps_dna_hashes_and_maps_baseline(tmp_path):
    root = project(tmp_path / 'project')
    observation = write_json(root / 'data/p6/observations.json', {})
    native_arrays=root / 'baselines/p6/native/native.npz'
    native_arrays.parent.mkdir(parents=True,exist_ok=True)
    native_arrays.write_bytes(b'Explicit hash-binding fixture; no scoring claimed')
    baseline = write_json(root / 'baselines/p6/native/manifest.json',
        {'arrays_file':native_arrays.name,'arrays_sha256':sha256(native_arrays)})
    truth_file = root / 'data/p6/truth.vcf'
    truth_file.write_text('1\t1\t.\tN\t.\t.\tPASS\tEND=100;TCN_EM=2;LCN_EM=1\n')
    truth = write_json(root / 'data/p6/truth.json', {
        'kind': 'matched_bulk_dna', 'genome_build': 'GRCh38', 'pairing_source': 'fixture',
        'patient_id': 'P6', 'dataset_id': 'P6', 'interval_convention': '1-based-inclusive',
        'facets_vcf': 'truth.vcf', 'sha256': sha256(truth_file)})
    domain = root / 'baselines/p6/domain'
    write_json(domain / 'manifest.json', {'kind': 'frozen_copykat_dna_domain', 'files': {},
        'observation': '/old/data/p6/observations.json', 'observation_sha256': sha256(observation),
        'baseline_manifest': '/old/runs/native/manifest.json', 'baseline_manifest_sha256': sha256(baseline),
        'truth_manifest': '/old/data/p6/truth.json', 'truth_manifest_sha256': sha256(truth),
        'truth_array_sha256': sha256(truth_file)})
    manifest = wrap(domain, 'real_domain', {'/old/runs/native': 'baselines/p6/native', '/old': '.'})
    _, metadata = checked_domain(manifest)
    assert metadata['baseline_manifest'] == str(baseline)
    assert metadata['truth_manifest'] == str(truth)
    truth_file.write_text('broken')
    with pytest.raises(ValueError, match='hash mismatch'):
        checked_domain(manifest)
