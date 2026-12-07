from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

from bioalgo import supplemental_copykat_compat as compat
from bioalgo.autonomous_release import bound_file
from bioalgo.util import read_json, write_json, sha256, stable_hash


@pytest.fixture
def transition(tmp_path, monkeypatch):
    """Small synthetic baseline; production pins are replaced only in this fixture."""
    before = tmp_path / 'before'
    project = tmp_path / 'current'
    old = before / 'src/bioalgo'
    new = project / 'src/bioalgo'
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    (project / 'tests').mkdir()
    files = {'supplemental_copykat.py': 'def validate(): return True\n',
        'science.py': 'THRESHOLD = 0.95\ndef metric(x): return x.sum()\n',
        'reader.py': 'DOMAIN = 100000\ndef read(x): return x\n',
        'artifact_storage.py': 'def open_array_manifest(x): return x\n',
        'supplemental_copykat_retry.py': 'TIMEOUT = 21600\n',
        'autonomous_release.py': 'def arrays_path(x): return x\n'}
    for name, text in files.items():
        (old / name).write_text(text)
        (new / name).write_text(text)
    (new / 'reader.py').write_text('DOMAIN = 100000\ndef read(x): return x[0]\n')
    (project / 'tests/test_example.py').write_text('def test_example(): assert True\n')
    monkeypatch.setattr(compat, 'READER_CHANGES', {'reader.py': ('read',)})
    monkeypatch.setattr(compat, 'ADDED_DECLARATIONS', {})
    monkeypatch.setattr(compat, 'ADDED_BIN_IMPORTS', set())
    runtime = {'python': 'fixed', 'libraries': {'numpy': 'fixed'}}
    symbol_hashes = lambda path, names: {name: sha256(path) for name in names}
    api = SimpleNamespace(__file__=str(new / 'supplemental_copykat.py'),
        BASELINE_SCIENTIFIC_DEPENDENCIES=('science.py',), SOURCE_SCIENTIFIC_SYMBOLS={},
        _checked_binding=compat._binding, _verify_source_symbols=lambda *args: {},
        _symbol_hashes=symbol_hashes, _scientific_runtime=lambda: runtime)
    frozen_path = tmp_path / 'source-frozen.json'
    write_json(frozen_path, {'evaluator_files': {'science.py': sha256(old / 'science.py')}})
    approval_path = tmp_path / 'approval.json'; write_json(approval_path, {})
    meta = {'producer': bound_file(old / 'supplemental_copykat.py'),
        'frozen_source': bound_file(frozen_path), 'source_code_change_approval': bound_file(approval_path),
        'baseline_digest': 'original-fixed-digest', 'scientific_runtime': runtime,
        'source_verification': {'scoring_input_dependencies': {
            'artifact_storage.py': {'sha256': sha256(old / 'artifact_storage.py')},
            'supplemental_copykat_retry.py': {'sha256': sha256(old / 'supplemental_copykat_retry.py')},
            'autonomous_release.py': {'symbols': symbol_hashes(old / 'autonomous_release.py', ('arrays_path',))}}}}
    baseline = tmp_path / 'manifest.json'; write_json(baseline, meta)
    inventory = tmp_path / 'before-inventory.json'
    write_json(inventory, {'before': str(before), 'files': {
        'src/bioalgo/' + k: v for k, v in compat._python_files(old).items()}})
    monkeypatch.setattr(compat, 'BASELINE_SHA256', sha256(baseline))
    monkeypatch.setattr(compat, 'BEFORE_INVENTORY_SHA256', sha256(inventory))
    attestation = tmp_path / 'pretest.json'
    compat.capture_source_attestation(project, attestation)
    report = tmp_path / 'regression.xml'
    suite = ET.Element('testsuite', tests=str(len(compat.REQUIRED_TESTS)), failures='0', errors='0')
    for name in compat.REQUIRED_TESTS:
        ET.SubElement(suite, 'testcase', name=name, classname='tests.synthetic')
    ET.ElementTree(suite).write(report)
    receipt = {'kind': compat.KIND, 'transition': compat.TRANSITION,
        'baseline_manifest': bound_file(baseline), 'baseline_digest': meta['baseline_digest'],
        'before_inventory': bound_file(inventory), 'legacy_root': str(before),
        'legacy_python_files': compat._python_files(old),
        'current_python_files': compat._python_files(new),
        'preserved_science': compat._unchanged_science(old, new, api.BASELINE_SCIENTIFIC_DEPENDENCIES),
        'scientific_runtime': runtime,
        'regression_proof': compat._checked_test_proof(bound_file(attestation), bound_file(report), project)}
    receipt['receipt_digest'] = stable_hash(receipt)
    receipt_path = tmp_path / 'receipt.json'; write_json(receipt_path, receipt)
    def verify(binding=None):
        return compat.verify_compatibility_receipt(binding or bound_file(receipt_path), baseline, meta, new, api)
    return SimpleNamespace(before=before, old=old, project=project, new=new, api=api,
        meta=meta, baseline=baseline, inventory=inventory, attestation=attestation,
        report=report, receipt_path=receipt_path, receipt=receipt, verify=verify)


def _rewrite_receipt(fixture, change):
    receipt = read_json(fixture.receipt_path)
    change(receipt)
    receipt['receipt_digest'] = stable_hash({k: v for k, v in receipt.items() if k != 'receipt_digest'})
    write_json(fixture.receipt_path, receipt)


def test_compatibility_receipt_accepts_only_the_pinned_reader_transition(transition):
    before = transition.baseline.read_bytes()
    result = transition.verify()
    assert result['transition'] == compat.TRANSITION
    assert transition.baseline.read_bytes() == before


def test_compatibility_receipt_rejects_tampering(transition):
    binding = bound_file(transition.receipt_path)
    _rewrite_receipt(transition, lambda receipt: receipt.update(scope='unreviewed'))
    with pytest.raises(ValueError, match='binding changed'):
        transition.verify(binding)


def test_compatibility_receipt_rejects_unknown_transition(transition):
    _rewrite_receipt(transition, lambda receipt: receipt.update(transition='arbitrary-new-reader'))
    with pytest.raises(ValueError, match='Unsupported baseline compatibility transition'):
        transition.verify()


def test_compatibility_receipt_rejects_changed_current_source(transition):
    (transition.new / 'reader.py').write_text('def read(x): return 0\n')
    with pytest.raises(ValueError, match='current reader/source hashes changed'):
        transition.verify()


def test_compatibility_receipt_rejects_rebound_reader_without_new_test_proof(transition):
    (transition.new / 'reader.py').write_text('DOMAIN = 100000\ndef read(x): return x[-1]\n')
    _rewrite_receipt(transition, lambda receipt: receipt.update(current_python_files=compat._python_files(transition.new)))
    with pytest.raises(ValueError, match='changed source or tests'):
        transition.verify()


def test_compatibility_receipt_rejects_added_transitive_source(transition):
    (transition.new / 'unreviewed_helper.py').write_text('THRESHOLD = 0\n')
    with pytest.raises(ValueError, match='current reader/source hashes changed'):
        transition.verify()


def test_compatibility_receipt_rejects_changed_legacy_snapshot(transition):
    (transition.old / 'science.py').write_text('THRESHOLD = 0\n')
    with pytest.raises(ValueError, match='legacy source snapshot changed'):
        transition.verify()


def test_compatibility_receipt_rejects_changed_scientific_gate_even_if_hashes_rebound(transition):
    (transition.new / 'science.py').write_text('THRESHOLD = 0\ndef metric(x): return x.sum()\n')
    _rewrite_receipt(transition, lambda receipt: receipt.update(current_python_files=compat._python_files(transition.new)))
    with pytest.raises(ValueError, match='Unsupported scientific dependency transition'):
        transition.verify()


def test_compatibility_receipt_rejects_changed_domain_inside_reader_module(transition):
    (transition.new / 'reader.py').write_text('DOMAIN = 1\ndef read(x): return x[0]\n')
    _rewrite_receipt(transition, lambda receipt: receipt.update(current_python_files=compat._python_files(transition.new)))
    with pytest.raises(ValueError, match='Unsupported scientific AST transition'):
        transition.verify()


def test_compatibility_receipt_rejects_a_different_frozen_baseline(transition):
    transition.baseline.write_text('{}')
    with pytest.raises(ValueError, match='different frozen baseline'):
        transition.verify()


def test_compatibility_receipt_rejects_unpinned_path(transition):
    with pytest.raises(ValueError, match='explicit absolute path and SHA256'):
        transition.verify({'path': str(transition.receipt_path)})


def test_compatibility_receipt_rejects_changed_runtime(transition):
    transition.api._scientific_runtime = lambda: {'python': 'changed'}
    with pytest.raises(ValueError, match='scientific runtime changed'):
        transition.verify()


def test_compatibility_receipt_rejects_stale_proof_after_test_edit(transition):
    (transition.project / 'tests/test_example.py').write_text('def test_example(): pass\n')
    with pytest.raises(ValueError, match='changed source or tests'):
        transition.verify()


@pytest.mark.parametrize('mutation', ['missing', 'failure', 'skip', 'collection_error'])
def test_compatibility_proof_requires_all_successful_equivalence_tests(transition, mutation):
    tree = ET.parse(transition.report)
    suite = tree.getroot(); case = suite.find('testcase')
    if mutation == 'missing': suite.remove(case)
    elif mutation == 'failure': ET.SubElement(case, 'failure')
    elif mutation == 'skip': ET.SubElement(case, 'skipped')
    else: suite.set('errors', '1')
    tree.write(transition.report)
    with pytest.raises(ValueError, match='proof'):
        compat._checked_test_proof(bound_file(transition.attestation), bound_file(transition.report), transition.project)


def test_pretest_attestation_cannot_be_overwritten(transition):
    with pytest.raises(ValueError, match='already exists'):
        compat.capture_source_attestation(transition.project, transition.attestation)
