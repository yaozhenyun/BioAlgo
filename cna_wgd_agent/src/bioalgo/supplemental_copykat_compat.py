"""Explicit, hash-pinned adapter for one frozen baseline reader transition.

This is not a new baseline or scientific-policy approval. The caller must supply
an externally pinned receipt binding. No environment variable, mutable registry,
old-manifest rewrite, R execution or fallback source waiver is supported.
"""
from pathlib import Path
import ast
import xml.etree.ElementTree as ET

from .autonomous_release import bound_file
from .util import read_json, write_json, sha256, stable_hash

KIND = 'supplemental_copykat_bin_reader_compatibility_v1'
TRANSITION = 'hra000437-frozen-gene-reader-to-bin25-v1'
BASELINE_SHA256 = '9c6c1872d02762b42a775f2db708f9e760a88a359c56eed731e32b3338dd0c74'
BEFORE_INVENTORY_SHA256 = '096ddb7edba73b9c8d61677f8c8b57730d369e68941601270e893a47d77b4237'
# Only these old top-level declarations may change. Every other AST node in
# these dependencies, including policies, metric functions and observation
# contracts, must remain byte-for-byte equivalent at the AST level.
READER_CHANGES = {
    'contracts.py': ('CandidateSpec', 'PredictionBundle'),
    'artifact_storage.py': ('array_archive_paths',),
    'copykat_native.py': ('score_simulation',),
    'real_benchmark.py': ('export_profile',),
    'evaluators/__init__.py': ('validate_bundle', 'evaluate_bundle'),
    'supplemental_copykat.py': ('_score_region', 'validate_supplemental_copykat',
        'prepare_supplemental_copykat', 'score_supplemental_copykat'),
}
ADDED_DECLARATIONS = {'real_benchmark.py': ('_export_binned_profile',)}
ADDED_BIN_IMPORTS = {'artifact_storage.py', 'evaluators/__init__.py'}
REQUIRED_TESTS = (
    'test_binned_simulation_metrics_match_gene_reference_projection',
    'test_binned_copykat_simulation_preserves_fixed_domain_metrics',
    'test_binned_real_copykat_preserves_frozen_domain_and_metrics',
    'test_binned_supplemental_copykat_preserves_frozen_domain_and_metrics',
    'test_compatibility_receipt_rejects_tampering',
    'test_compatibility_receipt_rejects_unknown_transition',
    'test_compatibility_receipt_rejects_changed_current_source',
)


def _binding(value):
    if (not isinstance(value, dict) or set(value) != {'path', 'sha256'}
            or not isinstance(value.get('path'), str) or not Path(value['path']).is_absolute()
            or not isinstance(value.get('sha256'), str) or len(value['sha256']) != 64):
        raise ValueError('Compatibility requires an explicit absolute path and SHA256 binding')
    try:
        if bound_file(value['path']) != value:
            raise ValueError('Compatibility artifact binding changed')
    except OSError as exc:
        raise ValueError('Compatibility artifact is unavailable') from exc
    return Path(value['path'])


def _python_files(root):
    root = Path(root).resolve()
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob('*.py'))}


def capture_source_attestation(project_root, output):
    root = Path(project_root).resolve()
    result = {'kind': 'bioalgo_bin_reader_pretest_source_v1',
        'python_files': _python_files(root / 'src/bioalgo'),
        'test_files': _python_files(root / 'tests'),
        'scope': 'full_project_regression'}
    output = Path(output)
    if output.exists():
        raise ValueError('Pretest attestation already exists; use a fresh output')
    write_json(output, result)
    return bound_file(output)


def _checked_test_proof(attestation_binding, junit_binding, project_root):
    attestation = read_json(_binding(attestation_binding))
    root = Path(project_root).resolve()
    if (attestation.get('kind') != 'bioalgo_bin_reader_pretest_source_v1'
            or attestation.get('scope') != 'full_project_regression'
            or attestation.get('python_files') != _python_files(root / 'src/bioalgo')
            or attestation.get('test_files') != _python_files(root / 'tests')):
        raise ValueError('Compatibility regression proof refers to changed source or tests')
    report = ET.parse(_binding(junit_binding)).getroot()
    cases = list(report.iter('testcase'))
    if not cases or any(c.find('failure') is not None or c.find('error') is not None for c in cases):
        raise ValueError('Compatibility regression proof contains missing or failed tests')
    # Collection errors may be represented only by the testsuite counters.
    if any(int(s.get('failures', '0')) or int(s.get('errors', '0')) for s in report.iter('testsuite')):
        raise ValueError('Compatibility regression proof has suite failures or collection errors')
    passed = {c.get('name') for c in cases if c.find('skipped') is None}
    if not set(REQUIRED_TESTS).issubset(passed):
        raise ValueError('Compatibility proof lacks required equivalence and tamper tests')
    return {'source_attestation': attestation_binding, 'junit_report': junit_binding,
        'required_tests': list(REQUIRED_TESTS), 'tests': len(cases),
        'skipped': sum(c.find('skipped') is not None for c in cases)}


def _retained_ast(path, excluded, *, extra_names=(), allow_bin_import=False):
    tree = ast.parse(Path(path).read_text())
    retained = []
    for node in tree.body:
        name = getattr(node, 'name', None)
        if name in excluded or name in extra_names:
            continue
        if (allow_bin_import and isinstance(node, ast.ImportFrom)
                and node.module == 'binning' and node.level in (1, 2)):
            continue
        retained.append(ast.dump(node, include_attributes=False))
    return retained


def _unchanged_science(legacy_source, current_source, dependencies):
    legacy_source, current_source = Path(legacy_source), Path(current_source)
    results = {}
    for name in sorted(set(dependencies) | set(READER_CHANGES)):
        old, new = legacy_source / name, current_source / name
        if name not in READER_CHANGES:
            if sha256(old) != sha256(new):
                raise ValueError('Unsupported scientific dependency transition: ' + name)
            results[name] = {'unchanged_sha256': sha256(old)}
            continue
        before = _retained_ast(old, READER_CHANGES[name])
        after = _retained_ast(new, READER_CHANGES[name],
            extra_names=ADDED_DECLARATIONS.get(name, ()), allow_bin_import=name in ADDED_BIN_IMPORTS)
        if before != after:
            raise ValueError('Unsupported scientific AST transition: ' + name)
        results[name] = {'retained_ast_sha256': stable_hash(before),
            'reviewed_reader_symbols': list(READER_CHANGES[name])}
    return results


def _legacy_bindings(baseline_path, meta, before_inventory, legacy_root, api):
    if sha256(baseline_path) != BASELINE_SHA256:
        raise ValueError('Unsupported frozen baseline for bin-reader compatibility')
    inventory_path = _binding(before_inventory)
    if sha256(inventory_path) != BEFORE_INVENTORY_SHA256:
        raise ValueError('Unsupported original source inventory')
    inventory = read_json(inventory_path)
    legacy_root = Path(legacy_root).resolve()
    if str(legacy_root) != inventory.get('before'):
        raise ValueError('Compatibility legacy snapshot path differs from pinned inventory')
    source = legacy_root / 'src/bioalgo'
    expected = {name[len('src/bioalgo/'):]: value for name, value in inventory['files'].items()
        if name.startswith('src/bioalgo/') and name.endswith('.py')}
    if not expected or _python_files(source) != expected:
        raise ValueError('Compatibility legacy source snapshot changed')
    if sha256(source / 'supplemental_copykat.py') != meta['producer']['sha256']:
        raise ValueError('Compatibility legacy producer differs from frozen producer')
    frozen = read_json(api._checked_binding(meta['frozen_source']))
    approval = read_json(api._checked_binding(meta['source_code_change_approval']))
    for name in api.BASELINE_SCIENTIFIC_DEPENDENCIES:
        if sha256(source / name) != frozen['evaluator_files'][name]:
            raise ValueError('Compatibility legacy scientific dependency changed: ' + name)
    api._verify_source_symbols(frozen, approval, source)
    dependencies = {'artifact_storage.py': {'sha256': sha256(source / 'artifact_storage.py')},
        'supplemental_copykat_retry.py': {'sha256': sha256(source / 'supplemental_copykat_retry.py')},
        'autonomous_release.py': {'symbols': api._symbol_hashes(source / 'autonomous_release.py', ('arrays_path',))}}
    if dependencies != meta['source_verification']['scoring_input_dependencies']:
        raise ValueError('Compatibility legacy scoring reader differs from frozen reader')
    for name, symbols in api.SOURCE_SCIENTIFIC_SYMBOLS.items():
        if api._symbol_hashes(source / name, symbols) != api._symbol_hashes(Path(api.__file__).parent / name, symbols):
            raise ValueError('Compatibility scientific symbol changed: ' + name)
    if api._symbol_hashes(source / 'autonomous_release.py', ('arrays_path',)) != api._symbol_hashes(Path(api.__file__).parent / 'autonomous_release.py', ('arrays_path',)):
        raise ValueError('Compatibility bound array resolver changed')
    return source, expected, frozen, approval


def build_compatibility_receipt(baseline_manifest, before_inventory, legacy_root,
        project_root, source_attestation, junit_report, output):
    from . import supplemental_copykat as api
    baseline_path = Path(baseline_manifest).resolve()
    meta = read_json(baseline_path)
    before_binding = bound_file(Path(before_inventory).resolve())
    source, legacy_files, frozen, approval = _legacy_bindings(
        baseline_path, meta, before_binding, legacy_root, api)
    project_root = Path(project_root).resolve()
    current = project_root / 'src/bioalgo'
    science = _unchanged_science(source, current, api.BASELINE_SCIENTIFIC_DEPENDENCIES)
    proof = _checked_test_proof(bound_file(Path(source_attestation).resolve()),
        bound_file(Path(junit_report).resolve()), project_root)
    result = {'kind': KIND, 'transition': TRANSITION,
        'baseline_manifest': bound_file(baseline_path), 'baseline_digest': meta['baseline_digest'],
        'before_inventory': before_binding, 'legacy_root': str(Path(legacy_root).resolve()),
        'legacy_python_files': legacy_files, 'current_python_files': _python_files(current),
        'preserved_science': science, 'scientific_runtime': api._scientific_runtime(),
        'regression_proof': proof,
        'scope': 'Reader compatibility only; original R, data, DNA domain, metrics and thresholds unchanged'}
    result['receipt_digest'] = stable_hash(result)
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Compatibility receipt already exists; use a fresh output')
    write_json(output, result)
    binding = bound_file(output)
    # Re-enter the public validator: all original data, execution, upstream,
    # runtime, policy and region checks must still succeed after the adapter.
    api.validate_supplemental_copykat(baseline_path, compatibility_receipt=binding)
    return binding


def verify_compatibility_receipt(binding, baseline_path, meta, source, api):
    receipt = read_json(_binding(binding))
    if receipt.get('kind') != KIND or receipt.get('transition') != TRANSITION:
        raise ValueError('Unsupported baseline compatibility transition')
    if receipt.get('receipt_digest') != stable_hash({k: v for k, v in receipt.items() if k != 'receipt_digest'}):
        raise ValueError('Compatibility receipt digest changed')
    if (receipt.get('baseline_manifest') != bound_file(baseline_path)
            or receipt.get('baseline_digest') != meta.get('baseline_digest')):
        raise ValueError('Compatibility receipt names a different frozen baseline')
    old, legacy_files, frozen, approval = _legacy_bindings(baseline_path, meta,
        receipt['before_inventory'], receipt['legacy_root'], api)
    if legacy_files != receipt.get('legacy_python_files'):
        raise ValueError('Compatibility receipt legacy source inventory changed')
    if _python_files(source) != receipt.get('current_python_files'):
        raise ValueError('Compatibility current reader/source hashes changed')
    if _unchanged_science(old, source, api.BASELINE_SCIENTIFIC_DEPENDENCIES) != receipt.get('preserved_science'):
        raise ValueError('Compatibility scientific AST proof changed')
    if receipt.get('scientific_runtime') != meta['scientific_runtime'] or receipt['scientific_runtime'] != api._scientific_runtime():
        raise ValueError('Compatibility scientific runtime changed')
    proof = receipt.get('regression_proof', {})
    project_root = Path(source).resolve().parents[1]
    if _checked_test_proof(proof['source_attestation'], proof['junit_report'], project_root) != proof:
        raise ValueError('Compatibility regression proof changed')
    return receipt
