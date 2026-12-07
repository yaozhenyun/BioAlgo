"""Small receipt-derived provenance; never reread binary scientific payloads.

The caller must have verified the receipt with check_stage_receipt. Missing or
ambiguous provenance means unknown comparability, not scientific failure.
"""
import json
from pathlib import Path
import re

_FIELDS = (
    ('observation_manifest', 'observation_sha256', 'source'),
    ('truth_manifest', 'truth_sha256', 'truth'),
    ('baseline', 'baseline_sha256', 'baseline'),
)


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def verified_case_provenance(case, receipt_path, verified_receipt, resolve):
    """Extract exactly six content bindings from an already-verified receipt.

    Aliases that resolve to the same file are ambiguous even with equal hashes.
    Only small JSON manifests are read; no array loading or extra array hashing.
    Absolute/escaping array names and unbound manifests are treated as unknown.
    Historical manifests without arrays_file remain supported without annotation.
    """
    try:
        root = Path(receipt_path).resolve().parent
        files = verified_receipt['files']
        if not isinstance(files, dict):
            return None
        indexed = {}
        for name, digest in files.items():
            if not isinstance(name, str) or not _digest(digest):
                return None
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                return None
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or path in indexed:
                return None
            indexed[path] = digest
        result = {'schema_version': 1, 'provenance': 'verified_panel_receipt'}
        for field, digest_field, prefix in _FIELDS:
            manifest = Path(resolve(case[field])).resolve()
            if not manifest.is_relative_to(root):
                return None
            digest = indexed.get(manifest)
            if not _digest(digest) or digest != case.get(digest_field):
                return None
            # Parsing manifests does not duplicate receipt array hashing.
            if manifest.stat().st_size > 1048576:
                return None
            meta = json.loads(manifest.read_text(encoding='utf-8'))
            if not isinstance(meta, dict):
                return None
            name = meta.get('arrays_file')
            if not isinstance(name, str) or not name or '\\' in name:
                return None
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                return None
            arrays = (manifest.parent / relative).resolve()
            if not arrays.is_relative_to(manifest.parent) or not arrays.is_relative_to(root):
                return None
            array_digest = indexed.get(arrays)
            if not _digest(array_digest):
                return None
            if 'arrays_sha256' in meta and meta['arrays_sha256'] != array_digest:
                return None
            result[prefix + '_manifest_sha256'] = digest
            result[prefix + '_arrays_sha256'] = array_digest
        return result
    except (KeyError, TypeError, ValueError, OSError):
        return None


# These are identities of content, not new acceptance gates. The mask domain is
# determined by the original arrays and exact scorer source, never by row counts.
_BINDING_HASHES = (
    'source_manifest_sha256', 'source_arrays_sha256', 'truth_manifest_sha256',
    'truth_arrays_sha256', 'baseline_manifest_sha256', 'baseline_arrays_sha256',
    'scoring_rules_sha256', 'fixed_domain_identity_sha256', 'input_sha256',
    'candidate_sha256', 'candidate_arguments_sha256', 'execution_image_sha256',
)
_DOMAIN_COUNTS = ('fixed_domain_entries', 'eligible_entries')
_SCALARS = ('full_coverage', 'domain_coverage', 'negative_rmse', 'negative_altered_fraction')
_METRICS = ('PCC', 'Gain_AUC', 'Loss_AUC', 'Macro_AUC')


def _hash_json(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
        separators=(',', ':')).encode('utf-8')).hexdigest()


def scoring_rules_sha256():
    """Read small scorer/view source files once per evaluation; never arrays."""
    import hashlib
    import sys
    from importlib.metadata import version, PackageNotFoundError
    base = Path(__file__).parent
    names = ('copykat_native.py', 'copykat_protocol.py', 'evaluators/__init__.py', 'reference.py',
             'binning.py', 'observations.py', 'copykat_capabilities.py',
             'copykat_multimodal.py', 'artifact_storage.py', 'paths.py', 'util.py')
    try:
        return _hash_json({
            'source': {name: hashlib.sha256((base / name).read_bytes()).hexdigest()
                       for name in names},
            'numeric_runtime': {name: version(name) for name in ('numpy', 'scipy', 'scikit-learn')},
            'python': list(sys.version_info[:3]),
        })
    except (OSError, PackageNotFoundError):
        # Provenance is optional diagnostic evidence, never another science gate.
        return None


def _domain_identity(binding):
    return _hash_json({key: binding[key] for key in (
        'source_arrays_sha256', 'baseline_arrays_sha256', 'scoring_rules_sha256',
        'reference_mode')})


def _safe_binding(value):
    """Revalidate archived fields and omit all arbitrary path/text members."""
    unknown = {'status': 'unknown', 'reason': 'binding_missing_or_invalid'}
    if not isinstance(value, dict) or value.get('status') != 'verified':
        return unknown
    if any(not _digest(value.get(key)) for key in _BINDING_HASHES):
        return unknown
    if (value.get('reference_mode') != 'inferred'
            or value.get('io_contract') not in ('npz_v1', 'npz_multimodal_v2', 'bioalgo_csr_v1')
            or value.get('output_resolution') not in ('gene', 'bin')):
        return unknown
    width = value.get('genes_per_bin')
    if (value['output_resolution'] == 'bin' and (type(width) is not int or width < 1)
            or value['output_resolution'] == 'gene' and width is not None):
        return unknown
    fields = (*_BINDING_HASHES, 'reference_mode', 'io_contract', 'output_resolution', 'genes_per_bin')
    result = {key: value.get(key) for key in fields}
    if result['fixed_domain_identity_sha256'] != _domain_identity(result):
        return unknown
    return {'status': 'verified', **result}


def bind_reference_world(row, provenance, rules_sha256, candidate, view_receipt):
    """Bind one fresh scored world to verified source receipts and execution.

    Old feedback is deliberately not upgraded. A missing binding suppresses only
    diagnostic deltas, while the original qualification checks remain unchanged.
    """
    unknown = {'status': 'unknown', 'reason': 'binding_missing_or_invalid'}
    app = row.get('application', {})
    provenance = provenance if isinstance(provenance, dict) else {}
    view_receipt = view_receipt if isinstance(view_receipt, dict) else {}
    fields = _BINDING_HASHES[:6]
    if (row.get('failure') or app.get('status') != 'completed'
            or provenance.get('provenance') != 'verified_panel_receipt'
            or any(not _digest(provenance.get(key)) for key in fields)
            or not _digest(rules_sha256)
            or candidate.get('code_sha256') != app.get('candidate_sha256')
            or not _digest(app.get('candidate_sha256'))
            or not _digest(row.get('view_manifest_sha256'))
            or app.get('observation_manifest_sha256') != row['view_manifest_sha256']
            or row.get('source_observation_sha256') != provenance['source_manifest_sha256']
            or row.get('truth_manifest_sha256') != provenance['truth_manifest_sha256']
            or row.get('baseline_manifest_sha256') != provenance['baseline_manifest_sha256']
            or view_receipt.get('manifest_sha256') != row['view_manifest_sha256']
            or view_receipt.get('source_observation_sha256') != provenance['source_manifest_sha256']
            or view_receipt.get('source_arrays_sha256') != provenance['source_arrays_sha256']
            or view_receipt.get('reference_mode') != 'inferred'
            or view_receipt.get('with_image') is not False
            or view_receipt.get('truth_used') is not False):
        return unknown
    args = app.get('candidate_arguments')
    image = app.get('image')
    if not isinstance(args, list) or not all(isinstance(x, str) for x in args) or not isinstance(image, str) or not image:
        return unknown
    result = {key: provenance[key] for key in fields}
    result.update(status='verified', scoring_rules_sha256=rules_sha256,
        input_sha256=app.get('input_sha256'), candidate_sha256=app.get('candidate_sha256'),
        candidate_arguments_sha256=_hash_json(args), execution_image_sha256=_hash_json(image),
        reference_mode='inferred', io_contract=app.get('io_contract'),
        output_resolution=app.get('output_resolution'), genes_per_bin=app.get('genes_per_bin'))
    result['fixed_domain_identity_sha256'] = _domain_identity(result)
    return _safe_binding(result)


def _number(value):
    import math
    try:
        return value if type(value) in (int, float) and math.isfinite(value) else None
    except OverflowError:
        return None


def _cell(record, key):
    from .campaign_evidence import _measurement
    if not isinstance(record, dict) or key not in record:
        return _measurement(None)
    value = _number(record[key])
    return _measurement({'mean': value, 'defined': int(value is not None), 'planned': 1})


def reference_world_feedback(row):
    """One lossless scalar world, with no application paths, logs, or arrays."""
    from .copykat_protocol import FAMILIES, SCENARIOS
    from .campaign_evidence import _safe_id, sanitize_mechanism_diagnostics
    identifier = _safe_id(row.get('id'))
    seed = str(row.get('seed'))
    if (not seed.isdigit() or len(seed) > 20 or row.get('family') not in FAMILIES
            or row.get('scenario') not in SCENARIOS):
        raise ValueError('Invalid reference-free world identity')
    app = row.get('application', {})
    completed = not row.get('failure') and app.get('status') == 'completed'
    execution = 'completed' if completed else (
        'execution_or_scoring_failed' if row.get('failure') or app.get('status') else 'unknown')
    result = {'case_id': identifier, 'seed': seed, 'family': row['family'],
        'scenario': row['scenario'], 'scope': 'reference_free', 'execution': execution,
        'binding': _safe_binding(row.get('reference_free_binding')), 'metrics': {},
        'negative_controls': {key: _cell(row, key) for key in _SCALARS},
        'domain_counts': {key: row.get(key) if type(row.get(key)) is int and row[key] >= 0 else None
                          for key in _DOMAIN_COUNTS},
        'mechanism_diagnostics': sanitize_mechanism_diagnostics(row.get('mechanism_diagnostics', {}))}
    for method in ('candidate', 'CopyKAT'):
        result['metrics'][method] = {key: _cell(row.get(method), key) for key in _METRICS}
    return result


def _safe_world(value):
    """Validate public scalar facts again when pairing an archived document."""
    from .copykat_protocol import FAMILIES, SCENARIOS
    from .campaign_evidence import _safe_id, _measurement, sanitize_mechanism_diagnostics
    if not isinstance(value, dict):
        raise ValueError('Invalid reference-free world')
    case_id = _safe_id(value.get('case_id'))
    seed = str(value.get('seed'))
    if (not seed.isdigit() or len(seed) > 20 or value.get('family') not in FAMILIES
            or value.get('scenario') not in SCENARIOS or value.get('scope') != 'reference_free'):
        raise ValueError('Invalid reference-free world scope or identity')
    def measured(cell):
        if not isinstance(cell, dict) or cell.get('status') == 'missing':
            return _measurement(None)
        return _measurement({'mean': cell.get('value'), 'defined': cell.get('defined'),
                             'planned': cell.get('planned')})
    result = {'case_id': case_id, 'seed': seed, 'family': value['family'],
              'scenario': value['scenario'], 'scope': 'reference_free',
              'execution': value.get('execution') if value.get('execution') in
                  ('completed', 'execution_or_scoring_failed') else 'unknown',
              'binding': _safe_binding(value.get('binding')),
              'metrics': {method: {key: measured(value.get('metrics', {}).get(method, {}).get(key))
                           for key in _METRICS} for method in ('candidate', 'CopyKAT')},
              'negative_controls': {key: measured(value.get('negative_controls', {}).get(key))
                                    for key in _SCALARS},
              'domain_counts': {key: value.get('domain_counts', {}).get(key)
                  if type(value.get('domain_counts', {}).get(key)) is int
                  and value['domain_counts'][key] >= 0 else None for key in _DOMAIN_COUNTS},
              'mechanism_diagnostics': sanitize_mechanism_diagnostics(value.get('mechanism_diagnostics', {}))}
    return result


def _worlds(feedback):
    value = feedback.get('real_public_selection', {}).get('reference_capability', {})
    if value is None:
        return {}  # Explicitly unknown historical capability, not a measured zero.
    rows = value.get('worlds', [])
    if not isinstance(rows, list):
        raise ValueError('Invalid reference-free world table')
    indexed = {}
    for item in rows:
        world = _safe_world(item)
        if world['case_id'] in indexed:
            raise ValueError('Duplicate reference-free world')
        indexed[world['case_id']] = world
    return indexed


def paired_reference_free(parent_feedback, current_feedback, identity):
    """Strict per-world content pairs; legacy/missing identities remain unknown."""
    from .campaign_evidence import _measurement, _pair
    previous, current = _worlds(parent_feedback), _worlds(current_feedback)
    cases, statuses = [], {}
    mismatch_counts = {}
    improved = degraded = equal = 0
    for key in sorted(previous.keys() | current.keys()):
        p, c = previous.get(key), current.get(key)
        status = 'paired'
        if p is None or c is None:
            status = 'parent_not_measured' if p is None else 'current_not_measured'
        elif p['execution'] != 'completed' or c['execution'] != 'completed':
            status = 'execution_or_scoring_failed' if 'execution_or_scoring_failed' in (
                p['execution'], c['execution']) else 'execution_unknown'
        elif p['binding']['status'] != 'verified' or c['binding']['status'] != 'verified':
            status = 'binding_unknown'
        elif (p['binding']['candidate_sha256'] != identity.get('parent_code_sha256')
                or c['binding']['candidate_sha256'] != identity.get('current_code_sha256')):
            status = 'candidate_identity_mismatch'
        elif (any(p[name] != c[name] for name in ('seed', 'family', 'scenario'))
                or any(p['binding'][name] != c['binding'][name]
                    for name in p['binding'] if name not in ('candidate_sha256', 'status'))):
            status = 'content_or_protocol_mismatch'
        elif any(p['domain_counts'][name] is None or p['domain_counts'][name] != c['domain_counts'][name]
                 for name in _DOMAIN_COUNTS):
            status = 'domain_count_unknown_or_mismatch'
        if status == 'paired' and any(
                p['metrics']['CopyKAT'][name] != c['metrics']['CopyKAT'][name] for name in _METRICS):
            status = 'baseline_measurement_mismatch'
        mismatch_fields = []
        if status == 'content_or_protocol_mismatch':
            mismatch_fields = sorted(
                [name for name in ('seed', 'family', 'scenario') if p[name] != c[name]]
                + ['binding.' + name for name in p['binding']
                   if name not in ('candidate_sha256', 'status')
                   and p['binding'][name] != c['binding'][name]])
            for name in mismatch_fields:
                mismatch_counts[name] = mismatch_counts.get(name, 0) + 1
        statuses[status] = statuses.get(status, 0) + 1
        known = c or p
        case = {name: known[name] for name in ('case_id', 'seed', 'family', 'scenario', 'scope')}
        case.update(status=status, content_or_protocol_mismatch_fields=mismatch_fields, parent_binding=p['binding'] if p else {'status': 'missing'},
            current_binding=c['binding'] if c else {'status': 'missing'},
            parent_execution=p['execution'] if p else 'not_measured',
            current_execution=c['execution'] if c else 'not_measured',
            parent_domain_counts=p['domain_counts'] if p else {},
            current_domain_counts=c['domain_counts'] if c else {},
            metrics={}, negative_controls={}, mechanism_diagnostics={
                'parent': p['mechanism_diagnostics'] if p else {'status': 'missing', 'stages': []},
                'current': c['mechanism_diagnostics'] if c else {'status': 'missing', 'stages': []}})
        def pair(a, b):
            result = _pair(a, b, comparable=status == 'paired')
            if status != 'paired':
                result['status'] = status
            return result
        for metric in _METRICS:
            case['metrics'][metric] = {method: pair(
                p['metrics'][method][metric] if p else _measurement(None),
                c['metrics'][method][metric] if c else _measurement(None))
                for method in ('candidate', 'CopyKAT')}
            delta = case['metrics'][metric]['candidate']['delta']
            if metric in ('PCC', 'Macro_AUC') and delta is not None:
                improved += delta > 0
                degraded += delta < 0
                equal += delta == 0
        for name in _SCALARS:
            case['negative_controls'][name] = pair(p['negative_controls'][name] if p else _measurement(None),
                                                   c['negative_controls'][name] if c else _measurement(None))
        cases.append(case)
    summary = {'scope': 'reference_free', 'parent_cases': len(previous), 'current_cases': len(current),
        'strict_paired_worlds': statuses.get('paired', 0), 'pairing_status_counts': statuses,
        'content_or_protocol_mismatch_field_counts': dict(sorted(mismatch_counts.items())),
        'paired_PCC_or_Macro_AUC_cells': improved + degraded + equal,
        'improved_cells': improved, 'degraded_cells': degraded, 'equal_cells': equal,
        'status': 'measured_comparison' if improved + degraded + equal else 'no_defined_paired_metrics',
        'full_evidence': 'comparison.json/reference_free',
        'interpretation': 'Only same-content original worlds, truth, fixed baseline, rules and candidate inputs are paired. Missing legacy provenance is unknown; equal scores do not prove identical predictions or a no-op.'}
    return {'scope': 'reference_free', 'summary': summary, 'cases': cases}



def compact_reference_facts(reference, comparison, identity=None):
    """Preserve existing aggregate citations; do not duplicate new world tables.

    Legacy metrics/by_seed pointers are public, controller-produced aggregate
    evidence and remain readable. Only the new per-world table is kept in the
    separate feedback/comparison documents. Explicitly unknown stays null.
    """
    from copy import deepcopy
    from .campaign_evidence import _count, _measurement
    if reference is None:
        return None
    checks = {key: value for key, value in reference.get('checks', {}).items()
              if key in ('complete_cases', 'execution', 'coverage', 'positive_accuracy', 'negative_controls')
              and type(value) is bool}
    result = {'scope': 'reference_free', 'status': reference.get('status')
              if reference.get('status') in ('passed', 'failed', 'not_measured') else 'unknown',
              'checks': checks, 'planned': _count(reference.get('summary', {}).get('planned')),
              'measured': _count(reference.get('summary', {}).get('measured')),
              'worlds_evidence': 'feedback.json/real_public_selection/reference_capability/worlds',
              'paired_evidence': 'comparison.json/reference_free'}
    # These pre-existing aggregate fields have stable evidence/citation paths.
    # Copy only their established public view, never raw rows, worlds or bindings.
    for key in ('summary', 'metrics', 'by_seed'):
        if key in reference:
            result[key] = deepcopy(reference[key])
    if not comparison:
        return result
    worlds = _worlds({'real_public_selection': {'reference_capability': reference}})
    seen, statuses = set(), {}
    improved = degraded = equal = 0
    for case in comparison.get('cases', []):
        key = case.get('case_id')
        if key in seen:
            raise ValueError('Duplicate reference-free comparison world')
        seen.add(key)
        world = worlds.get(key)
        status = case.get('status')
        allowed = {'paired', 'parent_not_measured', 'current_not_measured',
            'execution_or_scoring_failed', 'execution_unknown', 'binding_unknown',
            'candidate_identity_mismatch', 'content_or_protocol_mismatch',
            'domain_count_unknown_or_mismatch', 'baseline_measurement_mismatch'}
        if status not in allowed or case.get('scope') != 'reference_free':
            raise ValueError('Invalid reference-free comparison status or scope')
        if world:
            if (any(case.get(k) != world[k] for k in ('seed', 'family', 'scenario'))
                    or case.get('current_execution') != world['execution']
                    or case.get('current_binding') != world['binding']
                    or case.get('current_domain_counts') != world['domain_counts']):
                raise ValueError('Reference-free comparison disagrees with measured world')
        elif case.get('current_execution') != 'not_measured':
            raise ValueError('Reference-free comparison current world is not measured')
        if status == 'paired':
            p, c = _safe_binding(case.get('parent_binding')), _safe_binding(case.get('current_binding'))
            if (not world or world['execution'] != 'completed' or case.get('parent_execution') != 'completed'
                    or p['status'] != 'verified' or c['status'] != 'verified'
                    or not identity or p.get('candidate_sha256') != identity.get('parent_code_sha256')
                    or c.get('candidate_sha256') != identity.get('current_code_sha256')
                    or any(p[k] != c[k] for k in p if k not in ('status', 'candidate_sha256'))
                    or any(case.get('parent_domain_counts', {}).get(k) is None
                        or case['parent_domain_counts'][k] != world['domain_counts'][k] for k in _DOMAIN_COUNTS)):
                raise ValueError('Unbound reference-free paired comparison')
        for metric in _METRICS:
            for method in ('candidate', 'CopyKAT'):
                pair = case.get('metrics', {}).get(metric, {}).get(method, {})
                expected = world['metrics'][method][metric] if world else _measurement(None)
                if pair.get('current') != expected:
                    raise ValueError('Reference-free metric disagrees with measured world')
                pv = _number(pair.get('parent', {}).get('value'))
                cv = expected['value']
                delta = cv - pv if status == 'paired' and cv is not None and pv is not None else None
                if pair.get('delta') != delta:
                    raise ValueError('Reference-free paired delta disagrees with measured world')
                if status == 'paired' and method == 'CopyKAT' and pair.get('parent') != expected:
                    raise ValueError('Reference-free baseline measurement mismatch')
                if method == 'candidate' and metric in ('PCC', 'Macro_AUC') and delta is not None:
                    improved += delta > 0
                    degraded += delta < 0
                    equal += delta == 0
        for name in _SCALARS:
            pair = case.get('negative_controls', {}).get(name, {})
            expected = world['negative_controls'][name] if world else _measurement(None)
            if pair.get('current') != expected:
                raise ValueError('Reference-free control disagrees with measured world')
            pv, cv = _number(pair.get('parent', {}).get('value')), expected['value']
            delta = cv - pv if status == 'paired' and cv is not None and pv is not None else None
            if pair.get('delta') != delta:
                raise ValueError('Reference-free control delta disagrees with measured world')
        statuses[status] = statuses.get(status, 0) + 1
    if comparison.get('cases') and not set(worlds).issubset(seen):
        raise ValueError('Reference-free comparison omits measured worlds')
    result['paired_summary'] = {'scope': 'reference_free', 'current_worlds': len(worlds),
        'comparison_worlds': len(seen), 'strict_paired_worlds': statuses.get('paired', 0),
        'pairing_status_counts': statuses, 'paired_PCC_or_Macro_AUC_cells': improved + degraded + equal,
        'improved_cells': improved, 'degraded_cells': degraded, 'equal_cells': equal,
        'status': 'measured_comparison' if improved + degraded + equal else 'no_defined_paired_metrics'}
    return result
