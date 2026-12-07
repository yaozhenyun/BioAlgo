"""Controller-owned paired measurements and strictly bounded scalar diagnostics.

Candidates may print one line ``[bioalgo-diagnostic] {"stage":"branch_coverage",
"selected":11,"eligible":400}``. Stages/fields are allowlisted below; only finite
numeric scalars are accepted, no arbitrary strings, arrays, paths or text. Emit
one record per (stage, optional integer mechanism_id 0..31), at most sixteen
records and 1 KiB per line. Distinct interventions must use distinct IDs; the
model's design document describes their meaning/units, never a free-form log
label. Repeated identities are ambiguous and all their records are rejected.
Collection rejection counters are evidence about missing diagnostics, not
evidence that a mechanism did not activate. These diagnostics
are candidate_self_reported observations, never independently verified truth.
The controller's candidate ID and SHA, not round labels in code/comments, identify
experiments. Pair only archive-bound measured feedback, never analyst prose.
"""
from copy import deepcopy
import json
from collections import defaultdict
import math
from pathlib import Path
import re


METRICS = ('PCC', 'Gain_AUC', 'Loss_AUC', 'Macro_AUC')
DIAGNOSTIC_FIELDS = {
    'branch_coverage': {'selected', 'eligible', 'reference_depth', 'depth_fraction'},
    'smoothing': {'entries', 'mean_own_weight', 'median_neighbors', 'half_window', 'tau'},
    'shrinkage': {'entries', 'entries_pulled', 'mean_own_weight', 'tau', 'cap'},
    'null_calibration': {'folds', 'arms', 'offset_median', 'band_median', 'lambda_median', 'defaulted_genes'},
    'baseline': {'reference_count', 'genes', 'median', 'mad', 'zero_genes'},
    'branch_applied': {'selected', 'entries', 'mean_own_weight', 'scale_mean', 'scale_min'},
    'intervention': {'selected', 'eligible', 'changed', 'statistic_min', 'statistic_median',
                     'statistic_max', 'threshold', 'mean_absolute_change'},
}
_NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
_COUNTS = {'selected', 'eligible', 'changed', 'entries', 'entries_pulled', 'folds', 'arms',
           'defaulted_genes', 'reference_count', 'genes', 'zero_genes', 'half_window'}
_MAX_DIAGNOSTICS = 16
_REJECTION_REASONS = {'invalid_json', 'invalid_schema', 'oversized_line',
                      'duplicate_identity', 'record_limit'}
_PYTHON_EXCEPTIONS = frozenset({
    'SyntaxError', 'IndentationError', 'TabError', 'NameError', 'UnboundLocalError',
    'TypeError', 'ValueError', 'IndexError', 'KeyError', 'AttributeError',
    'ImportError', 'ModuleNotFoundError', 'RuntimeError', 'NotImplementedError',
    'AssertionError', 'ZeroDivisionError', 'OverflowError', 'FloatingPointError',
    'MemoryError', 'RecursionError', 'OSError', 'FileNotFoundError',
    'PermissionError', 'IsADirectoryError', 'NotADirectoryError', 'EOFError',
    'UnicodeError', 'UnicodeDecodeError', 'UnicodeEncodeError', 'TimeoutError',
})


# Exact names emitted by supported NumPy traceback formats. Never echo a
# candidate-supplied module or arbitrary exception identifier.
_QUALIFIED_EXCEPTIONS = {
    'numpy._core._exceptions._UFuncNoLoopError': '_UFuncNoLoopError',
    'numpy.core._exceptions._UFuncNoLoopError': '_UFuncNoLoopError',
}


def _finite(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', value):
        raise ValueError('Invalid controller candidate identity')
    return value


def _sha(value):
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError('Invalid controller candidate SHA256')
    return value


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _measurement(item):
    if not isinstance(item, dict):
        return {'value': None, 'defined': None, 'planned': None, 'status': 'missing'}
    value = item.get('mean')
    return {'value': value if _finite(value) else None,
            'defined': _count(item.get('defined')), 'planned': _count(item.get('planned')),
            'status': 'measured' if _finite(value) else 'undefined'}


def _list_measurement(values):
    if not isinstance(values, list) or not values:
        return _measurement(None)
    finite = [v for v in values if _finite(v)]
    return _measurement({'mean': sum(finite) / len(finite) if finite else None,
                         'defined': len(finite), 'planned': len(values)})


def _pair(parent, current, *, comparable=True):
    delta = (current['value'] - parent['value'] if comparable
             and parent['value'] is not None and current['value'] is not None else None)
    return {'parent': parent, 'current': current, 'delta': delta,
            'status': 'paired' if delta is not None else
                      ('count_mismatch' if not comparable else 'not_measured_or_undefined')}


def _indexed(feedback):
    index = {}
    by_seed = feedback.get('development_by_seed', {})
    if not isinstance(by_seed, dict):
        raise ValueError('Expected measured development_by_seed mapping')
    for seed, rows in by_seed.items():
        seed = str(seed)
        if not seed.isdigit() or len(seed) > 20 or not isinstance(rows, list):
            raise ValueError('Invalid measured seed table')
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError('Invalid measured case')
            family, scenario = row.get('family'), row.get('scenario')
            _safe_id(family); _safe_id(scenario)
            key = (seed, family, scenario)
            if key in index:
                raise ValueError('Duplicate measured case: ' + '/'.join(key))
            index[key] = row
    return index


def _metrics(row, method, name):
    return _measurement(row.get('metrics', {}).get(method, {}).get(name))


def _case_execution(row):
    if not row:
        return {'status': 'not_measured', 'failed_worlds': None}
    failures = row.get('failures', [])
    count = len(failures) if isinstance(failures, list) else None
    return {'status': 'execution_or_scoring_failed' if count else 'no_recorded_failure',
            'failed_worlds': count}


def _real_pair(parent, current):
    result = {'parent_status': parent.get('status', 'not_measured'),
              'current_status': current.get('status', 'not_measured'), 'metrics': {}}
    for metric in METRICS:
        a, b = parent.get('CopyKAT', {}).get(metric), current.get('CopyKAT', {}).get(metric)
        if _finite(a) and _finite(b) and a != b:
            raise ValueError('CopyKAT baseline mismatch in real ' + metric)
        p, c = parent.get('candidate', {}).get(metric), current.get('candidate', {}).get(metric)
        pm = _measurement({'mean': p, 'defined': int(_finite(p)), 'planned': 1}) if 'candidate' in parent else _measurement(None)
        cm = _measurement({'mean': c, 'defined': int(_finite(c)), 'planned': 1}) if 'candidate' in current else _measurement(None)
        result['metrics'][metric] = _pair(pm, cm)
    if 'patients' in parent or 'patients' in current:
        previous, latest = parent.get('patients', {}), current.get('patients', {})
        result['patients'] = {patient: _real_pair(previous.get(patient, {}), latest.get(patient, {}))
                              for patient in sorted(set(previous) | set(latest))}
        result['scope'] = 'Per-patient comparisons on frozen domains; no pooling of patients or sections'
    return result


def paired_comparison(parent_record, parent_feedback, current_id, current_feedback, *, current_code_sha256=None):
    """Pair frozen scenario aggregates; caller binds feedback to archive receipts.

    No analyst/plan/review prose is interpreted as measurement. Missing and
    undefined are distinct and are never replaced by zero. ``summary`` is the
    compact prompt preview; serialize the complete return as comparison.json.
    """
    identity = {'source': 'controller', 'current_id': _safe_id(current_id),
                'parent_id': _safe_id(parent_record['id']),
                'parent_code_sha256': _sha(parent_record.get('code', {}).get('sha256')),
                'current_code_sha256': _sha(current_code_sha256),
                'code_comment_round_labels_are_experiment_ids': False}
    pi, ci = _indexed(parent_feedback), _indexed(current_feedback)
    cases, improved, degraded, equal = [], 0, 0, 0
    paired_worlds = 0
    for key in sorted(pi.keys() | ci.keys()):
        p, c = pi.get(key, {}), ci.get(key, {})
        pc = _metrics(p, 'candidate', 'PCC')['planned']
        cc = _metrics(c, 'candidate', 'PCC')['planned']
        comparable = pc is not None and pc == cc
        status = ('parent_not_measured' if not p else 'current_not_measured' if not c
                  else 'paired' if comparable else 'count_mismatch')
        case = {'case_id': '/'.join(key), 'seed': key[0], 'family': key[1], 'scenario': key[2],
                'status': status, 'parent_worlds': pc, 'current_worlds': cc,
                'same_case_worlds': pc if comparable else 0,
                'parent_execution': _case_execution(p), 'current_execution': _case_execution(c),
                'metrics': {}, 'negative_controls': {}}
        if comparable:
            paired_worlds += pc
        for name in METRICS:
            a, b = _metrics(p, 'CopyKAT', name), _metrics(c, 'CopyKAT', name)
            if comparable and a['value'] is not None and b['value'] is not None and a['value'] != b['value']:
                raise ValueError('CopyKAT baseline mismatch: ' + case['case_id'] + '/' + name)
            pair = _pair(_metrics(p, 'candidate', name), _metrics(c, 'candidate', name), comparable=comparable)
            case['metrics'][name] = {'candidate': pair, 'CopyKAT': _pair(a, b, comparable=comparable)}
            if name in ('PCC', 'Macro_AUC') and pair['delta'] is not None:
                improved += pair['delta'] > 0
                degraded += pair['delta'] < 0
                equal += pair['delta'] == 0
        for name in ('coverage', 'negative_rmse', 'negative_altered_fraction'):
            case['negative_controls'][name] = _pair(_list_measurement(p.get(name)), _list_measurement(c.get(name)), comparable=comparable)
        # Already schema-filtered diagnostics only; never carry arbitrary row text.
        case['mechanism_diagnostics'] = {
            'parent': _safe_aggregate_diagnostics(p.get('mechanism_diagnostics')),
            'current': _safe_aggregate_diagnostics(c.get('mechanism_diagnostics'))}
        cases.append(case)
    summary = {'scope': 'supplied_reference', 'pairing_basis': 'legacy_scenario_aggregate_counts',
               'identity': identity, 'parent_cases': len(pi), 'current_cases': len(ci),
               'matched_case_worlds': paired_worlds,
               'parent_only_cases': len(pi.keys() - ci.keys()), 'current_only_cases': len(ci.keys() - pi.keys()),
               'paired_PCC_or_Macro_AUC_cells': improved + degraded + equal,
               'improved_cells': improved, 'degraded_cells': degraded, 'equal_cells': equal,
               'status': 'measured_comparison' if improved + degraded + equal else 'no_defined_paired_metrics',
               'full_evidence': 'comparison.json',
               'interpretation': 'Deltas are current minus the selected parent on the same cases; branch coverage is self-reported, not causal proof.'}
    from .reference_free_evidence import paired_reference_free
    reference = paired_reference_free(parent_feedback, current_feedback, identity)
    # This nested preview prevents an unchanged supplied-reference aggregate
    # being interpreted as an unchanged reference-free experiment.
    summary['reference_free'] = reference['summary']
    summary['interpretation'] += ' This root table is supplied-reference only; it cannot establish a reference-free no-op. Legacy aggregate counts are not content identities.'
    return {'schema_version': 2, 'identity': identity, 'scope': 'supplied_reference',
            'summary': summary, 'cases': cases, 'reference_free': reference,
            'real': _real_pair(parent_feedback.get('real_public_selection', {}), current_feedback.get('real_public_selection', {}))}


def _validate_diagnostic(record):
    if not isinstance(record, dict) or len(record) > 10:
        return None
    stage = record.get('stage')
    if not isinstance(stage, str) or stage not in DIAGNOSTIC_FIELDS:
        return None
    if 'mechanism_id' in record and (type(record['mechanism_id']) is not int or not 0 <= record['mechanism_id'] <= 31):
        return None
    if not any(key in DIAGNOSTIC_FIELDS[stage] for key in record):
        return None
    for key, value in record.items():
        if key in ('stage', 'mechanism_id'):
            continue
        if key not in DIAGNOSTIC_FIELDS[stage] or not _finite(value) or abs(value) > 1e12:
            return None
        if key in _COUNTS and (value < 0 or int(value) != value):
            return None
    if 'selected' in record and 'eligible' in record and record['selected'] > record['eligible']:
        return None
    if 'changed' in record and 'eligible' in record and record['changed'] > record['eligible']:
        return None
    return dict(record)


_COUNT_REJECTION_DETAILS = frozenset({
    'selected_exceeds_eligible', 'changed_exceeds_eligible',
    'selected_and_changed_exceed_eligible',
})


def _diagnostic_count_rejection_detail(record):
    # Explain only an otherwise valid record; never admit the corrected copy.
    if not isinstance(record, dict) or not _finite(record.get('eligible')):
        return None
    for key in ('eligible', 'selected', 'changed'):
        if key in record and (not _finite(record[key]) or not 0 <= record[key] <= 1e12 or int(record[key]) != record[key]):
            return None
    eligible = record['eligible']
    exceeded = [key for key in ('selected', 'changed')
                if _finite(record.get(key)) and record[key] > eligible]
    if not exceeded:
        return None
    diagnostic_copy = dict(record)
    for key in exceeded:
        diagnostic_copy[key] = eligible
    if _validate_diagnostic(diagnostic_copy) is None:
        return None
    if len(exceeded) == 2:
        return 'selected_and_changed_exceed_eligible'
    return exceeded[0] + '_exceeds_eligible'


def _count_rejection_record(record):
    if not isinstance(record, dict):
        return None
    reason = _diagnostic_count_rejection_detail(record)
    if reason is None:
        return None
    return {**_identity_record(_diagnostic_key(record)), 'reason': reason,
            **{key: record[key] for key in ('eligible', 'selected', 'changed') if key in record}}


def _sanitize_count_rejection_records(records):
    if not isinstance(records, list):
        return []
    result = []
    for record in records[:_MAX_DIAGNOSTICS]:
        if not isinstance(record, dict) or not set(record) <= {'stage', 'mechanism_id', 'reason', 'eligible', 'selected', 'changed'}:
            continue
        clean = _count_rejection_record({k: v for k, v in record.items() if k != 'reason'})
        if clean is not None and record.get('reason') == clean['reason']:
            result.append(clean)
    return result


def _read_bounded_tail(path, limit=65536):
    try:
        with Path(path).open('rb') as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(0, size - limit))
            text = stream.read(limit).decode('utf-8', errors='replace')
            if size > limit:
                text = text.partition('\n')[2]
            return text
    except (OSError, TypeError, ValueError):
        return ''


def _legacy_diagnostic(line):
    match = re.fullmatch(r'\[candidate\] round-\d+ low-depth branch: low_rows=(\d+)/(\d+) \(frac<('+_NUMBER+r') of ref median depth ('+_NUMBER+r')\)', line)
    if match:
        selected, eligible, fraction, depth = map(float, match.groups())
        return {'stage': 'branch_coverage', 'selected': int(selected), 'eligible': int(eligible),
                'depth_fraction': fraction, 'reference_depth': depth}
    match = re.fullmatch(r'\[candidate\] round-\d+ low-depth branch applied: rows=(\d+) ivw_smoothing mean_own_weight=('+_NUMBER+r') entries=(\d+) spot_scale mean=('+_NUMBER+r') min=('+_NUMBER+r') \(tau_smooth='+_NUMBER+r', tau_scale='+_NUMBER+r'\)', line)
    if match:
        rows, weight, entries, mean, minimum = map(float, match.groups())
        return {'stage': 'branch_applied', 'selected': int(rows), 'entries': int(entries),
                'mean_own_weight': weight, 'scale_mean': mean, 'scale_min': minimum}
    match = re.fullmatch(r'\[candidate\] LOO null calibration: folds=(\d+) arms=(\d+) offset_median=('+_NUMBER+r') band_median=('+_NUMBER+r') lam_median=('+_NUMBER+r') defaulted_genes=(\d+)', line)
    if match:
        folds, arms, offset, band, lam, defaulted = map(float, match.groups())
        return {'stage': 'null_calibration', 'folds': int(folds), 'arms': int(arms),
                'offset_median': offset, 'band_median': band, 'lambda_median': lam,
                'defaulted_genes': int(defaulted)}
    match = re.fullmatch(r'\[candidate\] depth shrinkage: callable_entries=(\d+) mean_own_weight=('+_NUMBER+r') entries_pulled=(\d+) \(tau=('+_NUMBER+r'), cap=('+_NUMBER+r')\)', line)
    if match:
        entries, weight, pulled, tau, cap = map(float, match.groups())
        return {'stage': 'shrinkage', 'entries': int(entries), 'mean_own_weight': weight,
                'entries_pulled': int(pulled), 'tau': tau, 'cap': cap}
    match = re.fullmatch(r'\[candidate\] smoothing: callable_entries=(\d+) mean_weight_on_own_value=('+_NUMBER+r') median_callable_neighbors=('+_NUMBER+r') \(half=(\d+), tau=('+_NUMBER+r')\)', line)
    if match:
        entries, weight, neighbors, half, tau = map(float, match.groups())
        return {'stage': 'smoothing', 'entries': int(entries), 'mean_own_weight': weight,
                'median_neighbors': neighbors, 'half_window': int(half), 'tau': tau}
    return None


def mechanism_diagnostics(app, *, record_limit=None):
    """Read a 64KiB log tail, never return its text, and bound scalar records."""
    if record_limit is None:
        record_limit = _MAX_DIAGNOSTICS
    if type(record_limit) is not int or not 1 <= record_limit <= 64:
        raise ValueError('Invalid diagnostic record limit')
    records, reasons = [], {}
    for line in _read_bounded_tail(app.get('job', {}).get('log_path')).splitlines():
        if len(line.encode('utf-8')) > 1024:
            if line.startswith('[bioalgo-diagnostic] '):
                reasons['oversized_line'] = reasons.get('oversized_line', 0) + 1
            continue
        try:
            raw = json.loads(line[len('[bioalgo-diagnostic] '):], object_pairs_hook=_unique_json_keys) if line.startswith('[bioalgo-diagnostic] ') else _legacy_diagnostic(line)
        except (ValueError, TypeError, OverflowError):
            reasons['invalid_json'] = reasons.get('invalid_json', 0) + 1
            continue
        if raw is not None or line.startswith('[bioalgo-diagnostic] '):
            records.append(raw)
    result = _collect_diagnostics(records, record_limit=record_limit)
    for reason, count in reasons.items():
        result['rejection_reasons'][reason] = result['rejection_reasons'].get(reason, 0) + count
    result['rejected_records'] += sum(reasons.values())
    return _finish_diagnostic_collection(result)


def _unique_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def _diagnostic_key(record):
    return record['stage'], record.get('mechanism_id', -1)


def _identity_record(key):
    return {'stage': key[0], **({'mechanism_id': key[1]} if key[1] >= 0 else {})}


def _collect_diagnostics(records, *, record_limit=None):
    if record_limit is None:
        record_limit = _MAX_DIAGNOSTICS
    stages, occurrences, reasons, details = {}, {}, {}, {}
    count_records = []
    # Bound work even for hostile historical JSON, independently of file limits.
    if len(records) > 4096:
        return {'stages': [], 'rejected_records': len(records),
                'rejection_reasons': {'record_limit': len(records)},
                'ambiguous_stages': [], 'ambiguous_records': [], 'ambiguous_record_count': 0}
    for raw in records:
        valid = _validate_diagnostic(raw)
        if valid is None:
            reasons['invalid_schema'] = reasons.get('invalid_schema', 0) + 1
            detail = _diagnostic_count_rejection_detail(raw)
            if detail is not None:
                details[detail] = details.get(detail, 0) + 1
                count_records.append(_count_rejection_record(raw))
            continue
        key = _diagnostic_key(valid)
        occurrences[key] = occurrences.get(key, 0) + 1
        if occurrences[key] == 1:
            stages[key] = valid
        else:
            stages.pop(key, None)
            # The first copy is also rejected when its duplicate is discovered.
            reasons['duplicate_identity'] = reasons.get('duplicate_identity', 0) + (2 if occurrences[key] == 2 else 1)
    excess = max(0, len(stages) - record_limit)
    if excess:
        reasons['record_limit'] = excess
    ambiguous = sorted(k for k, count in occurrences.items() if count > 1)
    return {'stages': [stages[k] for k in sorted(stages)[:record_limit]],
            'rejected_records': sum(reasons.values()), 'rejection_reasons': reasons,
            **({'rejection_details': details} if details else {}),
            **({'count_rejection_records': count_records[:_MAX_DIAGNOSTICS],
                'count_rejection_records_omitted': max(0, len(count_records) - _MAX_DIAGNOSTICS)} if count_records else {}),
            'ambiguous_stages': sorted({k[0] for k in ambiguous}),
            'ambiguous_records': [_identity_record(k) for k in ambiguous[:_MAX_DIAGNOSTICS]],
            'ambiguous_record_count': len(ambiguous)}


def _finish_diagnostic_collection(result):
    result.update(status='observed' if result['stages'] else 'missing', provenance='candidate_self_reported')
    if result.get('ambiguous_stages'):
        result['collection_status'] = 'ambiguous_records_rejected'
    elif result.get('rejected_records'):
        result['collection_status'] = 'records_rejected'
    # Keep successful records compact, including their compatibility shape.
    for field in ('rejection_reasons', 'ambiguous_records', 'ambiguous_record_count'):
        if not result.get(field):
            result.pop(field, None)
    return result


def _bounded_counter(value):
    return value if type(value) is int and 0 <= value <= 1000000 else None


def _sanitize_diagnostic_collection(item):
    stages = item.get('stages', [])
    result = _collect_diagnostics(stages if isinstance(stages, list) else [None])
    previous_count = _bounded_counter(item.get('rejected_records'))
    if previous_count is not None:
        result['rejected_records'] += previous_count
    previous_reasons = item.get('rejection_reasons')
    if isinstance(previous_reasons, dict):
        for reason in sorted(_REJECTION_REASONS):
            count = _bounded_counter(previous_reasons.get(reason))
            if count:
                result['rejection_reasons'][reason] = result['rejection_reasons'].get(reason, 0) + count
    previous_details = item.get('rejection_details')
    if isinstance(previous_details, dict):
        details = dict(result.get('rejection_details', {}))
        for detail in sorted(_COUNT_REJECTION_DETAILS):
            count = _bounded_counter(previous_details.get(detail))
            if count:
                details[detail] = details.get(detail, 0) + count
        if details:
            result['rejection_details'] = details
    previous_records = _sanitize_count_rejection_records(item.get('count_rejection_records'))
    count_records = result.get('count_rejection_records', []) + previous_records
    omitted = (_bounded_counter(item.get('count_rejection_records_omitted')) or 0) + result.get('count_rejection_records_omitted', 0)
    old_records = item.get('count_rejection_records')
    if isinstance(old_records, list):
        omitted += max(0, len(old_records) - _MAX_DIAGNOSTICS)
    if count_records or omitted:
        result['count_rejection_records'] = count_records[:_MAX_DIAGNOSTICS]
        result['count_rejection_records_omitted'] = min(1000000, omitted + max(0, len(count_records) - _MAX_DIAGNOSTICS))
    # Existing historical single-stage ambiguity remains explicit even when no
    # count was captured. Never turn an unknown historical count into zero.
    old_stages = item.get('ambiguous_stages', [])
    if isinstance(old_stages, list):
        result['ambiguous_stages'] = sorted(set(result['ambiguous_stages']) | {
            s for s in old_stages[:1024] if isinstance(s, str) and s in DIAGNOSTIC_FIELDS})
    identities = {_diagnostic_key(r): r for r in result['ambiguous_records']}
    old_records = item.get('ambiguous_records', [])
    if isinstance(old_records, list):
        for record in old_records[:_MAX_DIAGNOSTICS]:
            if (isinstance(record, dict) and set(record) <= {'stage', 'mechanism_id'}
                    and isinstance(record.get('stage'), str) and record['stage'] in DIAGNOSTIC_FIELDS
                    and ('mechanism_id' not in record or type(record['mechanism_id']) is int and 0 <= record['mechanism_id'] <= 31)):
                identities[_diagnostic_key(record)] = dict(record)
    result['ambiguous_records'] = [identities[k] for k in sorted(identities)[:_MAX_DIAGNOSTICS]]
    old_count = _bounded_counter(item.get('ambiguous_record_count'))
    result['ambiguous_record_count'] = max(result['ambiguous_record_count'], old_count or 0, len(identities))
    result['ambiguous_stages'] = sorted(set(result['ambiguous_stages']) | {key[0] for key in identities})
    ambiguous_keys = set(identities)
    for stage in result['ambiguous_stages']:
        if not any(key[0] == stage for key in identities):
            ambiguous_keys.add((stage, -1))
    removed = [r for r in result['stages'] if _diagnostic_key(r) in ambiguous_keys]
    if removed:
        result['stages'] = [r for r in result['stages'] if _diagnostic_key(r) not in ambiguous_keys]
        result['rejected_records'] += len(removed)
        result['rejection_reasons']['duplicate_identity'] = result['rejection_reasons'].get('duplicate_identity', 0) + len(removed)
    if previous_count is None and not result['rejected_records']:
        result.pop('rejected_records')
    return _finish_diagnostic_collection(result)


def _safe_aggregate_diagnostics(items):
    result = []
    if isinstance(items, list):
        for item in items[:100]:
            if not isinstance(item, dict):
                continue
            result.append(_sanitize_diagnostic_collection(item))
    return result or [{'status': 'missing', 'provenance': 'candidate_self_reported', 'stages': []}]


def sanitize_mechanism_diagnostics(record):
    """Recheck schema when historical rows are aggregated; never trust extra keys."""
    return _safe_aggregate_diagnostics([record])[0]


_WGD_MECHANISM_COUNT_FIELDS = ('eligible', 'selected', 'changed', 'entries', 'reference_count', 'genes')


def wgd_mechanism_feedback(evaluation):
    candidate = evaluation.get('candidate_sha256')
    panel = evaluation.get('panel') or {}
    if not isinstance(candidate, str) or not candidate or panel.get('split') != 'development':
        return {'status': 'unavailable'}
    cases = {c['id']: c for c in panel['cases'] if c['stratum'] == 'distributional'}
    if len(cases) != sum(c['stratum'] == 'distributional' for c in panel['cases']):
        return {'status': 'unavailable'}
    rows = {r['case_id']: r for r in evaluation['results'] if r['case_id'] in cases}
    if (set(cases) != set(rows) or len(cases) != evaluation['summary']['metrics']['worlds_planned']
            or len(rows) != sum(r['case_id'] in cases for r in evaluation['results'])):
        return {'status': 'unavailable'}
    by_reference = {}
    for mode in ('supplied', 'inferred'):
        worlds = [case for case in cases.values() if case['reference_mode'] == mode]
        if len(worlds) != evaluation['summary']['by_reference'][mode]['worlds_planned']:
            return {'status': 'unavailable'}
        observed = completed = rejected = 0
        identifiers = defaultdict(lambda: {'worlds_with_record': 0, 'counts': {}})
        for case in worlds:
            row = rows[case['id']]
            app = row.get('application') or {}
            if app.get('status') != 'completed':
                continue
            if (app.get('candidate_sha256') != candidate
                    or app.get('observation_manifest_sha256') != case['observation_sha256']
                    or row['score'].get('reference_mode') != mode):
                return {'status': 'unavailable'}
            completed += 1
            payload = mechanism_diagnostics(app, record_limit=32)
            rejected += payload.get('rejected_records', 0)
            observed += bool(payload.get('stages'))
            for record in payload.get('stages', ()):
                key = (record['stage'], record.get('mechanism_id', -1))
                item = identifiers[key]
                item['worlds_with_record'] += 1
                for field in _WGD_MECHANISM_COUNT_FIELDS:
                    value = record.get(field)
                    if type(value) is int:
                        scope = item['counts'].setdefault(field, {'worlds': 0, 'total': 0, 'nonzero_worlds': 0})
                        scope['worlds'] += 1
                        scope['total'] += value
                        scope['nonzero_worlds'] += value > 0
        by_reference[mode] = {
            'worlds_planned': len(worlds), 'completed_applications': completed,
            'worlds_with_any_record': observed, 'rejected_records': rejected,
            'records': [
                {'stage': stage, 'mechanism_id': mechanism_id, **values}
                for (stage, mechanism_id), values in sorted(identifiers.items())[:64]
            ],
            'omitted_record_identities': max(0, len(identifiers) - 64),
        }
    return {'status': 'observed' if any(x['worlds_with_any_record'] for x in by_reference.values()) else 'unavailable',
            'candidate_sha256': candidate,
            'scope': 'Development only, distributional WGD worlds on frozen observations. '
                     'Counts come from candidate-reported logs and are not correctness, truth or a gate. '
                     'A missing record leaves activity unknown.',
            'by_reference': by_reference}


def _python_exception_metadata(app):
    """Extract only an allowlisted class and candidate-relative line from a tail.

    Candidate output is untrusted, including traceback-shaped text. No message,
    source excerpt, function name, filesystem path or arbitrary identifier is
    returned. A class without a nearby candidate.py frame is not attributable.
    This reports the last attributable exception, not a complete exception chain.
    """
    candidate_line, frame_at, found = None, None, None
    for index, line in enumerate(_read_bounded_tail(app.get('job', {}).get('log_path')).splitlines()):
        if len(line.encode('utf-8')) > 1024:
            continue
        frame = re.fullmatch(r'\s*File "(?:[^"\r\n]*/)?candidate\.py", line ([1-9]\d{0,6})(?:, in [^\r\n]{1,128})?\s*', line)
        if frame:
            candidate_line, frame_at = int(frame[1]), index
            continue
        error = re.match(
            r'^([A-Za-z_][A-Za-z0-9_]{0,63}(?:\.[A-Za-z_][A-Za-z0-9_]{0,63}){0,7})(?::|$)',
            line)
        if error:
            name = error[1]
            safe_class = name if name in _PYTHON_EXCEPTIONS else _QUALIFIED_EXCEPTIONS.get(name)
            # An unknown qualified exception also consumes its frame. Otherwise
            # a later allowed class could be attributed to stale source lines.
            if safe_class is not None or name.rsplit('.', 1)[-1].endswith(('Error', 'Exception')):
                if safe_class is not None and frame_at is not None and 0 < index - frame_at <= 128:
                    found = {'exception_class': safe_class, 'candidate_line': candidate_line,
                             'provenance': 'candidate_writable_python_traceback'}
                candidate_line, frame_at = None, None
    return found


def execution_summary(app):
    """Allowlist resource scalars only; exit137 is not proof of OOM.

    GNU-time capture is candidate-writable and thus an observed resource report,
    not tamper-proof evidence. No patient logs or filenames are returned.
    """
    job = app.get('job', {})
    result = {'status': app.get('status') if app.get('status') in
              ('completed', 'failed', 'rejected_output', 'unresolved', 'timeout') else 'unknown',
              'exit_code': None, 'signal': None, 'elapsed_seconds': None,
              'max_rss_kib': None, 'oom_confirmed': None,
              'resource_provenance': 'GNU_time_candidate_writable_capture'}
    code = job.get('exit_code')
    if isinstance(code, int) and not isinstance(code, bool) and -128 <= code <= 255:
        result['exit_code'] = code
        if -127 <= code < 0:
            result['signal'] = -code
    elapsed = job.get('elapsed_seconds')
    if _finite(elapsed) and 0 <= elapsed <= 1e9:
        result['elapsed_seconds'] = elapsed
    output = job.get('output_dir')
    perf = _read_bounded_tail(Path(output) / 'resource_usage.perf', 8192) if isinstance(output, str) else ''
    rss = re.findall(r'^\s*Maximum resident set size \(kbytes\): (\d{1,13})\s*$', perf, re.MULTILINE)
    signal = re.findall(r'^Command terminated by signal (\d{1,3})\s*$', perf, re.MULTILINE)
    if len(rss) == 1 and int(rss[0]) <= 10**12:
        result['max_rss_kib'] = int(rss[0])
    if len(signal) == 1 and 1 <= int(signal[0]) <= 127:
        result['signal'] = int(signal[0])
    if result['status'] in ('failed', 'rejected_output', 'unresolved', 'timeout') or result['exit_code'] not in (None, 0):
        result['python_exception'] = _python_exception_metadata(app)
    return result



def semantics_feedback(semantics):
    """Preserve input checks and expose already-recorded failed case locations.

    The full private semantics receipt and its inputs/jobs stay on the host.
    Only the existing execution_summary allowlist enters model feedback.
    This view never changes semantic verdicts or starts another execution.
    """
    checks = deepcopy(semantics['checks'])
    failed = {name: execution_summary(case) for name, case in semantics.get('cases', {}).items()
              if case.get('status') != 'completed'}
    if failed:
        checks['execution'] = {**checks.get('execution', {}), 'case_diagnostics': failed,
            'diagnostic_provenance': (
                'Observed execution status/resources and candidate-writable traceback metadata; '
                'exception class/line is a diagnostic hint, not independent proof of the cause. '
                'No exception messages, input values, source excerpts or host paths are included.')}
    return checks


def comparison_initial_files(document, *, max_bytes=240000):
    """Page both independent scopes without losing or splitting complete worlds."""
    if not isinstance(max_bytes, int) or not 1000 <= max_bytes <= 256000:
        raise ValueError('Invalid evidence part limit')
    def encode(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    def fits(value):
        return len(encode(value).encode('utf-8')) <= max_bytes
    text = encode(document)
    if len(text.encode('utf-8')) <= max_bytes:
        return {'comparison.json': text}
    files = {}
    identity = document.get('identity', {})
    def paginate(cases, scope, prefix):
        group, pages = [], []
        def page(items):
            return {'schema_version': document.get('schema_version', 1),
                    'identity': identity, 'scope': scope, 'cases': list(items)}
        def flush():
            name = f'{prefix}{len(pages)+1:03d}.json'
            files[name] = encode(page(group))
            pages.append({'file': name, 'scope': scope, 'case_ids': [c['case_id'] for c in group]})
            group.clear()
        for case in cases:
            if not fits(page([case])):
                raise ValueError('A complete comparison case exceeds worker file limit')
            if group and not fits(page([*group, case])):
                flush()
            group.append(case)
        if group:
            flush()
        return pages
    manifest = {k: v for k, v in document.items() if k not in ('cases', 'reference_free')}
    manifest['case_pages'] = paginate(document.get('cases', []), 'supplied_reference', 'comparison.part-')
    if 'reference_free' in document:
        reference = document['reference_free']
        manifest['reference_free'] = {k: v for k, v in reference.items() if k != 'cases'}
        manifest['reference_free']['case_pages'] = paginate(
            reference.get('cases', []), 'reference_free', 'comparison.reference-free.part-')
    manifest['instructions'] = ('Read/query case_pages and reference_free.case_pages for the independent scope tables. '
        'Pages carry the same controller identity and explicit scope. No evidence was removed.')
    if not fits(manifest):
        raise ValueError('Comparison manifest exceeds worker file limit')
    files['comparison.json'] = encode(manifest)
    return files
