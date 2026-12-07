"""Offline preflight of measured archived feedback through current role payloads.

No model, candidate execution, scientific gate changes, or historical writes.
The temporary worker references use exactly the current feedback encoder,
comparison builder/sharder, and read_json tool. Recorded scientific results are
inputs for checking payload fidelity, not new benchmark measurements.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from bioalgo.campaign_evidence import (METRICS, comparison_initial_files, paired_comparison,
                                      mechanism_diagnostics, execution_summary)
from bioalgo.campaign_feedback import encode_feedback, decision_summary
from bioalgo.worker_documents import MAX_DOCUMENT_BYTES, MAX_RESULT_BYTES, make_json_read_tool


DEFAULT_RECORDS = ('seed', 'round-001', 'round-003', 'round-004', 'round-005')
FULL_FEEDBACK_CHARS = 220_000


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _decode(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _scalar_evidence(value, location=()):
    """Keep all numeric/bool/null values and list lengths, including controls."""
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            result.update(_scalar_evidence(item, location + (key,)))
    elif isinstance(value, list):
        result[location + ('<list-length>',)] = len(value)
        for index, item in enumerate(value):
            result.update(_scalar_evidence(item, location + (index,)))
    elif value is None or isinstance(value, (int, float, bool)):
        result[location] = value
    return result


def _source_rows(feedback):
    return {(str(seed), row['family'], row['scenario']): row
            for seed, rows in feedback.get('development_by_seed', {}).items() for row in rows}


def _finite_or_none(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _validate_metric_pair(metrics, parent_row, current_row):
    """Compare tool-visible values directly with archived measured rows."""
    checks = 0
    for metric in METRICS:
        for method in ('candidate', 'CopyKAT'):
            pair = metrics[metric][method]
            for side, row in [('parent', parent_row), ('current', current_row)]:
                expected = row['metrics'][method][metric] if row is not None else {
                    'mean': None, 'defined': None, 'planned': None}
                _require(pair[side]['value'] == _finite_or_none(expected['mean']),
                         f'{method}.{metric}.{side}.value changed during payload conversion')
                for count in ('defined', 'planned'):
                    _require(pair[side][count] == expected[count],
                             f'{method}.{metric}.{side}.{count} changed during payload conversion')
                checks += 3
                if row is None:
                    _require(pair[side]['status'] == 'missing',
                             f'{method}.{metric}.{side} invented a measured result')
            parent = pair['parent']['value']
            current = pair['current']['value']
            delta = current - parent if parent is not None and current is not None else None
            _require(pair['delta'] == delta, f'{method}.{metric}.delta differs from measured same-case subtraction')
            checks += 1
    return checks


def _reconstruct_diagnostics(campaign, feedbacks, sources):
    from bioalgo.copykat_campaign_runtime import aggregate_feedback

    reconstructed = deepcopy(feedbacks)
    for record_id, feedback in reconstructed.items():
        if not feedback.get('development_by_seed'):
            continue
        rows_path = campaign / 'stages' / f'{record_id}-development' / 'attempt-000' / 'rows.json'
        sources[rows_path] = _hash(rows_path)
        rows = _decode(rows_path)
        _require(len(rows) == 60, f'{record_id}: archived execution rows are not a full development panel')
        for row in rows:
            app = row.get('application', {})
            job = app.get('job', {})
            for referenced in [job.get('log_path'), str(Path(job['output_dir']) / 'resource_usage.perf')
                               if job.get('output_dir') else None]:
                if not referenced:
                    continue
                source_path = Path(referenced).resolve()
                _require(source_path.is_relative_to(campaign), 'Diagnostic source must stay inside this archived campaign')
                if source_path.is_file():
                    sources[source_path] = _hash(source_path)
            row['mechanism_diagnostics'] = mechanism_diagnostics(app)
            row['execution_summary'] = execution_summary(app)
        feedback['development'] = aggregate_feedback(rows)
        feedback['development_by_seed'] = {
            seed: aggregate_feedback([row for row in rows if str(row['seed']) == seed])
            for seed in feedback['development_by_seed']}
        # The current schema deliberately replaces old raw log excerpts with
        # allowlisted diagnostic/resource scalars. Their former list lengths
        # are not measurement denominators; every original scientific numeric
        # value and measured-case count still must match exactly.
        old_measured = deepcopy(feedbacks[record_id])
        for group in [old_measured['development'], *old_measured['development_by_seed'].values()]:
            for old_row in group:
                old_row.pop('synthetic_execution_logs', None)
        old_scalars = _scalar_evidence(old_measured)
        new_scalars = _scalar_evidence(feedback)
        differences = [location for location, value in old_scalars.items()
                       if location not in new_scalars or new_scalars[location] != value]
        _require(not differences,
                 f'{record_id}: reconstruction changed original measurements or denominators; '
                 f'first locations={differences[:5]}')
    return reconstructed


def check_archived_payloads(campaign: Path, record_ids=DEFAULT_RECORDS, *, reconstruct_diagnostics=False):
    campaign = campaign.resolve(strict=True)
    record_ids = tuple(record_ids)
    _require(record_ids and all(name == 'seed' or name.startswith('round-') and name[6:].isdigit()
                               for name in record_ids), 'Invalid archive record selection')
    sources, records, feedbacks, summaries = {}, {}, {}, []
    for record_id in record_ids:
        archive_path = campaign / 'archive' / f'{record_id}.json'
        feedback_path = campaign / 'seed' / 'feedback.json' if record_id == 'seed' else campaign / f'{record_id}-feedback.json'
        record = _decode(archive_path)
        feedback = _decode(feedback_path)
        sources[archive_path], sources[feedback_path] = _hash(archive_path), _hash(feedback_path)
        _require(record['id'] == record_id, 'Archive filename and controller candidate ID disagree')
        _require(any(item.get('sha256') == sources[feedback_path] and
                     Path(item.get('path', '')).name == feedback_path.name
                     for item in record.get('evidence', [])),
                 f'{record_id}: feedback is not bound by the archived evidence SHA256')
        records[record_id], feedbacks[record_id] = record, feedback

    if reconstruct_diagnostics:
        feedbacks = _reconstruct_diagnostics(campaign, feedbacks, sources)
    # Bind diagnostics to controller identities just as current role feedback
    # does. This is local payload construction, never an edit to archived data.
    for record_id, feedback in feedbacks.items():
        feedback['measurement_identity'] = {
            'source': 'controller', 'candidate_id': record_id,
            'parent_id': records[record_id].get('parent_id'),
            'code_sha256': records[record_id]['code']['sha256']}

    for record_id in record_ids:
        record, feedback = records[record_id], feedbacks[record_id]
        # The seed itself has no experiment parent. Its self-comparison checks
        # the initial payload without inventing a pre-seed algorithm or result.
        parent_id = record.get('parent_id') or record_id
        _require(parent_id in records, f'{record_id}: selected parent is absent from the preflight archive selection')
        parent_record, parent_feedback = records[parent_id], feedbacks[parent_id]
        comparison = paired_comparison(parent_record, parent_feedback, record_id, feedback,
                                       current_code_sha256=record['code']['sha256'])
        feedback['comparison_summary'] = comparison['summary']
        raw_feedback_chars = len(json.dumps(feedback, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
        try:
            full = encode_feedback(feedback, FULL_FEEDBACK_CHARS)
            preview = decision_summary(feedback)
        except ValueError as exc:
            raise ValueError(f'{record_id}: current feedback raw_chars={raw_feedback_chars}; '
                             f'cannot encode complete numeric evidence under current limits: {exc}') from None
        _require(len(preview) <= 14_000, f'{record_id}: decision preview exceeds 14000 characters')
        full_parent = encode_feedback(parent_feedback, FULL_FEEDBACK_CHARS)
        encoded_feedback = json.loads(full)
        original_evidence = _scalar_evidence(feedback)
        encoded_evidence = _scalar_evidence(encoded_feedback)
        _require(all(location in encoded_evidence and encoded_evidence[location] == value
                     for location, value in original_evidence.items()),
                 f'{record_id}: numeric evidence or a list denominator changed in encode_feedback')
        _require(len(full) <= FULL_FEEDBACK_CHARS, f'{record_id}: feedback exceeds the configured full-feedback character budget')
        _require(len(full.encode('utf-8')) <= MAX_DOCUMENT_BYTES, f'{record_id}: feedback exceeds initial-file byte limit')
        files = comparison_initial_files(comparison)
        parent_rows, current_rows = _source_rows(parent_feedback), _source_rows(feedback)
        expected_ids = sorted('/'.join(key) for key in parent_rows.keys() | current_rows.keys())
        _require(len(expected_ids) == len(set(expected_ids)) and len(expected_ids) in (0, 60),
                 f'{record_id}: measured domain must contain 60 unique development cases or be explicitly unmeasured')
        _require(len(parent_rows) in (0, 60) and len(current_rows) in (0, 60),
                 f'{record_id}: measured side contains a partial development domain')
        _require(not parent_rows or not current_rows or set(parent_rows) == set(current_rows),
                 f'{record_id}: measured current development domain differs from its parent')
        _require(comparison['summary']['parent_cases'] == len(parent_rows) and
                 comparison['summary']['current_cases'] == len(current_rows),
                 f'{record_id}: controller case counts differ from measured evidence')
        _require(comparison['summary']['matched_case_worlds'] == len(parent_rows.keys() & current_rows.keys()),
                 f'{record_id}: same-case denominator differs from actual measured worlds')
        _require(comparison['summary']['parent_only_cases'] == len(parent_rows.keys() - current_rows.keys()) and
                 comparison['summary']['current_only_cases'] == len(current_rows.keys() - parent_rows.keys()),
                 f'{record_id}: one-sided measured-case counts changed')
        if not current_rows:
            _require(comparison['summary']['paired_PCC_or_Macro_AUC_cells'] == 0 and
                     comparison['summary']['status'] == 'no_defined_paired_metrics',
                     f'{record_id}: unmeasured candidate was treated as measured')
            _require(all(case['status'] == 'current_not_measured' for case in comparison['cases']),
                     f'{record_id}: unmeasured case lacks an explicit missing-result status')
        _require(comparison['identity']['parent_id'] == parent_id and comparison['identity']['current_id'] == record_id,
                 f'{record_id}: selected parent/current identity changed')
        decoded_files = {name: json.loads(content) for name, content in files.items()}
        case_files = {name: document for name, document in decoded_files.items() if 'cases' in document}
        flattened = [case for document in case_files.values() for case in document['cases']]
        _require(sorted(case['case_id'] for case in flattened) == expected_ids,
                 f'{record_id}: comparison sharding lost or duplicated cases')
        _require({case['case_id']: case for case in flattened} ==
                 {case['case_id']: case for case in comparison['cases']},
                 f'{record_id}: comparison sharding modified a case')
        for name, content in files.items():
            _require(len(content.encode('utf-8')) <= MAX_DOCUMENT_BYTES,
                     f'{record_id}: {name} exceeds initial-file byte limit')
            _require(decoded_files[name]['identity'] == comparison['identity'],
                     f'{record_id}: {name} has a different controller identity')

        initial_files = {'feedback.json': full, 'parent_feedback.json': full_parent, **files}
        indices, page_counts, metric_reads, metric_checks = [], {}, 0, 0
        with TemporaryDirectory(prefix='bioalgo-archived-payload-') as temporary:
            workspace = Path(temporary)
            for name, content in initial_files.items():
                _require(len(content.encode('utf-8')) <= MAX_DOCUMENT_BYTES,
                         f'{record_id}: {name} exceeds the worker contract')
                (workspace / name).write_text(content, encoding='utf-8')
            reader = make_json_read_tool(workspace, initial_files)

            def read(name, **kwargs):
                raw = reader.invoke({'path': name, **kwargs})
                _require(len(raw.encode('utf-8')) <= MAX_RESULT_BYTES, 'Structured read exceeds 16384 bytes')
                result = json.loads(raw)
                _require(result.get('ok') is True, f'{record_id}: structured reference read failed')
                return result

            for name in case_files:
                cursor, page_counts[name] = 0, 0
                while cursor is not None:
                    page = read(name, pointer='/cases', cursor=cursor)
                    page_counts[name] += 1
                    _require(page['returned'] > 0 or page['total'] == 0 and page['complete'],
                             'Case index failed to advance or correctly report an empty collection')
                    for item in page['items']:
                        identity = item.get('identity', item.get('value', {}))
                        _require(all(key in identity for key in ('case_id', 'seed', 'family', 'scenario')),
                                 f'{record_id}: structured case index lost scenario identity')
                        _require(not item.get('identity_truncated_fields'),
                                 f'{record_id}: a real case identity unexpectedly required truncation')
                        indices.append({'file': name, 'pointer': item['pointer'], 'identity': identity})
                    cursor = page['next_cursor']
                _require(page_counts[name] <= 2,
                         f'{record_id}: one case file requires more than two index pages')
            _require(sorted(entry['identity']['case_id'] for entry in indices) == expected_ids,
                     f'{record_id}: structured case index lost or duplicated cases')
            # Verify the final case, plus every seed/family's low-depth case.
            targets = [entry for entry in indices if entry['identity']['case_id'] == (expected_ids[-1] if expected_ids else None)
                       or entry['identity']['scenario'] == 'low_depth']
            low_depth_count = 6 if expected_ids else 0
            _require(sum(entry['identity']['scenario'] == 'low_depth' for entry in targets) == low_depth_count,
                     f'{record_id}: did not locate all six low-depth cases through index pages')
            for entry in targets:
                result = read(entry['file'], pointer=entry['pointer'] + '/metrics')
                metric_reads += 1
                _require(result['complete'] and result['next_cursor'] is None,
                         f'{record_id}: selected case metrics need more than one pointer read')
                measured = {item['key']: item['value'] for item in result['items']}
                identity = entry['identity']
                key = (str(identity['seed']), identity['family'], identity['scenario'])
                metric_checks += _validate_metric_pair(measured, parent_rows.get(key), current_rows.get(key))
            # Read first/middle/last measured PCC directly out of full feedback
            # as well, including values beyond the former 80KB line-reader cap.
            ordered = [(str(seed), index, row) for seed, rows in feedback.get('development_by_seed', {}).items()
                       for index, row in enumerate(rows)]
            for index in ((0, len(ordered) // 2, len(ordered) - 1) if ordered else ()):
                seed, row_index, row = ordered[index]
                selected = read('feedback.json', pointer=f'/development_by_seed/{seed}/{row_index}/metrics/candidate/PCC/mean')
                _require(selected['value'] == row['metrics']['candidate']['PCC']['mean'],
                         f'{record_id}: full-feedback numeric pointer returned a changed value')
        summaries.append({
            'candidate_id': record_id, 'parent_id': parent_id, 'seed_self_comparison': record_id == 'seed',
            'feedback_chars': len(full), 'feedback_bytes': len(full.encode('utf-8')),
            'feedback_unencoded_chars': raw_feedback_chars, 'decision_preview_chars': len(preview),
            'feedback_numeric_or_count_fields_checked': len(original_evidence),
            'comparison_files_bytes': {name: len(content.encode('utf-8')) for name, content in files.items()},
            'parent_cases': len(parent_rows), 'current_cases': len(current_rows),
            'current_measurement_status': 'measured' if current_rows else 'not_measured',
            'matched_case_worlds': comparison['summary']['matched_case_worlds'],
            'case_index_pages_by_file': page_counts, 'case_index_pages_total': sum(page_counts.values()),
            'target_case_metric_reads': metric_reads, 'target_metric_values_and_counts_checked': metric_checks,
            'all_low_depth_cases_located': low_depth_count, 'last_case_id': expected_ids[-1] if expected_ids else None,
        })

    _require(all(_hash(path) == digest for path, digest in sources.items()),
             'Historical feedback or archive changed during the read-only preflight')
    return {'status': 'passed', 'campaign': str(campaign), 'model_requests': 0,
            'candidate_executions': 0, 'historical_files_unchanged': True,
            'feedback_source_mode': 'reconstructed_current_diagnostics' if reconstruct_diagnostics else 'archived_feedback',
            'full_feedback_char_limit': FULL_FEEDBACK_CHARS,
            'initial_file_byte_limit': MAX_DOCUMENT_BYTES,
            'checks': summaries,
            'source_sha256': {str(path.relative_to(campaign)): digest for path, digest in sources.items()},
            'scope': 'Current payload encoding, sharding, identity, counts and numeric access only; no new scientific evaluation.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reconstruct-diagnostics', action='store_true',
                        help='Rebuild current aggregate diagnostics from archived execution rows/logs, without running code')
    args = parser.parse_args()
    _require(not args.output.exists(), 'Fresh output file required; historical output will not be overwritten')
    result = check_archived_payloads(args.campaign, reconstruct_diagnostics=args.reconstruct_diagnostics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
