"""Offline log fixtures only: no model, candidate execution or patient arrays."""
import json

import pytest

from bioalgo.campaign_evidence import (
    execution_summary, mechanism_diagnostics, paired_comparison,
    sanitize_mechanism_diagnostics,
)
from bioalgo.campaign_feedback import encode_feedback
from bioalgo.copykat_campaign_runtime import aggregate_feedback


def app_log(tmp_path, text, *, status='failed'):
    path = tmp_path / 'process.log'
    path.write_text(text, encoding='utf-8')
    return {'status': status, 'job': {'log_path': str(path), 'exit_code': 1 if status == 'failed' else 0}}


def protocol(*records):
    return '\n'.join('[bioalgo-diagnostic] ' + json.dumps(r) for r in records)


def row(app, diagnostic):
    return {'seed': 206003, 'family': 'empirical_nb', 'scenario': 'low_depth',
            'application': app, 'mechanism_diagnostics': diagnostic}


def test_two_mechanisms_and_legacy_survive_collection_aggregation_and_pairing(tmp_path):
    records = [
        {'stage': 'intervention', 'mechanism_id': 1, 'selected': 400, 'eligible': 400, 'changed': 0},
        {'stage': 'intervention', 'mechanism_id': 2, 'selected': 397, 'eligible': 400, 'changed': 395},
        {'stage': 'baseline', 'genes': 4560},
    ]
    app = app_log(tmp_path, protocol(*records), status='completed')
    observed = mechanism_diagnostics(app)
    assert len(observed['stages']) == 3
    assert {r.get('mechanism_id') for r in observed['stages'] if r['stage'] == 'intervention'} == {1, 2}
    compact = aggregate_feedback([row(app, observed)])
    assert compact[0]['mechanism_diagnostics'][0]['stages'] == observed['stages']
    feedback = {'development_by_seed': {'206003': compact}}
    paired = paired_comparison({'id': 'seed'}, feedback, 'round-001', feedback)
    assert paired['cases'][0]['mechanism_diagnostics']['current'][0]['stages'] == observed['stages']
    assert sanitize_mechanism_diagnostics(observed) == observed


def test_duplicate_identity_rejects_both_copies_not_other_mechanism(tmp_path):
    records = [{'stage': 'intervention', 'mechanism_id': 1, 'changed': 0},
               {'stage': 'intervention', 'mechanism_id': 2, 'changed': 6},
               {'stage': 'intervention', 'mechanism_id': 1, 'changed': 90}]
    app = app_log(tmp_path, protocol(*records))
    observed = mechanism_diagnostics(app)
    assert observed['stages'] == [records[1]]
    assert observed['rejected_records'] == 2
    assert observed['rejection_reasons'] == {'duplicate_identity': 2}
    assert observed['ambiguous_records'] == [{'stage': 'intervention', 'mechanism_id': 1}]
    assert observed['collection_status'] == 'ambiguous_records_rejected'
    aggregated = aggregate_feedback([row(app, observed)])[0]['mechanism_diagnostics'][0]
    for key, value in observed.items():
        assert aggregated[key] == value
    assert sanitize_mechanism_diagnostics(observed) == observed


def test_legacy_collision_is_visible_after_compaction_and_comparison(tmp_path):
    app = app_log(tmp_path, protocol({'stage': 'intervention', 'changed': 0},
                                     {'stage': 'intervention', 'changed': 28}))
    observed = mechanism_diagnostics(app)
    assert observed['status'] == 'missing'
    assert observed['collection_status'] == 'ambiguous_records_rejected'
    compact = aggregate_feedback([row(app, observed)])
    recovered = json.loads(encode_feedback({'development': compact}, 10000))
    assert recovered['development'][0]['mechanism_diagnostics'][0]['rejection_reasons']['duplicate_identity'] == 2
    historical = sanitize_mechanism_diagnostics({'stages': [], 'rejected_records': 3,
                                                'ambiguous_stages': ['intervention']})
    assert historical['rejected_records'] == 3
    assert historical['ambiguous_stages'] == ['intervention']
    assert historical['collection_status'] == 'ambiguous_records_rejected'
    # No guessed count for an older artifact that never recorded one.
    assert 'rejected_records' not in sanitize_mechanism_diagnostics({'stages': []})


@pytest.mark.parametrize('update', [
    {'mechanism_id': -1}, {'mechanism_id': 32}, {'mechanism_id': True},
    {'mechanism_id': 1.0}, {'mechanism_id': 'PRIVATE_PATIENT'},
    {'mechanism_id': [1]}, {'changed': float('inf')}, {'changed': float('nan')},
    {'changed': 10**400}, {'changed': -1}, {'stage': 'PRIVATE_PATIENT'},
    {'label': 'sk-' + 'fake-sensitive-api-key'}, {'mean_absolute_change': {'patient': 1}},
])
def test_malicious_nonfinite_and_invalid_ids_rejected_without_payload(tmp_path, update):
    record = {'stage': 'intervention', 'mechanism_id': 1, 'changed': 0, **update}
    observed = mechanism_diagnostics(app_log(tmp_path, protocol(record)))
    assert not observed['stages']
    assert observed['rejected_records'] == 1
    assert observed['rejection_reasons'] == {'invalid_schema': 1}
    assert observed['collection_status'] == 'records_rejected'
    safe = json.dumps(sanitize_mechanism_diagnostics(observed), allow_nan=False)
    for secret in ('PRIVATE_PATIENT', 'sk-fake', 'patient', 'Infinity', 'NaN'):
        assert secret not in safe


def test_limits_duplicate_json_keys_and_empty_measurements(tmp_path):
    text = protocol({'stage': 'intervention', 'mechanism_id': 1})
    text += '\n[bioalgo-diagnostic] {"stage":"intervention","changed":1,"changed":2}'
    text += '\n[bioalgo-diagnostic] {"stage":"intervention","label":"' + 'PRIVATE' * 180 + '"}'
    text += '\n' + protocol(*({'stage': 'intervention', 'mechanism_id': i, 'changed': i} for i in range(20)))
    observed = mechanism_diagnostics(app_log(tmp_path, text))
    assert len(observed['stages']) == 16
    assert observed['rejection_reasons'] == {'invalid_schema': 1, 'record_limit': 4, 'invalid_json': 1, 'oversized_line': 1}
    assert observed['rejected_records'] == 7
    assert len(json.dumps(observed)) < 2200
    assert 'PRIVATE' not in json.dumps(observed)


def test_untrusted_historical_metadata_is_filtered_and_conflicts_stay_rejected():
    raw = {'stages': [{'stage': 'intervention', 'mechanism_id': 2, 'changed': 5}],
           'rejected_records': 'PRIVATE_PATIENT',
           'rejection_reasons': {'PRIVATE_PATIENT': 5, 'invalid_schema': float('inf')},
           'ambiguous_stages': ['PRIVATE_PATIENT', 'intervention'],
           'ambiguous_records': [{'stage': 'intervention', 'mechanism_id': 2},
                                 {'stage': 'baseline', 'patient': 'sk-fake'}],
           'ambiguous_record_count': 10**50, 'raw_log': 'PRIVATE_PATIENT'}
    safe = sanitize_mechanism_diagnostics(raw)
    assert safe['stages'] == []
    assert safe['rejection_reasons'] == {'duplicate_identity': 1}
    assert safe['ambiguous_records'] == [{'stage': 'intervention', 'mechanism_id': 2}]
    assert 'PRIVATE' not in json.dumps(safe) and 'sk-fake' not in json.dumps(safe)
    assert sanitize_mechanism_diagnostics(safe) == safe


def test_large_historical_collections_cannot_hide_late_conflicting_records():
    first = {'stage': 'intervention', 'mechanism_id': 1, 'changed': 5}
    raw = {'stages': [first] + [None] * 4096 + [dict(first, changed=8)]}
    safe = sanitize_mechanism_diagnostics(raw)
    assert safe['stages'] == []
    assert safe['rejection_reasons'] == {'record_limit': 4098}
    assert len(json.dumps(safe)) < 300


def test_r1_syntax_error_class_and_candidate_line_reach_aggregate_without_message(tmp_path):
    secret = 'PRIVATE_PATIENT sk-' + 'fake-sensitive-api-key [1,2,3]'
    app = app_log(tmp_path, '  File "/work/candidate.py", line 2054\n'
                  '    return _abstain_and_fail("' + secret + '")\n'
                  'SyntaxError: \'return\' outside function ' + secret + '\n')
    summary = execution_summary(app)
    expected = {'exception_class': 'SyntaxError', 'candidate_line': 2054,
                'provenance': 'candidate_writable_python_traceback'}
    assert summary['python_exception'] == expected
    feedback = aggregate_feedback([row(app, mechanism_diagnostics(app))])
    assert feedback[0]['execution_summaries'][0]['python_exception'] == expected
    encoded = encode_feedback({'development': feedback}, 10000)
    for unsafe in ('PRIVATE_PATIENT', 'sk-fake', '[1,2,3]', '/work/', 'outside function', '_abstain_and_fail'):
        assert unsafe not in encoded
    assert feedback[0]['metrics']['candidate']['PCC'] == {'mean': None, 'defined': 0, 'planned': 1}


def test_runtime_exception_candidate_line_survives_library_frames_without_functions(tmp_path):
    text = ('Traceback (most recent call last):\n'
            '  File "/work/candidate.py", line 817, in PRIVATE_PATIENT\n'
            '    sk_fake_sensitive_api_key\n'
            '  File "/library/PRIVATE_PATIENT.py", line 44, in SECRET\n'
            'ValueError: PRIVATE_PATIENT [1,2,3]\n')
    result = execution_summary(app_log(tmp_path, text))['python_exception']
    assert result['candidate_line'] == 817 and result['exception_class'] == 'ValueError'
    assert 'PRIVATE' not in json.dumps(result) and 'SECRET' not in json.dumps(result)


@pytest.mark.parametrize('text', [
    'ValueError: PRIVATE_PATIENT',
    '  File "/work/patient.py", line 2054\nSyntaxError: PRIVATE_PATIENT',
    '  File "/work/candidate.py", line 0\nSyntaxError: PRIVATE_PATIENT',
    '  File "/work/candidate.py", line 99999999\nSyntaxError: PRIVATE_PATIENT',
    '  File "/work/candidate.py", line 20\nPatientException: sk-fake',
    '  File "/work/candidate.py", line 20\nPatientException: sk-fake\nValueError: private',
    '  File "/work/candidate.py", line 20\n' + 'x\n' * 129 + 'ValueError: sk-fake',
])
def test_unknown_unattributable_exception_is_not_invented(tmp_path, text):
    summary = execution_summary(app_log(tmp_path, text))
    assert summary['python_exception'] is None
    assert 'PRIVATE' not in json.dumps(summary) and 'sk-fake' not in json.dumps(summary)


def test_completed_job_does_not_report_caught_or_fake_exception(tmp_path):
    app = app_log(tmp_path, '  File "/work/candidate.py", line 20\nValueError: private', status='completed')
    assert 'python_exception' not in execution_summary(app)


def test_exception_chain_uses_last_attributable_class_and_no_stale_frame(tmp_path):
    text = ('  File "/work/candidate.py", line 17\nValueError: PRIVATE\n'
            '  File "/work/other.py", line 88\nRuntimeError: SECRET\n'
            '  File "/work/candidate.py", line 23\nTypeError: sk-fake\n')
    result = execution_summary(app_log(tmp_path, text))['python_exception']
    assert result['exception_class'] == 'TypeError' and result['candidate_line'] == 23


def test_oversized_perf_integer_cannot_break_safe_exception_feedback(tmp_path):
    app = app_log(tmp_path, '  File "/work/candidate.py", line 2054\nSyntaxError: secret')
    app['job']['output_dir'] = str(tmp_path)
    (tmp_path / 'resource_usage.perf').write_text('Maximum resident set size (kbytes): ' + '9' * 5000)
    summary = execution_summary(app)
    assert summary['max_rss_kib'] is None
    assert summary['python_exception']['candidate_line'] == 2054
