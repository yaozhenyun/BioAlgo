"""Bounded Responses SSE decoding; only a terminal response is executable output."""
import json
import time
import http.client


class StreamProtocolError(ValueError):
    pass


class StreamDisconnected(StreamProtocolError):
    """Connection ended before a terminal response; no partial tools are executable."""
    pass


class StreamGenerationTimeout(TimeoutError):
    """Local generation deadline, distinct from a blocked socket read."""
    pass



def remember_api_error(stats, error):
    """Retain only fixed public labels, never remote messages or parameters.

    The live API can emit both flattened and nested error events. An error
    event alone is not proof of a terminal response. These labels aid diagnosis
    and prevent automatic retries after an explicit credit/quota rejection.
    """
    if not isinstance(error, dict):
        error = {}
    quota_codes = {'credit_balance_exhausted', 'insufficient_quota'}
    quota_types = {'insufficient_quota'}
    # Public Responses API enum labels only. Arbitrary strings, messages and
    # parameters may contain credentials or user content and are never retained.
    allowed_codes = quota_codes | {
        'server_error', 'rate_limit_exceeded', 'invalid_prompt',
        'data_residency_mismatch', 'bio_policy', 'misalignment_policy_violation',
        'vector_store_timeout', 'invalid_image', 'invalid_image_format',
        'invalid_base64_image', 'invalid_image_url', 'image_too_large',
        'image_too_small', 'image_parse_error', 'image_content_policy_violation',
        'invalid_image_mode', 'image_file_too_large', 'unsupported_image_media_type',
        'empty_image_file', 'failed_to_download_image', 'image_file_not_found',
        'server_is_overloaded',
    }
    allowed_types = quota_types | {
        'server_error', 'rate_limit_error', 'invalid_request_error',
        'authentication_error', 'permission_error', 'not_found_error',
        'unprocessable_entity_error', 'service_unavailable_error',
    }
    code, kind = error.get('code'), error.get('type')
    code = code if isinstance(code, str) and code in allowed_codes else 'other'
    kind = kind if isinstance(kind, str) and kind in allowed_types else 'other'
    previous = stats.get('remote_api_error', {})
    stats['remote_api_error'] = {
        'code': code if code != 'other' else previous.get('code', 'other'),
        'type': kind if kind != 'other' else previous.get('type', 'other'),
        'message_present': isinstance(error.get('message'), str) or previous.get('message_present', False),
        'param_present': error.get('param') is not None or previous.get('param_present', False),
    }
    message = error.get('message')
    if (code in {'bio_policy', 'misalignment_policy_violation', 'image_content_policy_violation'}
            or code == 'invalid_prompt' and isinstance(message, str) and
            'flagged as potentially violating our usage policy' in message.casefold()):
        stats['usage_policy_flag_reported'] = True
    if code in quota_codes or kind in quota_types:
        stats['api_quota_exhausted'] = True

def read_response_stream(response, stats, *, limit=8 * 1024 * 1024, seconds=300, before_read=None,
                         event_limit=8 * 1024 * 1024):
    """Decode SSE incrementally, checking time between bounded read1 chunks.

    before_read receives the remaining generation seconds; the urllib provider
    uses it to tighten the exposed socket timeout and check its role budget.
    This avoids readline's unbounded refill loop for newline-free body data.
    DNS and HTTP chunk framing handled inside urllib remain outside a hard
    deadline guarantee; no timer threads or abandoned reads are created here.
    """
    started = time.monotonic()
    fields = []
    used = 0
    stats.update(stream_events=0, response_bytes=0)

    def check_generation():
        if seconds is None:
            return None
        remaining = seconds - (time.monotonic() - started)
        if remaining <= 0:
            stats['timeout_kind'] = 'generation_deadline'
            raise StreamGenerationTimeout('Bounded stream generation duration exceeded')
        return remaining

    def lines():
        nonlocal used
        pending = b''
        frame_bytes = 0
        while True:
            remaining = check_generation()
            if before_read is not None:
                before_read(remaining)
            try:
                chunk = response.read1(65536 if limit is None else min(65536, limit - used + 1))
            except (http.client.IncompleteRead, ConnectionResetError, http.client.RemoteDisconnected) as exc:
                stats['stream_failure_kind'] = 'connection_ended'
                error_type = (StreamProtocolError if stats.get('event_counts', {}).get('error')
                              else StreamDisconnected)
                raise error_type('Connection ended before terminal response') from exc
            except TimeoutError:
                check_generation()
                raise
            check_generation()
            used += len(chunk)
            stats['response_bytes'] = used
            if limit is not None and used > limit:
                stats['stream_failure_kind'] = 'wire_byte_limit'
                raise StreamProtocolError('Stream exceeds response byte limit')
            if not chunk:
                stats['stream_failure_kind'] = 'connection_ended'
                error_type = (StreamProtocolError if stats.get('event_counts', {}).get('error')
                              else StreamDisconnected)
                raise error_type('Stream ended without a terminal response')
            pending += chunk
            while b'\n' in pending:
                line, pending = pending.split(b'\n', 1)
                frame_bytes += len(line)+1
                if event_limit is not None and frame_bytes > event_limit:
                    stats['stream_failure_kind'] = 'event_byte_limit'
                    raise StreamProtocolError('Stream event exceeds byte limit')
                if not line.strip():
                    frame_bytes = 0
                check_generation()
                yield line + b'\n'
            if event_limit is not None and frame_bytes + len(pending) > event_limit:
                stats['stream_failure_kind'] = 'event_byte_limit'
                raise StreamProtocolError('Stream event exceeds byte limit')

    for line in lines():
        if line.strip():
            if line.startswith(b'data:'):
                fields.append(line[5:].lstrip(b' ').rstrip(b'\r\n'))
            continue
        if not fields:
            continue
        raw = b'\n'.join(fields)
        fields = []
        if raw == b'[DONE]':
            raise StreamProtocolError('Stream sentinel precedes terminal response')
        event = json.loads(raw)
        if not isinstance(event, dict):
            raise StreamProtocolError('Stream event must be an object')
        kind = event.get('type')
        stats['stream_events'] += 1
        stats.setdefault('first_event_seconds', time.monotonic() - started)
        # Never record text, arguments, arbitrary event names, or remote messages.
        known = {'response.created', 'response.in_progress', 'response.completed',
                 'response.failed', 'response.incomplete', 'error', 'response.output_text.delta',
                 'response.reasoning_summary_text.delta', 'response.reasoning_text.delta',
                 'response.function_call_arguments.delta', 'response.output_item.added', 'response.output_item.done'}
        stats['last_event'] = kind if kind in known else 'other'
        counts = stats.setdefault('event_counts', {})
        counts[stats['last_event']] = counts.get(stats['last_event'], 0) + 1
        if kind in {'response.reasoning_summary_text.delta', 'response.reasoning_text.delta',
                    'response.output_text.delta', 'response.function_call_arguments.delta'}:
            delta = event.get('delta')
            if isinstance(delta, str):
                lengths = stats.setdefault('delta_characters', {})
                lengths[kind] = lengths.get(kind, 0) + len(delta)
        if kind in {'response.completed', 'response.failed', 'response.incomplete'}:
            result = event.get('response')
            expected = kind.split('.', 1)[1]
            if not isinstance(result, dict) or result.get('status') != expected:
                # Retain structure only: arbitrary remote strings may contain
                # generated text or credentials and must never enter the ledger.
                def shape(value):
                    if value is None: return 'null'
                    if isinstance(value, bool): return 'boolean'
                    if isinstance(value, str): return 'string'
                    if isinstance(value, list): return 'array'
                    if isinstance(value, dict): return 'object'
                    if isinstance(value, (int, float)): return 'number'
                    return 'other'
                detail = {'expected_status': expected,
                          'response_present': 'response' in event,
                          'response_type': shape(result)}
                if isinstance(result, dict):
                    status = result.get('status')
                    detail.update(status_present='status' in result,
                        status_type=shape(status),
                        observed_status=status if isinstance(status, str) and status in
                            {'queued', 'in_progress', 'completed', 'failed', 'incomplete', 'cancelled'} else 'other',
                        output_present='output' in result, output_type=shape(result.get('output')),
                        output_items=len(result['output']) if isinstance(result.get('output'), list) else None,
                        id_present='id' in result)
                stats['stream_failure_kind'] = 'terminal_envelope'
                stats['terminal_envelope_shape'] = detail
                raise StreamProtocolError('Invalid terminal response envelope')
            stats['terminal_response_status'] = expected
            if expected == 'failed':
                remember_api_error(stats, result.get('error'))
            if expected == 'completed' and counts.get('error'):
                # A contradictory error/success stream must never execute tools.
                stats['stream_failure_kind'] = 'error_before_completed'
                raise StreamProtocolError('Completed response follows a remote stream error')
            return result
        if kind == 'error':
            nested = event.get('error')
            remember_api_error(stats, nested if isinstance(nested, dict) else event)
            # Keep reading within the same clock/socket/wire bounds until the
            # terminal response. EOF/deadline still means unknown completion.
            continue
