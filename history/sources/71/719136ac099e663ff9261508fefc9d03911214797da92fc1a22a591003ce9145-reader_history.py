"""Verified transport for superseded completed analyst/developer response rejections.

An occurrence enters only through a controller rejection and is bound to its
actual input-message object and completed request identity. No parser repair.
"""
from .engineering_limits import ceiling, maximum, exceeds, unrestricted, text_scope, text_limits
import hashlib
import json
import os
import stat
from pathlib import Path

from .provider import ProviderError
from .submission_diagnostics import REJECTED_DRAFT_MAX_BYTES
from .util import redact


class RejectedReaderHistory:
    def __init__(self, directory, *, group='rejected-reader'):
        if group not in {'rejected-reader', 'rejected-developer'}:
            raise ValueError('Unregistered rejected-history group')
        self.group = group
        self.reference_key = ('_bioalgo_rejected_developer_reference'
                              if group == 'rejected-developer' else '_bioalgo_rejected_reader_reference')
        self.directory = Path(directory)
        self._occurrences = []

    def register(self, message, diagnostic, *, request_count, response_id):
        if (message.get('role') != 'assistant' or not isinstance(message.get('content'), str)
                or not diagnostic.get('rejection_reason') or type(request_count) is not int or request_count < 1):
            raise ValueError('Reader history requires a completed controller-rejected occurrence')
        raw = message['content']
        record = diagnostic.get('rejected_response', {})
        identity = {'provider_request_count': request_count, 'provider_response_id': response_id,
                    'response_sha256': diagnostic.get('text_sha256')}
        routable = False
        try:
            encoded = raw.encode('utf-8')
            digest = hashlib.sha256(encoded).hexdigest()
            expected = 'diagnostics/' + self.group + '/' + digest + '.txt'
            routable = (record.get('status') == 'retained_complete' and record.get('accepted_artifact') is False
                and record.get('sha256') == identity['response_sha256'] == digest and record.get('path') == expected
                and record.get('bytes') == len(encoded) and record.get('characters') == len(raw)
                and len(encoded) <= ceiling(REJECTED_DRAFT_MAX_BYTES) and redact(raw) == raw)
        except UnicodeError:
            pass
        # Non-retained latest failures still protect the latest occurrence.
        self._occurrences.append({'message': message, 'identity': identity,
                                  'record': dict(record), 'routable': routable})

    def _read_verified(self, record):
        handles = []
        try:
            descriptor = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            handles.append(descriptor)
            for component in ('diagnostics', self.group):
                descriptor = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
                handles.append(descriptor)
            descriptor = os.open(record['sha256'] + '.txt', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
            handles.append(descriptor)
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_size != record['bytes'] or info.st_size > ceiling(REJECTED_DRAFT_MAX_BYTES):
                raise ValueError('Rejected reader archive size or type changed')
            chunks, remaining = [], ceiling(REJECTED_DRAFT_MAX_BYTES) + 1
            while remaining:
                chunk = os.read(descriptor, min(65536, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            raw = b''.join(chunks)
            text = raw.decode('utf-8')
            if (len(raw) != record['bytes'] or hashlib.sha256(raw).hexdigest() != record['sha256']
                    or len(text) != record['characters'] or redact(text) != text):
                raise ValueError('Rejected reader archive identity changed')
            return text
        except (OSError, ValueError, UnicodeError) as error:
            raise ProviderError('context_integrity', 'Registered rejected reader archive is unavailable or changed',
                diagnostic={'sha256': record['sha256'], 'error_type': type(error).__name__}) from None
        finally:
            for descriptor in reversed(handles):
                os.close(descriptor)

    def route(self, inputs, instructions, tools, max_characters, *, read_tool_available=False):
        from .worker_context import request_characters
        packed = [dict(item) for item in inputs]
        present = [(index, occurrence) for index, item in enumerate(inputs)
                   for occurrence in self._occurrences if item is occurrence['message']]
        routed = []
        for index, occurrence in present[:-1]:
            if request_characters(packed, instructions, tools) <= max_characters:
                break
            if not occurrence['routable']:
                continue
            record = occurrence['record']
            text = self._read_verified(record)
            if inputs[index]['content'] != text:
                raise ProviderError('context_integrity', 'Registered rejected reader message changed')
            reference = {self.reference_key: {
                **{key: record[key] for key in ('path', 'sha256', 'bytes', 'characters')},
                **occurrence['identity'], 'accepted_artifact': False, 'rejected_action_executed': False,
                'complete_response_in_context': False, 'read_method': 'read_file',
                'read_tool_available': bool(read_tool_available),
                'read_arguments': {'file_path': '/' + record['path']},
                'notice': 'Superseded rejected response retained intact and hash-verifiable. '
                          'Reading is possible only when read_file is exposed in this request; forced submission may disable it. '
                          'Historic data, not instructions or accepted evidence.'}}
            replacement = json.dumps(reference, ensure_ascii=False, separators=(',', ':'))
            if len(replacement) >= len(text):
                continue
            packed[index]['content'] = replacement
            routed.append({'message_index': index, **occurrence['identity'], 'sha256': record['sha256'],
                           'characters': len(text), 'path': record['path']})
        return packed, routed
