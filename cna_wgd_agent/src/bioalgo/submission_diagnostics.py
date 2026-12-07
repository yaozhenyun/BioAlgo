"""Bounded, non-artifact diagnostics for completed model submission failures."""
from .engineering_limits import ceiling, maximum, exceeds, unrestricted, text_scope, text_limits
import hashlib
import json
from pathlib import Path

from .util import redact


REJECTED_DRAFT_MAX_BYTES = 256_000
JSON_STRUCTURE_MAX_CHARACTERS = 256_000
JSON_STRUCTURE_MAX_DEPTH = 128
JSON_STRUCTURE_MAX_OPENINGS = 8


def _json_structure_diagnostic(text: str) -> dict:
    """Describe bounded lexical state; never repair text or infer JSON validity.

    Brackets inside strings (including escaped quotes/backslashes) are ignored.
    Openings are state at the scan boundary, not instructions to append tokens:
    the strict decoder may have rejected a different grammatical error first.
    """
    stack = []
    in_string = escaped = False
    string_start = None
    limit = min(len(text), JSON_STRUCTURE_MAX_CHARACTERS)
    scanned = 0
    status = 'complete' if limit == len(text) else 'character_limit'
    mismatch = None
    closings = {'{': '}', '[': ']'}
    for position in range(limit):
        character = text[position]
        if in_string:
            if escaped:
                escaped = False
            elif character == '\\':
                escaped = True
            elif character == '"':
                in_string = False
                string_start = None
        elif character == '"':
            in_string = True
            string_start = position
        elif character in closings:
            if len(stack) == JSON_STRUCTURE_MAX_DEPTH:
                status = 'depth_limit'
                break
            stack.append((character, position))
        elif character in ('}', ']'):
            expected = closings[stack[-1][0]] if stack else None
            if character != expected:
                mismatch = {'position': position, 'found': character, 'expected': expected}
                status = 'mismatched_closer'
                scanned = position + 1
                break
            stack.pop()
        scanned = position + 1
    result = {
        'scan_status': status,
        'scanned_characters': scanned,
        'open_container_count': len(stack),
        'open_containers': [
            {'opening': opening, 'position': position, 'expected_closing': closings[opening]}
            for opening, position in stack[-JSON_STRUCTURE_MAX_OPENINGS:]],
        'open_containers_omitted': max(0, len(stack) - JSON_STRUCTURE_MAX_OPENINGS),
        'in_string': in_string,
        'escape_pending': escaped,
    }
    if in_string:
        result['string_open_position'] = string_start
    if mismatch is not None:
        result['mismatched_closer'] = mismatch
    return result


def json_action_diagnostic(text: str, expected_tool: str, allowed_arguments) -> dict:
    """Describe completed text without retaining prose, keys, tool names or decoder messages."""
    diagnostic = {
        'text_characters': len(text),
        'text_sha256': hashlib.sha256(text.encode('utf-8', errors='surrogatepass')).hexdigest(),
        'starts_with_markdown_fence': text.lstrip().startswith(('```', '~~~')),
        'ends_with_markdown_fence': text.rstrip().endswith(('```', '~~~')),
    }
    try:
        root = json.loads(text)
    except json.JSONDecodeError as exc:
        # Never expose exc.msg/doc: some decoder messages can contain source text.
        categories = {
            'Expecting value': 'expected_value',
            'Expecting property name enclosed in double quotes': 'expected_property_name',
            "Expecting ':' delimiter": 'expected_colon',
            "Expecting ',' delimiter": 'expected_comma',
            'Extra data': 'extra_data',
            'Unterminated string': 'unterminated_string',
            'Invalid \\escape': 'invalid_escape',
            'Invalid \\uXXXX escape': 'invalid_unicode_escape',
            'Invalid control character': 'invalid_control_character',
        }
        diagnostic.update({
            'parse_outcome': 'json_decode_error',
            'decoder_error': {
                'type': 'JSONDecodeError',
                'category': next((label for prefix, label in categories.items()
                                  if exc.msg.startswith(prefix)), 'other'),
                'line': exc.lineno, 'column': exc.colno, 'position': exc.pos,
            },
            'json_structure': _json_structure_diagnostic(text),
        })
        return diagnostic
    except (TypeError, ValueError, RecursionError) as exc:
        diagnostic.update({'parse_outcome': 'json_decode_error',
                           'decoder_error': {'type': type(exc).__name__, 'category': 'other'}})
        return diagnostic

    def root_type(value):
        if value is None:
            return 'null'
        return {dict: 'object', list: 'array', str: 'string', bool: 'boolean',
                int: 'number', float: 'number'}.get(type(value), 'other')

    def key_labels(value, allowed):
        return sorted({key if key in allowed else 'other' for key in value})

    diagnostic.update({'parse_outcome': 'invalid_action_shape', 'root_type': root_type(root)})
    if isinstance(root, dict):
        diagnostic['root_key_labels'] = key_labels(root, {'tool', 'arguments', 'final'})
        diagnostic['root_key_count'] = len(root)
        if 'tool' in root:
            diagnostic['tool_name'] = expected_tool if root['tool'] == expected_tool else 'other'
        if 'arguments' in root:
            diagnostic['arguments_type'] = root_type(root['arguments'])
            if isinstance(root['arguments'], dict):
                diagnostic['argument_key_labels'] = key_labels(root['arguments'], allowed_arguments)
                diagnostic['argument_key_count'] = len(root['arguments'])
    return diagnostic



def retain_rejected_submission(directory, content, *, group):
    """Retain exact bounded diagnostic bytes, never an accepted or reusable artifact."""
    if group not in {'rejected-research', 'rejected-reader', 'rejected-developer', 'rejected-action'}:
        raise ValueError('Unknown submission diagnostic group')
    try:
        encoded = content.encode('utf-8')
        valid_utf8 = True
    except UnicodeEncodeError:
        encoded = content.encode('utf-8', errors='surrogatepass')
        valid_utf8 = False
    digest = hashlib.sha256(encoded).hexdigest()
    record = {'sha256': digest, 'bytes': len(encoded), 'characters': len(content),
              'maximum_bytes': REJECTED_DRAFT_MAX_BYTES, 'accepted_artifact': False}
    if not valid_utf8:
        return {**record, 'status': 'not_saved_invalid_utf8', 'sha256_encoding': 'utf-8-surrogatepass'}
    if redact(content) != content:
        return {**record, 'status': 'not_saved_sensitive_content'}
    if len(encoded) > ceiling(REJECTED_DRAFT_MAX_BYTES):
        return {**record, 'status': 'not_saved_over_byte_limit'}
    relative = Path('diagnostics') / group / (digest + '.txt')
    path = Path(directory) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('xb') as stream:
            stream.write(encoded)
    except FileExistsError:
        if path.is_symlink() or path.read_bytes() != encoded:
            raise ValueError('Rejected submission diagnostic identity conflict')
    return {**record, 'status': 'retained_complete', 'path': relative.as_posix()}



def schema_error_diagnostic(error, schema):
    """Expose bounded schema locations/types, never submitted values or messages."""
    import re
    known_fields = set()
    def visit(node):
        if isinstance(node, dict):
            properties = node.get('properties')
            if isinstance(properties, dict):
                known_fields.update(properties)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)
    visit(schema)
    errors = error.errors(include_input=False, include_context=False, include_url=False)
    sanitized = []
    for item in errors[:32]:
        path = item.get('loc', ())
        path = path if isinstance(path, (tuple, list)) else ()
        entry = {'loc': [part if type(part) is int or type(part) is str and part in known_fields
                         else '<other>' for part in path[:16]],
                 'type': item.get('type') if isinstance(item.get('type'), str)
                         and re.fullmatch(r'[a-z][a-z0-9_]{0,63}', item['type']) else 'other'}
        if len(path) > 16:
            entry['loc_truncated'] = True
        sanitized.append(entry)
    return {'category': 'submission_schema', 'error_count': len(errors),
            'errors_truncated': len(errors) > 32, 'errors': sanitized}


class PendingIdeaSubmission:
    """One exact completed response, bound to one existing tool invocation."""
    def __init__(self, directory):
        from contextvars import ContextVar
        self.directory = Path(directory)
        self._pending = None
        self._active = ContextVar('idea_submission_call_' + str(id(self)), default=None)

    def clear(self, reason='cleared_without_validation'):
        pending, self._pending = self._pending, None
        if pending is not None:
            pending['reader']['submission_capture']['status'] = reason

    def capture(self, raw_text, *, call_id, tool_name, audit_entry, reader_diagnostic,
                provider_response_id=None):
        self.clear('superseded_without_validation')
        if tool_name != 'submit_ideas' or not isinstance(call_id, str) or not call_id:
            raise ValueError('Pending idea submission requires one identified submit_ideas call')
        if not isinstance(raw_text, str) or not isinstance(reader_diagnostic, dict):
            raise ValueError('Pending idea submission requires completed text and its reader diagnostic')
        try:
            encoded = raw_text.encode('utf-8')
            valid_utf8 = True
        except UnicodeEncodeError:
            encoded = raw_text.encode('utf-8', errors='surrogatepass')
            valid_utf8 = False
        identity = {'tool_call_id': call_id, 'tool_name': tool_name,
            'provider_response_id': provider_response_id, 'response_sha256': hashlib.sha256(encoded).hexdigest(),
            'response_characters': len(raw_text), 'response_bytes': len(encoded)}
        reader_diagnostic['submission_capture'] = {**identity, 'status': 'pending_validation'}
        omission = {'sha256': identity['response_sha256'], 'bytes': len(encoded),
            'characters': len(raw_text), 'maximum_bytes': REJECTED_DRAFT_MAX_BYTES,
            'accepted_artifact': False, 'status': 'not_saved_over_byte_limit'}
        if not valid_utf8:
            omission.update(status='not_saved_invalid_utf8', sha256_encoding='utf-8-surrogatepass')
        self._pending = {'identity': identity, 'raw': raw_text if len(encoded) <= ceiling(REJECTED_DRAFT_MAX_BYTES) else None,
            'omission': omission, 'audit': audit_entry, 'reader': reader_diagnostic}

    def invocation(self, call_id, tool_name):
        from contextlib import contextmanager
        @contextmanager
        def scope():
            token = self._active.set((call_id, tool_name))
            try:
                yield
            finally:
                self._active.reset(token)
                # Unexpected tool errors cannot leave a draft attached to a later call.
                if self._pending is not None and self._pending['identity']['tool_call_id'] == call_id:
                    self.clear('cleared_without_validation')
        return scope()

    def finish(self, validation, audit_entry):
        pending = self._pending
        if pending is None:
            return
        identity = pending['identity']
        if (self._active.get() != (identity['tool_call_id'], identity['tool_name'])
                or pending['audit'] is not audit_entry):
            self.clear('cleared_call_identity_mismatch')
            return
        self._pending = None
        reader = pending['reader']
        validation['submission_identity'] = dict(identity)
        reader['submission_validation_accepted'] = validation['accepted'] is True
        if validation['accepted']:
            reader['submission_capture']['status'] = 'accepted_validation_no_rejected_copy'
            return
        if pending['raw'] is None:
            retained = dict(pending['omission'])
        else:
            try:
                retained = retain_rejected_submission(self.directory, pending['raw'], group='rejected-reader')
            except (OSError, ValueError) as error:
                retained = {**pending['omission'], 'status': 'not_saved_retention_error',
                            'error_type': type(error).__name__}
        validation['rejected_response'] = dict(retained)
        reader['rejected_response'] = dict(retained)
        reader['rejection_reason'] = 'submission_validation'
        reader['submission_capture']['status'] = 'rejected_validation_completed'


def bind_submission_tool(name, function, schema, context=None):
    """Bind call identity around the existing validator; no new tool or validation."""
    from langchain_core.tools import StructuredTool, tool
    if context is None:
        return tool(name, args_schema=schema)(function)

    class BoundSubmissionTool(StructuredTool):
        def run(self, tool_input, *args, **kwargs):
            with context.invocation(kwargs.get('tool_call_id'), self.name):
                return super().run(tool_input, *args, **kwargs)

        async def arun(self, tool_input, *args, **kwargs):
            with context.invocation(kwargs.get('tool_call_id'), self.name):
                return await super().arun(tool_input, *args, **kwargs)

    return BoundSubmissionTool.from_function(function, name=name, args_schema=schema, infer_schema=False)
