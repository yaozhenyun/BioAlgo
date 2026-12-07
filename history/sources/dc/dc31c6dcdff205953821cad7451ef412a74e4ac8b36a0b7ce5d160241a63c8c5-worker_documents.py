"""Bounded, read-only access to the JSON references approved for one worker.

Deep Agents' line reader cannot resume inside a long JSON line.  This reader
instead pages the selected JSON value, preserving numbers and providing child
selectors whenever a value is too large to inline.  It reads only the explicit
initial allowlist, once, before any model tools run; later file writes cannot
change the reference snapshot or grant access to additional files.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
from typing import Iterable

from .execution import safe_path
from .engineering_limits import ceiling, unrestricted


MAX_DOCUMENT_BYTES = 256_000
MAX_RESULT_BYTES = 16_384
MAX_PAGE_ITEMS = 100
MAX_PAGE_CHARACTERS = 8_192
INLINE_VALUE_BYTES = 1_024
MAX_POINTER_BYTES = 1_024
DEFAULT_PAGE_ITEMS = 32
DEFAULT_PAGE_CHARACTERS = 4096
IDENTITY_FIELDS = ('id', 'case_id', 'candidate_id', 'parent_id', 'seed', 'family', 'scenario', 'stage')
MAX_IDENTITY_VALUE_BYTES = 128


def _identity_summary(value: dict) -> dict:
    """Expose only present scalar identity fields, never arbitrary case data.

    Descriptors let a role locate a scenario among many large cases before
    spending requests reading the measurements. String prefixes are explicitly
    marked and their complete original values remain available by JSON pointer.
    Large numbers and nonscalar identities are omitted rather than recast.
    """
    identity, truncated, omitted = {}, [], []
    for key in IDENTITY_FIELDS:
        if key not in value:
            continue
        scalar = value[key]
        if isinstance(scalar, (dict, list)):
            omitted.append(key)
            continue
        if len(_dump(scalar)) > MAX_IDENTITY_VALUE_BYTES:
            if not isinstance(scalar, str):
                omitted.append(key)
                continue
            # Binary search a prefix using the actual escaped output budget.
            low, high = 0, min(len(scalar), MAX_IDENTITY_VALUE_BYTES)
            while low < high:
                middle = (low + high + 1) // 2
                if len(_dump(scalar[:middle])) <= MAX_IDENTITY_VALUE_BYTES:
                    low = middle
                else:
                    high = middle - 1
            scalar = scalar[:low]
            truncated.append(key)
        identity[key] = scalar
    result = {'identity': identity} if identity else {}
    if truncated:
        result['identity_truncated_fields'] = truncated
    if omitted:
        result['identity_omitted_fields'] = omitted
    return result


class DocumentReadError(ValueError):
    """A public, bounded error that contains no document or host file content."""


def _dump(value) -> str:
    # ASCII escaping also handles valid JSON strings with unpaired surrogates.
    # The UTF-8 byte length of a result is consequently its character length.
    return json.dumps(value, ensure_ascii=True, separators=(',', ':'), allow_nan=False)


def _relative_name(value: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 1_024:
        raise DocumentReadError('path must name an approved initial JSON reference')
    # A single leading slash means the same virtual root as Deep Agents.  A
    # drive, UNC name, traversal, backslash, or URI is never a virtual path.
    if value.startswith('//') or '\\' in value or ':' in value or '\x00' in value:
        raise DocumentReadError('path must be a relative virtual JSON path')
    relative = value[1:] if value.startswith('/') else value
    parts = relative.split('/')
    if any(part in {'', '.', '..'} for part in parts) or not relative.endswith('.json'):
        raise DocumentReadError('path must be a relative virtual JSON path')
    return str(PurePosixPath(relative))


def _snapshot_bytes(root: Path, relative: str) -> bytes:
    """Reject escape/symlinks and read a bounded regular file without executing."""
    checked = safe_path(root, relative)
    current = root
    for component in PurePosixPath(relative).parts:
        current = current / component
        if current.is_symlink():
            raise DocumentReadError('initial JSON references cannot be symbolic links')
    if os.open in os.supports_dir_fd and hasattr(os, 'O_NOFOLLOW'):
        # WSL/Linux: no-follow directory descriptors prevent a concurrent swap
        # of a checked path component from opening a symlink target.
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        directory_fd = os.open(root, directory_flags)
        file_fd = None
        try:
            parts = PurePosixPath(relative).parts
            for component in parts[:-1]:
                next_fd = os.open(component, directory_flags, dir_fd=directory_fd)
                os.close(directory_fd)
                directory_fd = next_fd
            file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
            if not stat.S_ISREG(os.fstat(file_fd).st_mode):
                raise DocumentReadError('initial JSON reference must be a regular file')
            with os.fdopen(file_fd, 'rb') as stream:
                file_fd = None
                content = stream.read() if unrestricted() else stream.read(MAX_DOCUMENT_BYTES + 1)
        finally:
            os.close(directory_fd)
            if file_fd is not None:
                os.close(file_fd)
    else:
        # The supported runtime is Linux; retain the same ordinary path checks
        # for portable offline readers without claiming race-free Windows IO.
        if not checked.is_file():
            raise DocumentReadError('initial JSON reference must be a regular file')
        with checked.open('rb') as stream:
            content = stream.read() if unrestricted() else stream.read(MAX_DOCUMENT_BYTES + 1)
    if len(content) > ceiling(MAX_DOCUMENT_BYTES):
        raise DocumentReadError('initial JSON reference exceeds 256000 bytes')
    return content


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DocumentReadError('initial JSON reference contains duplicate object keys')
        result[key] = value
    return result


def _reject_constant(_value):
    raise DocumentReadError('initial JSON reference contains nonfinite numbers')


def _kind(value):
    if isinstance(value, dict):
        return 'object'
    if isinstance(value, list):
        return 'array'
    if isinstance(value, str):
        return 'string'
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'boolean'
    return 'number'


def _pointer_token(key: str) -> str:
    return key.replace('~', '~0').replace('/', '~1')


def _parse_pointer(pointer: str) -> list[str]:
    if not isinstance(pointer, str) or (pointer and not pointer.startswith('/')):
        raise DocumentReadError('pointer must be empty or an RFC6901 JSON pointer')
    if not pointer:
        return []
    tokens = pointer[1:].split('/')
    if any(re.search(r'~(?![01])', token) for token in tokens):
        raise DocumentReadError('pointer contains an invalid RFC6901 escape')
    return [token.replace('~1', '/').replace('~0', '~') for token in tokens]


def _child(value, index: int):
    if type(index) is not int or index < 0:
        raise DocumentReadError('index_path must contain nonnegative integer child indices')
    if not isinstance(value, (dict, list)) or index >= len(value):
        raise DocumentReadError('index_path selects a missing child')
    if isinstance(value, dict):
        key = next(key for offset, key in enumerate(value) if offset == index)
        return value[key], key
    return value[index], str(index)


def _select(document, pointer: str, index_path: list[int] | None):
    if index_path is not None and pointer:
        raise DocumentReadError('use either pointer or index_path, not both')
    current, indices, tokens, last_object_key = document, [], [], None
    if index_path is not None:
        if not isinstance(index_path, list):
            raise DocumentReadError('index_path must be an array of child indices')
        for index in index_path:
            child, key = _child(current, index)
            last_object_key = key if isinstance(current, dict) else None
            current = child
            indices.append(index)
            tokens.append(key)
    else:
        for token in _parse_pointer(pointer):
            if isinstance(current, dict):
                if token not in current:
                    raise DocumentReadError('pointer selects a missing object key')
                index = next(offset for offset, key in enumerate(current) if key == token)
                last_object_key = token
            elif isinstance(current, list):
                if not re.fullmatch(r'0|[1-9][0-9]*', token):
                    raise DocumentReadError('array pointer tokens must be canonical nonnegative indices')
                # Avoid parsing an attacker-sized integer just to reject it.
                if len(token) > len(str(len(current))):
                    raise DocumentReadError('pointer selects a missing array index')
                index = int(token)
                if index >= len(current):
                    raise DocumentReadError('pointer selects a missing array index')
                last_object_key = None
            else:
                raise DocumentReadError('pointer cannot descend into a scalar value')
            current = current[token] if isinstance(current, dict) else current[index]
            indices.append(index)
            tokens.append(token)
    canonical_pointer = ''.join('/' + _pointer_token(token) for token in tokens)
    return current, indices, canonical_pointer, last_object_key


def _visible_pointer(pointer: str):
    return pointer if len(_dump(pointer)) <= MAX_POINTER_BYTES else None


def _entry(value, index: int, key: str | None, parent_pointer: str):
    token = key if key is not None else str(index)
    pointer = parent_pointer + '/' + _pointer_token(token)
    entry = {'index': index, 'pointer': _visible_pointer(pointer), 'type': _kind(value),
             'total': len(value) if isinstance(value, (dict, list, str)) else 1}
    if key is not None:
        entry['key'] = key[:128]
        entry['key_complete'] = len(key) <= 128
    serialized = _dump(value)
    entry['value_complete'] = len(serialized) <= INLINE_VALUE_BYTES
    if entry['value_complete']:
        entry['value'] = value
    elif isinstance(value, dict):
        entry.update(_identity_summary(value))
    return entry


class JsonReferenceReader:
    """Immutable snapshots of an explicit initial JSON allowlist.

    ``read`` returns JSON, never a lossy textual excerpt. ``next_cursor`` pages
    siblings or string characters. Child ``index`` appended to ``index_path``
    selects that child's value even when a huge key makes ``pointer`` null.
    ``key_only`` pages the full key of a selected object member.
    ``complete`` means the response contains the entire selected value, not
    merely all child descriptors. ``page_complete`` means no later siblings or
    string characters remain after this page. Large descendants still require
    their own selection, marked explicitly with ``value_complete=false``.
    """

    def __init__(self, workspace: Path | str, initial_json_files: Iterable[str]):
        root = Path(workspace)
        if root.is_symlink():
            raise DocumentReadError('workspace cannot be a symbolic link')
        root = root.resolve(strict=True)
        self._documents = {}
        for name in initial_json_files:
            relative = _relative_name(name)
            if relative in self._documents:
                raise DocumentReadError('initial JSON reference is listed more than once')
            try:
                content = _snapshot_bytes(root, relative)
                document = json.loads(content, object_pairs_hook=_unique_object,
                                      parse_constant=_reject_constant)
                # JSON float exponents may overflow without parse_constant.
                _dump(document)
            except (OSError, ValueError, RecursionError) as exc:
                if isinstance(exc, DocumentReadError):
                    raise
                raise DocumentReadError('initial JSON reference is not an accessible valid finite JSON file') from None
            self._documents[relative] = (document, hashlib.sha256(content).hexdigest())

    def read(self, path: str, pointer: str = '', cursor: int = 0, limit: int | None = None,
             index_path: list[int] | None = None, key_only: bool = False) -> str:
        try:
            relative = _relative_name(path)
            if relative not in self._documents:
                raise DocumentReadError('path is not in the approved initial JSON allowlist')
            if type(cursor) is not int or cursor < 0 or (limit is not None and (type(limit) is not int or limit < 1)):
                raise DocumentReadError('cursor must be nonnegative and limit must be positive integers')
            if type(key_only) is not bool:
                raise DocumentReadError('key_only must be a boolean')
            document, digest = self._documents[relative]
            value, indices, canonical_pointer, selected_key = _select(document, pointer, index_path)
            if key_only:
                if selected_key is None:
                    raise DocumentReadError('key_only requires selecting a member of an object')
                value = selected_key
            kind = _kind(value)
            if limit is None:
                limit = DEFAULT_PAGE_CHARACTERS if kind == 'string' else DEFAULT_PAGE_ITEMS
            total = len(value) if isinstance(value, (dict, list, str)) else 1
            if cursor > total:
                raise DocumentReadError('cursor exceeds the selected value length')
            result = {'ok': True, 'path': relative, 'document_sha256': digest,
                      'pointer': _visible_pointer(canonical_pointer), 'index_path': indices,
                      'key_only': key_only, 'type': kind, 'cursor': cursor, 'total': total,
                      'returned': 0, 'next_cursor': cursor if cursor < total else None,
                      'page_complete': cursor == total, 'complete': False}
            if kind in {'object', 'array'}:
                result['items'] = []
                end = min(total, cursor + min(limit, MAX_PAGE_ITEMS))
                children = list(value.items()) if kind == 'object' else list(enumerate(value))
                for index in range(cursor, end):
                    key, child = children[index]
                    entry = _entry(child, index, key if kind == 'object' else None, canonical_pointer)
                    result['items'].append(entry)
                    self._finish_page(result, index + 1,
                                      all(item['value_complete'] for item in result['items']))
                    if len(_dump(result)) > MAX_RESULT_BYTES:
                        result['items'].pop()
                        self._finish_page(result, index,
                                          all(item['value_complete'] for item in result['items']))
                        break
                if cursor == total:
                    self._finish_page(result, cursor, True)
                if cursor < total and not result['items']:
                    raise DocumentReadError('selection metadata exceeds the bounded response; use a shorter index_path')
            elif kind == 'string':
                end = min(total, cursor + min(limit, MAX_PAGE_CHARACTERS))
                result['text'] = value[cursor:end]
                self._finish_page(result, end, True)
                # Escapes and unicode can expand a requested character page.
                # Shrinking its end still reports the exact continuation offset.
                while len(_dump(result)) > MAX_RESULT_BYTES and end > cursor:
                    end = cursor + (end - cursor) // 2
                    result['text'] = value[cursor:end]
                    self._finish_page(result, end, True)
                if cursor < total and end == cursor:
                    raise DocumentReadError('selection metadata exceeds the bounded response; use a shorter index_path')
            else:
                if cursor == 0:
                    result['value'] = value
                self._finish_page(result, total, True)
            serialized = _dump(result)
            if len(serialized) > MAX_RESULT_BYTES:
                raise DocumentReadError('selection metadata exceeds the bounded response; use a shorter index_path')
            return serialized
        except (DocumentReadError, RecursionError) as exc:
            message = str(exc) if isinstance(exc, DocumentReadError) else 'JSON selection is nested too deeply'
            return _dump({'ok': False, 'error': message})

    @staticmethod
    def _finish_page(result, end, descendants_complete):
        result['returned'] = end - result['cursor']
        result['next_cursor'] = end if end < result['total'] else None
        result['page_complete'] = end == result['total']
        result['complete'] = result['cursor'] == 0 and result['page_complete'] and descendants_complete


def make_json_read_tool(workspace: Path | str, initial_json_files: Iterable[str]):
    """Bind ``read_json`` to approved initial JSON snapshots for one worker."""
    from langchain_core.tools import tool

    reader = JsonReferenceReader(workspace, initial_json_files)

    @tool
    def read_json(path: str, pointer: str = '', cursor: int = 0, limit: int | None = None,
                  index_path: list[int] | None = None, key_only: bool = False) -> str:
        """Read an approved initial JSON reference without truncating long lines.

        path is a virtual initial-file path, e.g. /feedback.json. pointer is an
        RFC6901 selector, e.g. /cases/0 or /a~1b for key a/b. Objects/arrays page
        by child index (default 32); strings page by character (default 4096).
        Omit limit or use null for these type-specific defaults; an explicit positive
        limit is preserved up to the existing caps (100 items or 8192 characters).
        Every response remains at most 16384 bytes; follow next_cursor until null.
        Large child values have value_complete=false: select their pointer to
        read them. Large objects include only present scalar identity fields
        (id/case_id/candidate_id/parent_id/seed/family/scenario/stage), so a case
        can be located by scenario without opening every case. Truncated or
        omitted identity fields are named explicitly; their original values
        remain readable by pointer. Alternatively append a child index to the response index_path
        and pass that array instead of pointer; this works even for enormous keys.
        key_only=true pages the full key of a selected object member. complete
        means the entire selected value is present, page_complete only that no
        later siblings/characters remain. Numeric values are never rounded or
        silently truncated. Only initial approved snapshots can be read.
        """
        return reader.read(path, pointer, cursor, limit, index_path, key_only)

    return read_json
