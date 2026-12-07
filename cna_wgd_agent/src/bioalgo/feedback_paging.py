"""Lossless worker evidence pages; keep original JSON when it fits."""
from copy import deepcopy
import hashlib
import json
import re


MARKER = '_bioalgo_evidence_page'


def _encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def feedback_initial_files(document, name='feedback.json', *, max_bytes=220000, page_paths=()):
    """Replace oversized subtrees with hash-bound, read-only JSON references.

    Every page is below the existing worker file ceiling. Numbers, empty
    containers, diagnostic strings and ordering are retained without excerpts.
    RFC6901 locations identify source subtrees; array/string pieces identify
    half-open ranges within their immediate split. No scientific decision uses
    this packaging.
    """
    if (name not in {'feedback.json', 'parent_feedback.json', 'parent_summary.json', 'archive.json',
                     'decision_facts.json', 'acceptance_state.json', 'evidence_catalog.json'}
            and (not isinstance(name, str) or not re.fullmatch(r'evidence/[A-Za-z0-9_-]{1,80}\.json', name))):
        raise ValueError('Unsupported feedback reference name')
    if not isinstance(page_paths, (tuple, list)) or any(
            not isinstance(path, (tuple, list)) or not path
            or any(not isinstance(token, str) for token in path) for path in page_paths):
        raise ValueError('Evidence detail paths must be nonempty key sequences')
    if type(max_bytes) is not int or not 2000 <= max_bytes <= 240000:
        raise ValueError('Invalid feedback page limit')

    def check(value):
        if isinstance(value, dict):
            if MARKER in value or any(not isinstance(key, str) for key in value):
                raise ValueError('Reserved evidence marker or nonstring JSON key')
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
    check(document)
    files = {}
    stem = name[:-5]

    def fits(value):
        return len(_encode(value).encode('utf-8')) <= max_bytes

    def page(value, pointer, span=None):
        packed = pack(value, pointer)
        filename = f'{stem}.part-{len(files)+1:05d}.json'
        text = _encode(packed)
        files[filename] = text
        reference = {'kind': 'reference', 'file': filename,
                     'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
                     'original_pointer': pointer}
        if span is not None:
            reference['range_in_split'] = span
        return {MARKER: reference}

    def pack(value, pointer):
        if fits(value):
            return value
        if isinstance(value, dict):
            result = dict(value)
            # Keep small identity and gate fields directly readable.
            for key in sorted(value, key=lambda k: len(_encode(value[k]).encode('utf-8')), reverse=True):
                token = key.replace('~', '~0').replace('/', '~1')
                result[key] = page(value[key], pointer + '/' + token)
                if fits(result):
                    return result
            raise ValueError('Feedback object keys exceed page limit')
        if isinstance(value, list) and len(value) == 1:
            result = [page(value[0], pointer + '/0')]
            if fits(result):
                return result
        if isinstance(value, (list, str)) and len(value) > 1:
            middle = len(value) // 2
            result = {MARKER: {'kind': 'list_parts' if isinstance(value, list) else 'string_parts',
                              'original_pointer': pointer,
                              'parts': [page(value[:middle], pointer, [0, middle]),
                                        page(value[middle:], pointer, [middle, len(value)])]}}
            if fits(result):
                return result
        raise ValueError('Individual feedback scalar or reference exceeds page limit')

    # Page known detail tables first so compact identity, gates and patient
    # summaries remain at their original root paths whenever they fit. This
    # changes transport only; the generic recursive pack is still the fallback.
    prepared = deepcopy(document) if page_paths and not fits(document) else document
    for tokens in page_paths:
        if fits(prepared):
            break
        parent = prepared
        for token in tokens[:-1]:
            if not isinstance(parent, dict) or token not in parent:
                parent = None
                break
            parent = parent[token]
        if isinstance(parent, dict) and tokens[-1] in parent:
            pointer = ''.join('/' + token.replace('~', '~0').replace('/', '~1') for token in tokens)
            parent[tokens[-1]] = page(parent[tokens[-1]], pointer)
    files[name] = _encode(pack(prepared, ''))
    return files


def restore_feedback(files, name='feedback.json'):
    """Offline integrity check for generated pages, not a model write channel."""
    active = set()
    stem = name[:-5]

    def restore(value):
        if isinstance(value, list):
            return [restore(child) for child in value]
        if not isinstance(value, dict):
            return value
        if MARKER not in value:
            return {key: restore(child) for key, child in value.items()}
        if set(value) != {MARKER}:
            raise ValueError('Invalid evidence reference')
        ref = value[MARKER]
        if ref['kind'] == 'reference':
            filename = ref['file']
            if not re.fullmatch(re.escape(stem) + r'\.part-\d{5}\.json', filename) or filename in active:
                raise ValueError('Unsafe or cyclic evidence reference')
            text = files[filename]
            if hashlib.sha256(text.encode('utf-8')).hexdigest() != ref['sha256']:
                raise ValueError('Evidence page hash mismatch')
            active.add(filename)
            result = restore(json.loads(text))
            active.remove(filename)
            return result
        parts = [restore(part) for part in ref['parts']]
        if ref['kind'] == 'list_parts' and all(isinstance(part, list) for part in parts):
            return [item for part in parts for item in part]
        if ref['kind'] == 'string_parts' and all(isinstance(part, str) for part in parts):
            return ''.join(parts)
        raise ValueError('Invalid evidence part kind')

    return restore(json.loads(files[name]))
