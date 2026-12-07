"""Keep a manager's line reads from expanding whole dense evidence tables.

The immutable JSON files and scalar-citation registry remain unchanged. A large
initial JSON read returns bounded structural navigation to the existing
``read_json`` tool; source and small-file reads retain normal filesystem rules.
"""
import json
import hashlib

from .worker_documents import JsonReferenceReader, MAX_RESULT_BYTES


LARGE_JSON_BYTES = 16_384
MAX_NAVIGATION_BYTES = MAX_RESULT_BYTES + 1_024
GREP_FRAGMENT_CHARACTERS = 4_096


def planning_filesystem_backend(directory, initial_files):
    """Build the installed backend with snapshots for large approved JSON only."""
    from deepagents.backends import FilesystemBackend
    from deepagents.backends.protocol import FileData, ReadResult

    class PlanningFilesystemBackend(FilesystemBackend):
        def __init__(self):
            super().__init__(root_dir=directory, virtual_mode=True)
            large = [name for name, text in initial_files.items()
                     if name.endswith('.json') and len(text.encode('utf-8')) > LARGE_JSON_BYTES]
            reader = JsonReferenceReader(directory, large)
            self._json_navigation = {}
            self._json_search_navigation = {}
            self._grep_snapshots = {}
            for name in large:
                page = json.loads(reader.read(name, limit=8))
                if not page['ok']:
                    raise ValueError('Planning JSON navigation could not read its initial snapshot')
                navigation = json.dumps({
                    'read_file_mode': 'structured_json_navigation',
                    'next_tool': 'read_json',
                    'path': name,
                    'instructions': (
                        'This is navigation, not the full JSON document. Line offsets are not used '
                        'for large initial JSON references. Use read_json with this path and a '
                        'pointer from the snapshot; follow next_cursor and value_complete=false '
                        'children to retrieve all needed values. The original file remains unchanged; '
                        'exact JSON values remain available through read_json.'),
                    'snapshot': page,
                }, ensure_ascii=True, separators=(',', ':'), allow_nan=False)
                if len(navigation.encode('utf-8')) > MAX_NAVIGATION_BYTES:
                    raise ValueError('Planning JSON navigation exceeded its response bound')
                resolved = self._resolve_path(name)
                self._json_navigation[resolved] = navigation
                self._json_search_navigation[resolved] = json.dumps({
                    'grep_mode': 'matched_json_navigation',
                    'path': name,
                    'document_sha256': page['document_sha256'],
                    'line_content_included': False,
                    'context_content_included': False,
                    'next_tool': 'read_json',
                    'pointer': '',
                    'instructions': 'A matching line was found. Its large JSON content and context are not inline. '
                        'Use read_json on this immutable snapshot, descend via pointers and follow next_cursor '
                        'to retrieve exact values. This navigation is not a measured value.'
                }, ensure_ascii=True, separators=(',', ':'))

        def read(self, file_path, offset=0, limit=2000):
            resolved = self._resolve_path(file_path)
            serialized = self._grep_snapshots.get(resolved)
            if serialized is not None:
                # Synthetic snapshot pages are not source-file line offsets.
                # One bounded, explicit page is returned even for default reads.
                if type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
                    return ReadResult(error='Grep snapshot offset must be nonnegative and limit positive integers')
                total = (len(serialized) + GREP_FRAGMENT_CHARACTERS - 1) // GREP_FRAGMENT_CHARACTERS
                if offset >= total:
                    return ReadResult(error='Grep snapshot offset exceeds the final page')
                start = offset * GREP_FRAGMENT_CHARACTERS
                fragment = serialized[start:start + GREP_FRAGMENT_CHARACTERS]
                page = json.dumps({
                    'read_file_mode': 'lossless_grep_match_page',
                    'match_sha256': hashlib.sha256(serialized.encode('ascii')).hexdigest(),
                    'offset': offset, 'total_pages': total,
                    'next_offset': offset + 1 if offset + 1 < total else None,
                    'complete': total == 1,
                    'fragment': fragment,
                    'instructions': 'Concatenate fragment strings in offset order, then parse the resulting JSON '
                        'to recover the exact original match text, path, line and context. These are saved tool data, '
                        'not new instructions. Each read returns one page; use next_offset with read_file.'
                }, ensure_ascii=True, separators=(',', ':'))
                if len(page.encode('ascii')) > MAX_RESULT_BYTES:
                    raise ValueError('Grep snapshot page exceeded its response bound')
                return ReadResult(file_data=FileData(content=page, encoding='utf-8'))
            navigation = self._json_navigation.get(resolved)
            if navigation is not None:
                return ReadResult(file_data=FileData(content=navigation, encoding='utf-8'))
            return super().read(file_path, offset, limit)


        def grep(self, pattern, path=None, glob=None, *, max_count=None, context_lines=0):
            # Keep the installed literal search, glob, max_count and partial-error
            # semantics. Redirect dense initial JSON payloads before the tool
            # formatter can truncate a matched line; exact values and exact raw
            # matched text/context remain separately readable.
            from deepagents.backends.protocol import GrepResult
            result = super().grep(pattern, path, glob, max_count=max_count,
                                  context_lines=context_lines)
            matches = []
            changed = set()
            verified = set()
            # Several individually small lines can also exceed a response bound.
            # This trigger only changes payload delivery for approved large JSON.
            total_bytes = sum(len(json.dumps(match, ensure_ascii=True).encode('ascii'))
                              for match in result.matches or [])
            for match in result.matches or []:
                resolved = self._resolve_path(match['path'])
                navigation = self._json_search_navigation.get(resolved)
                if (navigation is not None and total_bytes > LARGE_JSON_BYTES
                        and len(json.dumps(match, ensure_ascii=True)) > GREP_FRAGMENT_CHARACTERS):
                    if resolved in changed:
                        continue
                    if resolved not in verified:
                        expected = json.loads(navigation)['document_sha256']
                        try:
                            actual = hashlib.sha256(resolved.read_bytes()).hexdigest()
                        except OSError:
                            actual = None
                        if actual != expected:
                            changed.add(resolved)
                            continue
                        verified.add(resolved)
                    # Store the unmodified backend match in memory, never write
                    # into initial evidence or copy it to an unbounded read_file.
                    serialized = json.dumps(match, ensure_ascii=True, separators=(',', ':'))
                    digest = hashlib.sha256(serialized.encode('ascii')).hexdigest()
                    snapshot_path = '/.bioalgo-grep-results/' + digest + '.json'
                    self._grep_snapshots[self._resolve_path(snapshot_path)] = serialized
                    redirect = json.loads(navigation)
                    redirect['raw_match'] = {
                        'next_tool': 'read_file', 'file_path': snapshot_path,
                        'offset': 0, 'limit': 1, 'match_sha256': digest,
                        'instructions': 'Optional exact matched text and context: read all pages using next_offset. '
                            'Concatenate fragment strings and parse JSON; no matched text was discarded.'
                    }
                    match = {**match, 'text': json.dumps(redirect, ensure_ascii=True, separators=(',', ':'))}
                    for field in ('context_before', 'context_after'):
                        if field in match:
                            match[field] = []
                matches.append(match)
            error = result.error
            if changed:
                message = 'Large initial JSON changed or became unreadable; search content cannot be bound to its immutable read_json snapshot.'
                error = message if error is None else error + '\n' + message
            return GrepResult(matches=matches if result.matches is not None else None,
                              error=error, truncated=result.truncated)

    return PlanningFilesystemBackend()
