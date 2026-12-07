"""Bounded syntax navigation for the immutable source handed to a developer."""
import ast
import hashlib
import json


def developer_start_packet(source, *, max_bytes=12000):
    """Index source without importing it, choosing edits, or interpreting formulas."""
    if type(max_bytes) is not int or max_bytes < 1500:
        raise ValueError('Developer navigation needs at least 1500 bytes')
    packet = {
        'source': 'controller_initial_candidate_syntax', 'file': 'candidate.py',
        'initial_sha256': hashlib.sha256(source.encode('utf-8')).hexdigest(),
        'line_count': len(source.splitlines()), 'definitions': [],
        'instructions': (
            'These are initial-source syntax locations, not algorithm facts or prescribed edits. '
            'Read experiment.json and the named function ranges plus relevant assignments/call sites. '
            'Batch independent reads; do not rediscover these locations through repeated grep calls. '
            'Once dependencies are understood, implement the approved mechanism in focused edits '
            'and record assumptions in design.md. Read more when needed for correctness; do not '
            'substitute an easier algorithm. After edits, original line numbers may be stale. '
            'Use submit_candidate to validate syntax and finish; only evaluation establishes performance.'
        ),
    }
    try:
        tree = ast.parse(source, filename='candidate.py')
    except SyntaxError as exc:
        packet['syntax_error'] = {'line': exc.lineno, 'column': exc.offset}
    else:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                packet['definitions'].append({'name': node.name, 'kind': type(node).__name__,
                    'line_start': node.lineno, 'line_end': node.end_lineno})
    def encode():
        return json.dumps(packet, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    text = encode()
    if len(text.encode('utf-8')) > max_bytes:
        packet['definitions_count'] = len(packet.pop('definitions'))
        packet['definitions_omitted'] = 'Index exceeds inline budget; read candidate.py directly. No source was truncated.'
        text = encode()
    return text
