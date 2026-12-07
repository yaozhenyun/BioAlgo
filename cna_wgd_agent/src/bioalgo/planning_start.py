"""Compact navigation from already verified planning inputs, without judgments."""
import json


def planning_start_packet(registry, archive, source_index=None, *, max_bytes=16000):
    """Give exact citation examples before the first read consumes a request.

    ``registry`` must be the output of load_evidence_registry. This navigation
    does not replace full facts, certify source semantics, or select a parent.
    """
    if type(max_bytes) is not int or max_bytes < 2000:
        raise ValueError('Planning start budget must be at least 2000 bytes')
    sources = {row['id']: row for row in (source_index or {}).get('parents', [])}
    candidates = []
    for record in archive:
        identifier = record['id']
        entry = registry[identifier]
        source = sources.get(identifier)
        if source is not None and source['code_sha256'] != entry['code_sha256']:
            raise ValueError('Planning start source identity mismatch')
        candidate = {
            'candidate_id': identifier,
            'code_sha256': entry['code_sha256'],
            'correctness': record['correctness'],
            'facts_file': entry['file'],
            'failed_or_unknown_targets': entry['acceptance']['failed_or_unknown_targets'],
            'reference_examples': entry['reference_examples'],
        }
        if source is not None:
            candidate['source_file'] = source['path']
            candidate['source_definitions'] = source['top_level_definitions']
        candidates.append(candidate)
    packet = {
        'source': 'controller_verified_planning_navigation',
        'candidates': candidates,
        'instructions': (
            'These are navigation and exact citation examples, not a chosen experiment. '
            'For the parent you choose, examples use scope selected_parent. For any other '
            'candidate use scope historical while preserving its identity and value. '
            'Pointers are relative to facts_file, not feedback.json. Complete facts are '
            'still available through read_json. Source definitions are syntax locations, '
            'not interpretations of variable meaning or scientific behavior. Read the '
            'actual relevant source before proposing a change. Batch independent reads '
            'when the tool protocol allows it. Do not reread these examples just to copy them.'
        ),
    }
    def encode():
        return json.dumps(packet, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    text = encode()
    if len(text.encode('utf-8')) > max_bytes:
        for candidate in candidates:
            candidate.pop('source_definitions', None)
        packet['source_definitions_location'] = 'parent_sources.json; omitted from this navigation only'
        text = encode()
    if len(text.encode('utf-8')) > max_bytes:
        # Full tables remain immutable files. A large archive must not prevent
        # planning or silently truncate an identity, value, or citation.
        return json.dumps({
            'source': packet['source'],
            'navigation_omitted': 'Archive navigation exceeds the inline budget',
            'read': ['archive.json', 'evidence_catalog.json', 'parent_sources.json'],
            'instructions': 'Read exact citation examples from evidence_catalog.json; all inputs remain available.'
        }, separators=(',', ':'))
    return text
