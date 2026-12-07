"""Lossless direct research segments when whole documents cannot share two channels."""
from __future__ import annotations
import hashlib
import json
from .provider import ProviderError

KIND = 'bioalgo_research_segments_v1'
OPEN = '\n<untrusted_complete_research_segments>\n'
CLOSE = '\n</untrusted_complete_research_segments>\n'
NOTE = ('Research documents below may span task and evidence segments. Reassemble each '
        'document by name and Unicode-character start/end offsets; every original character '
        'is included exactly once. Segment boundaries carry no scientific meaning.\n')


def _sha(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _packet(channel, documents, segments):
    return OPEN + json.dumps({'kind': KIND, 'channel': channel, 'documents': documents,
        'segments': segments}, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + CLOSE


def _segments(documents, texts, cut):
    channels = {'task': [], 'evidence': []}
    origin = 0
    for document in documents:
        name = document['name']; text = texts[name]
        split = min(len(text), max(0, cut - origin))
        for channel, start, end in (('task', 0, split), ('evidence', split, len(text))):
            if end > start or (not text and channel == 'evidence'):
                content = text[start:end]
                channels[channel].append({'name': name, 'start': start, 'end': end,
                    'sha256': _sha(content), 'content': content})
        origin += len(text)
    return channels


def segmented_layout(prompt, documents, texts, *, task_limit, evidence_limit, framing):
    """Return two bounded channels, or None when complete contents cannot fit.

    Search the feasible cut interval; its midpoint leaves headroom in both
    channels. JSON escaping and repeated provenance metadata count in bounds.
    """
    total = sum(len(texts[d['name']]) for d in documents)
    def render(cut):
        parts = _segments(documents, texts, cut)
        return (framing + NOTE + _packet('task', documents, parts['task']),
                _packet('evidence', documents, parts['evidence']))
    lo, hi = 0, total
    while lo < hi:
        mid = (lo + hi) // 2
        if len(render(mid)[1]) <= evidence_limit: hi = mid
        else: lo = mid + 1
    minimum = lo
    lo, hi = 0, total
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(prompt) + len(render(mid)[0]) <= task_limit: lo = mid
        else: hi = mid - 1
    maximum = lo
    if minimum > maximum: return None
    tail, evidence = render((minimum + maximum) // 2)
    if len(prompt + tail) > task_limit or len(evidence) > evidence_limit: return None
    return prompt + tail, evidence


def verify_segmented(prompt, evidence, documents, texts, *, framing):
    """Validate canonical envelopes and a gap-free exact partition of each source."""
    def fail():
        raise ProviderError('context_integrity', 'Complete research handoff differs from worker task/evidence segments')
    if not isinstance(prompt, str) or not isinstance(evidence, str): fail()
    segments = []; channels = {}; placement = {}
    for channel, text in (('task', prompt), ('evidence', evidence)):
        if text.count(OPEN) != 1: fail()
        pos = text.index(OPEN)
        try:
            payload, length = json.JSONDecoder().raw_decode(text[pos + len(OPEN):])
        except (ValueError, TypeError): fail()
        end = pos + len(OPEN) + length
        if text[end:end + len(CLOSE)] != CLOSE: fail()
        raw = text[pos:end + len(CLOSE)]
        if channel == 'task':
            if not text[:pos].endswith(framing + NOTE): fail()
        elif pos != 0 or end + len(CLOSE) != len(text): fail()
        if (not isinstance(payload, dict) or set(payload) != {'kind', 'channel', 'documents', 'segments'}
                or payload['kind'] != KIND or payload['channel'] != channel
                or payload['documents'] != documents or not isinstance(payload['segments'], list)):
            fail()
        if _packet(channel, documents, payload['segments']) != raw: fail()
        placement[channel] = []
        for item in payload['segments']:
            if not isinstance(item, dict) or set(item) != {'name', 'start', 'end', 'sha256', 'content'}: fail()
            name = item['name']; start = item['start']; stop = item['end']
            if (not isinstance(name, str) or name not in texts or type(start) is not int or type(stop) is not int
                    or not 0 <= start <= stop <= len(texts[name]) or not isinstance(item['content'], str)
                    or (start == stop and texts[name]) or item['content'] != texts[name][start:stop]
                    or item['sha256'] != _sha(item['content'])):
                fail()
            segments.append({**{key: value for key, value in item.items() if key != 'content'}, 'channel': channel})
            placement[channel].append(name)
        channels[channel] = {'sha256': _sha(raw), 'characters': len(raw)}
    for document in documents:
        parts = sorted((p for p in segments if p['name'] == document['name']), key=lambda p: p['start'])
        if not parts or len(parts) > 2: fail()
        cursor = 0
        for part in parts:
            if part['start'] != cursor: fail()
            cursor = part['end']
        if cursor != len(texts[document['name']]) or (cursor == 0 and len(parts) != 1): fail()
    return placement, {'format': KIND, 'channels': channels, 'segments': segments}
