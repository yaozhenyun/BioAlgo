"""Lossless, authenticated RAM-only assets for the dedicated API transport.

No model calls, credentials, request bodies or image bytes are persisted here.
"""
import base64
import hashlib
import json
import re
import threading
import time
import uuid

MAX_BODY = 32 * 1024 * 1024
CHUNK = 256 * 1024
STRING = re.compile(rb'"(?:[^"\\]|\\.)*"')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pack(body):
    if len(body) > MAX_BODY:
        raise ValueError('Body limit')
    json.loads(body)
    assets = {}
    refs = []
    def replace(match):
        literal = match.group()
        if not literal.startswith(b'"data:image/'):
            return literal
        token = ('__relay_media_' + uuid.uuid4().hex + '__').encode()
        if token in body:
            raise ValueError('Token collision')
        sha = digest(literal)
        assets[sha] = literal
        refs.append({'token': token.decode(), 'sha256': sha})
        return token
    template = STRING.sub(replace, body)
    envelope = json.dumps({'version': 1, 'template': base64.b64encode(template).decode(),
                           'assets': refs, 'sha256': digest(body), 'size': len(body)},
                          separators=(',', ':')).encode()
    return envelope, assets


def unpack(envelope, getter):
    obj = json.loads(envelope)
    if obj['version'] != 1 or not 0 <= obj['size'] <= MAX_BODY:
        raise ValueError('Invalid envelope')
    body = base64.b64decode(obj['template'], validate=True)
    if len(body) > MAX_BODY or len(obj['assets']) > 256:
        raise ValueError('Envelope limit')
    for ref in obj['assets']:
        token = ref['token'].encode()
        if not re.fullmatch(rb'__relay_media_[0-9a-f]{32}__', token) or body.count(token) != 1:
            raise ValueError('Invalid token')
        value = getter(ref['sha256'])
        if digest(value) != ref['sha256']:
            raise ValueError('Corrupt asset')
        if len(body) - len(token) + len(value) > MAX_BODY:
            raise ValueError('Restored limit')
        body = body.replace(token, value, 1)
    if len(body) != obj['size'] or digest(body) != obj['sha256']:
        raise ValueError('Original body mismatch')
    json.loads(body)
    return body


class AssetCache:
    def __init__(self, limit=256 * 1024 * 1024, ttl=21600):
        self.limit, self.ttl = limit, ttl
        self.items = {}
        self.lock = threading.RLock()

    def _key(self, auth, sha):
        if not auth.startswith('Bearer ') or not re.fullmatch('[0-9a-f]{64}', sha):
            raise ValueError('Invalid asset identity')
        return digest(auth.encode()), sha

    def _prune(self, extra=0, keep=None):
        now = time.monotonic()
        for key in list(self.items):
            if key != keep and now - self.items[key]['time'] > self.ttl:
                del self.items[key]
        while sum(len(x['data']) for x in self.items.values()) + extra > self.limit:
            candidates = [k for k in self.items if k != keep]
            if not candidates:
                raise ValueError('Cache limit')
            del self.items[min(candidates, key=lambda k: self.items[k]['time'])]

    def status(self, auth, sha):
        with self.lock:
            self._prune()
            item = self.items.get(self._key(auth, sha))
            return bool(item and item['complete'])

    def put(self, auth, sha, offset, total, data):
        key = self._key(auth, sha)
        if not 0 < total <= MAX_BODY or not 0 < len(data) <= CHUNK or not 0 <= offset < total or offset + len(data) > total:
            raise ValueError('Invalid chunk bounds')
        with self.lock:
            self._prune(len(data), key)
            item = self.items.get(key)
            if item is None:
                if offset != 0:
                    raise KeyError('Missing upload')
                item = self.items[key] = {'data': bytearray(), 'total': total, 'complete': False, 'time': time.monotonic()}
            if item['total'] != total:
                raise ValueError('Total mismatch')
            if offset < len(item['data']):
                if item['data'][offset:offset + len(data)] != data:
                    raise ValueError('Conflicting chunk')
            elif offset == len(item['data']):
                item['data'].extend(data)
            else:
                raise ValueError('Chunk gap')
            item['time'] = time.monotonic()
            if len(item['data']) == total:
                if digest(item['data']) != sha:
                    del self.items[key]
                    raise ValueError('Asset hash mismatch')
                item['complete'] = True
            return item['complete']

    def get(self, auth, sha):
        with self.lock:
            self._prune()
            item = self.items[self._key(auth, sha)]
            if not item['complete']:
                raise KeyError('Incomplete asset')
            item['time'] = time.monotonic()
            return bytes(item['data'])
