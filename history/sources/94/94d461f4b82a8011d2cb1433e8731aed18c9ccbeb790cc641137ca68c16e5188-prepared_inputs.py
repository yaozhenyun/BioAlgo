"""Shared immutable preparation assets; no candidate results or model outputs.

Only source-preserving input preparation is cached. Original constructors and
validators remain authoritative. Every use hashes sources and sealed assets;
two routes serialize the first build through an operating-system file lock.
"""
from pathlib import Path
import fcntl
import importlib.metadata
import json
import os
import platform
import stat
import sys
import tempfile
import time
import uuid

from .util import read_json, write_json, sha256, stable_hash

SCHEMA = 'bioalgo_shared_prepared_inputs_v1'


def _directory(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError('Prepared input cache must be an absolute directory')
    at = Path(path.anchor)
    for part in path.parts[1:]:
        at /= part
        if at.is_symlink():
            raise ValueError('Prepared input cache cannot traverse symlinks')
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not path.is_dir() or path.stat().st_uid != os.getuid():
        raise ValueError('Prepared input cache must be owned by the current user')
    return path


def _regular(path):
    path = Path(path)
    if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('Prepared input artifact must be a regular file')
    return path


def _verify_sources(identity):
    for name, digest in identity['files'].items():
        if sha256(name) != digest:
            raise ValueError('Preparation source changed during cache use: ' + name)


def _inventory(folder):
    result = {}
    for path in sorted(folder.rglob('*')):
        if path.is_symlink():
            raise ValueError('Shared preparation cannot contain symlinks')
        if path.is_file():
            result[path.relative_to(folder).as_posix()] = sha256(path)
        elif not path.is_dir():
            raise ValueError('Unsupported preparation artifact type')
    return result


def _verify_artifacts(folder, expected):
    if not isinstance(expected, dict) or not expected:
        raise ValueError('Shared preparation has no sealed artifacts')
    for relative in expected:
        rel = Path(relative)
        if rel.is_absolute() or '..' in rel.parts or not rel.parts:
            raise ValueError('Unsafe shared preparation artifact path')
    if _inventory(folder) != expected:
        raise ValueError('Shared preparation artifact changed')


def _publish(path, value):
    fd, name = tempfile.mkstemp(prefix='.publish-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), 0o444)
        os.replace(name, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _seal(folder):
    for path in sorted(folder.rglob('*'), reverse=True):
        os.chmod(path, 0o555 if path.is_dir() else 0o444)
    os.chmod(folder, 0o555)


def get_or_build(cache, identity, receipt_folder, build, validate):
    """Return identical prepared data to all callers; failed builds never publish."""
    started = time.monotonic()
    cache = _directory(cache)
    for name in ('locks', 'index', 'objects'):
        _directory(cache / name)
    key = stable_hash({'schema': SCHEMA, 'identity': identity})
    receipt_folder = Path(receipt_folder)
    receipt_folder.mkdir(parents=True, exist_ok=True)
    pointer = cache / 'index' / (key + '.json')
    lock_path = cache / 'locks' / (key + '.lock')
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'r+b') as lock:
        shared = pointer.exists()
        fcntl.flock(lock, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        if shared and not pointer.exists():
            raise ValueError('Shared preparation index disappeared')
        acquired = time.monotonic()
        _verify_sources(identity)
        hit = pointer.exists()
        if hit:
            record = read_json(_regular(pointer))
            digest = record.pop('record_sha256', None)
            if (digest != stable_hash(record) or record.get('schema') != SCHEMA
                    or record.get('key') != key or record.get('identity') != identity):
                raise ValueError('Shared preparation index binding changed')
            folder = Path(record['object'])
            if folder.parent != cache / 'objects' / key or not folder.name.isalnum():
                raise ValueError('Shared preparation object escapes cache key')
            _directory(folder)
            _verify_artifacts(folder, record['artifacts'])
            result = record['result']
            validate(result)
        else:
            _directory(cache / 'objects' / key)
            # Build directly under a unique permanent path: embedded absolute
            # paths and their receipt hashes must never be rewritten on publish.
            folder = cache / 'objects' / key / uuid.uuid4().hex
            folder.mkdir(mode=0o700)
            try:
                result = build(folder / 'prepared')
                validate(result)
                _verify_sources(identity)
                artifacts = _inventory(folder)
                if not artifacts:
                    raise ValueError('Preparation builder produced no artifacts')
                record = {'schema': SCHEMA, 'key': key, 'identity': identity,
                          'object': str(folder), 'artifacts': artifacts,
                          'result': result, 'created_unix': time.time()}
                record['record_sha256'] = stable_hash(record)
                _seal(folder)
                _publish(pointer, record)
            except BaseException as exc:
                # Preserve failed work as evidence, but never publish a hit.
                if folder.stat().st_mode & stat.S_IWUSR:
                    write_json(folder / 'build-failure.json',
                               {'type': type(exc).__name__, 'published': False})
                raise
        _verify_sources(identity)
        receipt = {'schema': SCHEMA, 'key': key, 'cache_hit': hit,
                   'entry': str(pointer), 'entry_sha256': sha256(pointer),
                   'object': str(folder), 'source_files': len(identity['files']),
                   'artifact_files': len(record['artifacts']),
                   'lock_wait_seconds': acquired - started,
                   'elapsed_seconds': time.monotonic() - started,
                   'source_and_artifact_hashes_verified': True,
                   'original_preparation_validator_passed': True,
                   'scope': 'Input preparation only; no candidate, score, or model-output reuse'}
        write_json(receipt_folder / 'shared-preparation.json', receipt)
        return result


def _compute_source_identity(kind, root, source, options, cache):
    """Use existing source-freezing checks and bind the full effective code."""
    from .real_execution import freeze_protocol
    from .paths import resolve_artifact
    root = Path(root).resolve()
    source = resolve_artifact(source, base=root).resolve()
    suite = None
    if kind == 'multimodal':
        from .copykat_real_suite import load_real_suite
        suite = load_real_suite(root, source)
        protocol_path = Path(suite['protocol'])
    else:
        protocol_path = source
    spec = read_json(protocol_path)
    spec['execution_limits'] = options['limits']
    spec['image'] = options['image']
    if kind == 'supplemental':
        spec.update(image=options['image'], timeout_seconds=options['timeout'])
    checks = _directory(Path(cache) / 'checks')
    with tempfile.TemporaryDirectory(prefix='source-', dir=checks) as temp:
        execution = write_json(Path(temp) / 'protocol.json', spec)
        frozen = freeze_protocol(root, execution)
        files = dict(frozen['files'])
        files.pop(str(execution))
    files[str(source)] = sha256(source)
    files[str(protocol_path)] = sha256(protocol_path)
    for case in frozen['protocol']['datasets']:
        observation = Path(case['observation'])
        meta = read_json(observation)
        # Image bytes are an inference input, even when a protocol's source
        # freeze does not list image_path separately.
        if meta.get('image_path'):
            image = resolve_artifact(meta['image_path'], base=observation.parent).resolve()
            files[str(image)] = sha256(image)
    if suite is not None:
        for section in suite['sections']:
            files[section['domain']] = sha256(section['domain'])
        for patient in suite['patients']:
            files[patient['frozen_manifest']] = sha256(patient['frozen_manifest'])
    workflow = {name: module.__bioalgo_workflow_binding__['sha256']
                for name, module in tuple(sys.modules.items())
                if name.startswith('bioalgo.') and hasattr(module, '__bioalgo_workflow_binding__')}
    versions = {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'pandas', 'Pillow')}
    return {'kind': kind, 'root': str(root), 'source': str(source),
            'options': options, 'protocol': frozen['protocol'], 'suite': suite,
            'files': dict(sorted(files.items())),
            'canonical_code': frozen['evaluator_files'], 'workflow_code': workflow,
            'python': platform.python_version(), 'libraries': versions}



def _runtime_identity():
    from . import real_execution
    source = Path(real_execution.__file__).parent
    canonical = {str(p.relative_to(source)): sha256(p) for p in sorted(source.rglob('*.py'))}
    workflow = {name: module.__bioalgo_workflow_binding__['sha256']
                for name, module in tuple(sys.modules.items())
                if name.startswith('bioalgo.') and hasattr(module, '__bioalgo_workflow_binding__')}
    versions = {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'pandas', 'Pillow')}
    return {'canonical_code': canonical, 'workflow_code': workflow,
            'python': platform.python_version(), 'libraries': versions}


def _reference_resolutions(files, root):
    """Bind lexical references too, so replacing a symlink invalidates reuse."""
    from .paths import resolve_artifact
    result = {}
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)
    for name in files:
        path = Path(name)
        if path.suffix != '.json':
            continue
        document = read_json(path)
        for value in strings(document):
            if not value or len(value) > 4096 or '\x00' in value or '://' in value:
                continue
            for base in (path.parent, Path(root)):
                try:
                    lexical = Path(value)
                    if not lexical.is_absolute():
                        lexical = base / lexical
                    if lexical.is_file() or lexical.is_symlink():
                        result[str(lexical.absolute())] = str(lexical.resolve(strict=True))
                    resolved = resolve_artifact(value, base=base)
                    if resolved.is_file():
                        result[str(resolved.absolute())] = str(resolved.resolve(strict=True))
                except (OSError, ValueError):
                    continue
    return dict(sorted(result.items()))


def _source_identity(kind, root, source, options, cache):
    """Reuse a complete source verification only while every bound byte matches."""
    from .paths import resolve_artifact
    root = Path(root).resolve()
    source = resolve_artifact(source, base=root).resolve()
    runtime = _runtime_identity()
    recipe = {'kind': kind, 'root': str(root), 'source': str(source),
              'source_sha256': sha256(source), 'options': options, **runtime}
    folder = _directory(Path(cache) / 'source-index')
    key = stable_hash(recipe)
    pointer = folder / (key + '.json')

    def existing():
        if not pointer.exists():
            return None
        record = read_json(_regular(pointer))
        digest = record.pop('record_sha256', None)
        if (digest != stable_hash(record) or record.get('schema') != 'verified_preparation_sources_v1'
                or record.get('recipe') != recipe):
            raise ValueError('Verified preparation source index changed')
        identity = record['identity']
        if any(identity.get(k) != recipe[k] for k in
               ('kind', 'root', 'source', 'options', 'canonical_code',
                'workflow_code', 'python', 'libraries')):
            raise ValueError('Verified preparation source recipe differs')
        try:
            _verify_sources(identity)
            for name, expected in record['resolutions'].items():
                if str(Path(name).resolve(strict=True)) != expected:
                    return None
        except (OSError, ValueError):
            return None
        return identity

    # Atomic publication and immutable records allow concurrent warm readers.
    ready = existing()
    if ready is not None:
        return ready
    lock = folder / (key + '.lock')
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'r+b') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        ready = existing()
        if ready is not None:
            return ready
        identity = _compute_source_identity(kind, root, source, options, cache)
        if any(identity[k] != runtime[k] for k in runtime):
            raise ValueError('Preparation code changed during source verification')
        resolutions = _reference_resolutions(identity['files'], root)
        _verify_sources(identity)
        record = {'schema': 'verified_preparation_sources_v1', 'recipe': recipe,
                  'identity': identity, 'resolutions': resolutions,
                  'scope': 'Original full source verification reused only for identical files, resolutions, code and settings'}
        record['record_sha256'] = stable_hash(record)
        _publish(pointer, record)
        return identity


def prepare_multimodal_cached(root, suite_path, output, *, cache, image, limits,
                               maximum_entries=80_000_000):
    from .copykat_multimodal_runtime import prepare_multimodal_inputs, validate_prepared_suite
    options = {'image': image, 'limits': limits, 'maximum_entries': maximum_entries}
    identity = _source_identity('multimodal', root, suite_path, options, cache)
    return get_or_build(cache, identity, output,
        lambda target: prepare_multimodal_inputs(root, suite_path, target,
            limits=limits, maximum_entries=maximum_entries),
        lambda result: validate_prepared_suite(root, suite_path, result))


def prepare_supplemental_cached(root, protocol_path, output, *, cache, image,
                                limits, maximum_entries=160_000_000, timeout=1800):
    from .supplemental_real import prepare_supplemental_real, validate_supplemental_real
    options = {'image': image, 'limits': limits, 'maximum_entries': maximum_entries, 'timeout': timeout}
    identity = _source_identity('supplemental', root, protocol_path, options, cache)
    return get_or_build(cache, identity, output,
        lambda target: prepare_supplemental_real(root, protocol_path, target,
            image=image, limits=limits, maximum_entries=maximum_entries, timeout=timeout),
        validate_supplemental_real)
