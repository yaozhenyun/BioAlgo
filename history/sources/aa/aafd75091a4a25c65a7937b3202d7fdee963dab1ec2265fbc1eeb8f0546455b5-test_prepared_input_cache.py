import json
import multiprocessing
import os
from pathlib import Path
import time

import pytest

from bioalgo import prepared_inputs as cache
from bioalgo.util import sha256, stable_hash


def fixture(tmp_path):
    source = tmp_path / 'source.txt'
    source.write_text('source-v1')
    identity = {'kind': 'test-real-inputs', 'files': {str(source): sha256(source)},
                'options': {'full_rows': True, 'maximum_entries': 100}}
    calls = []

    def build(folder):
        calls.append(str(folder))
        folder.mkdir()
        (folder / 'data.bin').write_bytes(b'exact counts axes masks')
        return {'data': str(folder / 'data.bin'), 'reference': 'source-based'}

    def validate(result):
        assert Path(result['data']).read_bytes() == b'exact counts axes masks'
        assert result['reference'] == 'source-based'

    return source, identity, calls, build, validate


def test_two_lanes_and_later_batch_reuse_exact_immutable_result(tmp_path):
    source, identity, calls, build, validate = fixture(tmp_path)
    root = tmp_path / 'cache'
    outputs = [cache.get_or_build(root, identity, tmp_path / lane, build, validate)
               for lane in ['parent', 'denovo', 'next-batch']]
    assert outputs[0] == outputs[1] == outputs[2]
    assert len(calls) == 1
    assert not (Path(outputs[0]['data']).stat().st_mode & 0o222)
    receipts = [json.loads((tmp_path / lane / 'shared-preparation.json').read_text())
                for lane in ['parent', 'denovo', 'next-batch']]
    assert [r['cache_hit'] for r in receipts] == [False, True, True]
    assert len({r['key'] for r in receipts}) == 1


@pytest.mark.parametrize('change', ['source', 'options', 'code', 'library'])
def test_identity_changes_create_new_asset_without_overwriting_old(tmp_path, change):
    source, identity, calls, build, validate = fixture(tmp_path)
    root = tmp_path / 'cache'
    first = cache.get_or_build(root, identity, tmp_path / 'one', build, validate)
    identity = json.loads(json.dumps(identity))
    if change == 'source':
        source.write_text('source-v2')
        identity['files'][str(source)] = sha256(source)
    elif change == 'options':
        identity['options']['maximum_entries'] = 200
    else:
        identity[change] = 'new-version'
    second = cache.get_or_build(root, identity, tmp_path / 'two', build, validate)
    assert len(calls) == 2 and first['data'] != second['data']
    assert Path(first['data']).read_bytes() == Path(second['data']).read_bytes()


def test_corrupted_shared_counts_are_rejected_without_rebuild(tmp_path):
    source, identity, calls, build, validate = fixture(tmp_path)
    root = tmp_path / 'cache'
    result = cache.get_or_build(root, identity, tmp_path / 'one', build, validate)
    p = Path(result['data']);p.chmod(0o644);p.write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='artifact changed'):
        cache.get_or_build(root, identity, tmp_path / 'two', build, validate)
    assert len(calls) == 1


def test_missing_asset_is_rejected(tmp_path):
    source, identity, calls, build, validate = fixture(tmp_path)
    root = tmp_path / 'cache'
    result = cache.get_or_build(root, identity, tmp_path / 'one', build, validate)
    p = Path(result['data']);p.parent.chmod(0o755);p.unlink()
    with pytest.raises(ValueError, match='artifact changed'):
        cache.get_or_build(root, identity, tmp_path / 'two', build, validate)


def test_partial_failed_build_is_preserved_but_never_published(tmp_path):
    source, identity, calls, build, validate = fixture(tmp_path)
    root = tmp_path / 'cache'
    def fail(folder):
        build(folder)
        raise RuntimeError('interrupted conversion')
    with pytest.raises(RuntimeError, match='interrupted'):
        cache.get_or_build(root, identity, tmp_path / 'one', fail, validate)
    assert not list((root / 'index').glob('*.json'))
    old = list((root / 'objects').glob('*/*/build-failure.json'))
    assert len(old) == 1
    cache.get_or_build(root, identity, tmp_path / 'two', build, validate)
    assert old[0].exists() and len(calls) == 2


def test_failed_original_validator_cannot_publish(tmp_path):
    source, identity, calls, build, validate = fixture(tmp_path)
    def reject(result):
        raise ValueError('original exact-count validation failed')
    with pytest.raises(ValueError, match='exact-count'):
        cache.get_or_build(tmp_path / 'cache', identity, tmp_path / 'one', build, reject)
    assert not list((tmp_path / 'cache/index').glob('*.json'))


def test_sources_changed_mid_conversion_cannot_publish(tmp_path):
    source, identity, calls, build, validate = fixture(tmp_path)
    def changed(folder):
        result = build(folder);source.write_text('changed during conversion');return result
    with pytest.raises(ValueError, match='source changed'):
        cache.get_or_build(tmp_path / 'cache', identity, tmp_path / 'one', changed, validate)
    assert not list((tmp_path / 'cache/index').glob('*.json'))


def test_warm_use_still_invokes_original_validator(tmp_path):
    source, identity, calls, build, validate = fixture(tmp_path)
    root = tmp_path / 'cache'
    cache.get_or_build(root, identity, tmp_path / 'one', build, validate)
    def reject(result):
        raise ValueError('original source identity check fails')
    with pytest.raises(ValueError, match='identity check'):
        cache.get_or_build(root, identity, tmp_path / 'two', build, reject)


def test_symlink_cache_or_asset_is_rejected(tmp_path):
    source, identity, calls, build, validate = fixture(tmp_path)
    (tmp_path / 'actual').mkdir();(tmp_path / 'linked').symlink_to(tmp_path / 'actual', target_is_directory=True)
    with pytest.raises(ValueError, match='symlinks'):
        cache.get_or_build(tmp_path / 'linked', identity, tmp_path / 'one', build, validate)
    def link(folder):
        folder.mkdir();(folder / 'data.bin').symlink_to(source)
        return {}
    with pytest.raises(ValueError, match='symlinks'):
        cache.get_or_build(tmp_path / 'cache', identity, tmp_path / 'two', link, lambda _: None)


def test_tampered_index_and_object_escape_are_rejected(tmp_path):
    source, identity, calls, build, validate = fixture(tmp_path)
    root = tmp_path / 'cache'
    cache.get_or_build(root, identity, tmp_path / 'one', build, validate)
    p = next((root / 'index').glob('*.json'));p.chmod(0o644)
    original = json.loads(p.read_text());bad = dict(original);bad['result'] = {}
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='index binding'):
        cache.get_or_build(root, identity, tmp_path / 'two', build, validate)
    bad = dict(original);bad.pop('record_sha256');bad['object'] = str(tmp_path / 'other')
    bad['record_sha256'] = stable_hash(bad);p.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='escapes'):
        cache.get_or_build(root, identity, tmp_path / 'three', build, validate)


def _parallel(root, identity, receipt, marker, queue):
    def build(folder):
        with open(marker, 'a') as stream:stream.write('built\n')
        time.sleep(.3)
        folder.mkdir();(folder / 'same.bin').write_bytes(b'identical')
        return {'file': str(folder / 'same.bin')}
    def validate(result):
        assert Path(result['file']).read_bytes() == b'identical'
    queue.put(cache.get_or_build(Path(root), identity, Path(receipt), build, validate))


def test_concurrent_processes_build_once_and_receive_same_result(tmp_path):
    source, identity, calls, build, validate = fixture(tmp_path)
    ctx = multiprocessing.get_context('fork');queue = ctx.Queue()
    jobs = [ctx.Process(target=_parallel, args=(str(tmp_path / 'cache'), identity,
            str(tmp_path / lane), str(tmp_path / 'builds.txt'), queue))
            for lane in ['parent', 'denovo']]
    for p in jobs:p.start()
    for p in jobs:
        p.join(15)
        if p.is_alive():p.kill();p.join();pytest.fail('cache lock did not finish')
        assert p.exitcode == 0
    assert queue.get(timeout=2) == queue.get(timeout=2)
    assert (tmp_path / 'builds.txt').read_text().splitlines() == ['built']

def _warm_parallel(root, identity, receipt, barrier, queue):
    def validate(result):
        barrier.wait(timeout=6)
        assert Path(result['data']).read_bytes() == b'exact counts axes masks'
    def forbidden(_):
        raise AssertionError('Warm input was rebuilt')
    queue.put(cache.get_or_build(Path(root), identity, Path(receipt), forbidden, validate))


def test_warm_lanes_validate_concurrently(tmp_path):
    source, identity, calls, build, validate = fixture(tmp_path)
    root = tmp_path / 'cache'
    cache.get_or_build(root, identity, tmp_path / 'cold', build, validate)
    ctx = multiprocessing.get_context('fork');queue = ctx.Queue();barrier = ctx.Barrier(2)
    jobs = [ctx.Process(target=_warm_parallel, args=(str(root), identity,
        str(tmp_path / lane), barrier, queue)) for lane in ['parent', 'denovo']]
    for p in jobs:p.start()
    for p in jobs:
        p.join(12)
        if p.is_alive():p.kill();p.join();pytest.fail('Warm validations serialized')
        assert p.exitcode == 0
    assert queue.get(timeout=2) == queue.get(timeout=2)

def test_main_fingerprint_uses_active_image_without_rewriting_source_protocol(tmp_path, monkeypatch):
    from bioalgo import copykat_real_suite, real_execution
    from bioalgo.util import read_json
    protocol = tmp_path / 'protocol.json'
    protocol.write_text(json.dumps({'image': 'retired-image', 'datasets': []}))
    suite_path = tmp_path / 'suite.json';suite_path.write_text('{}')
    monkeypatch.setattr(copykat_real_suite, 'load_real_suite',
        lambda root, source: {'protocol': str(protocol), 'sections': [], 'patients': []})
    captured = []
    def freeze(root, path):
        spec = read_json(path);captured.append(spec)
        return {'files': {str(path): sha256(path)}, 'protocol': spec,
                'evaluator_files': {'reader.py': 'test-source'}}
    monkeypatch.setattr(real_execution, 'freeze_protocol', freeze)
    runtime = cache._runtime_identity();runtime['canonical_code'] = {'reader.py': 'test-source'}
    monkeypatch.setattr(cache, '_runtime_identity', lambda: runtime)
    identity = cache._source_identity('multimodal', tmp_path, suite_path,
        {'image': 'active-immutable-image', 'limits': {'cpu_limit': 2},
         'maximum_entries': 100}, tmp_path / 'cache')
    assert captured[0]['image'] == 'active-immutable-image'
    assert read_json(protocol)['image'] == 'retired-image'
    assert identity['protocol']['image'] == 'active-immutable-image'

def source_fixture(tmp_path, monkeypatch):
    root = tmp_path
    raw = root / 'counts.bin';raw.write_bytes(b'original counts')
    source = root / 'protocol.json';source.write_text(json.dumps({'counts': str(raw)}))
    runtime = {'canonical_code': {'reader.py': 'a'}, 'workflow_code': {},
               'python': 'test', 'libraries': {'array-library': 'v1'}}
    calls = []
    monkeypatch.setattr(cache, '_runtime_identity', lambda: json.loads(json.dumps(runtime)))
    def compute(kind, root, source, options, target):
        calls.append(True)
        data = Path(json.loads(Path(source).read_text())['counts']).resolve()
        if data.read_bytes() == b'invalid source':
            raise ValueError('original source validation rejected')
        time.sleep(.05)
        return {'kind': kind, 'root': str(root), 'source': str(source), 'options': options,
                **json.loads(json.dumps(runtime)), 'protocol': {}, 'suite': None,
                'files': {str(source): sha256(source), str(data): sha256(data)}}
    monkeypatch.setattr(cache, '_compute_source_identity', compute)
    def get(options=None):
        return cache._source_identity('supplemental', root, source, options or {'full': True}, root / 'cache')
    return raw, source, runtime, calls, get


def test_verified_source_scan_reused_only_for_identical_bytes(tmp_path, monkeypatch):
    raw, source, runtime, calls, get = source_fixture(tmp_path, monkeypatch)
    first = get();second = get()
    assert first == second and len(calls) == 1
    raw.write_bytes(b'new valid counts')
    third = get()
    assert third['files'] != first['files'] and len(calls) == 2


def test_source_code_and_settings_changes_require_new_full_verification(tmp_path, monkeypatch):
    raw, source, runtime, calls, get = source_fixture(tmp_path, monkeypatch)
    get()
    runtime['canonical_code']['reader.py'] = 'changed-reader'
    get()
    get({'full': True, 'maximum_entries': 200})
    assert len(calls) == 3


def test_changed_invalid_source_cannot_use_previous_verification(tmp_path, monkeypatch):
    raw, source, runtime, calls, get = source_fixture(tmp_path, monkeypatch)
    get();raw.write_bytes(b'invalid source')
    with pytest.raises(ValueError, match='original source validation'):
        get()
    assert len(calls) == 2


def test_source_symlink_retarget_requires_new_verification(tmp_path, monkeypatch):
    raw, source, runtime, calls, get = source_fixture(tmp_path, monkeypatch)
    alias = tmp_path / 'alias.bin';alias.symlink_to(raw)
    source.write_text(json.dumps({'counts': str(alias)}))
    first = get()
    replacement = tmp_path / 'other.bin';replacement.write_bytes(b'other counts')
    alias.unlink();alias.symlink_to(replacement)
    second = get()
    assert len(calls) == 2 and first['files'] != second['files']


def test_corrupted_source_verification_index_fails_closed(tmp_path, monkeypatch):
    raw, source, runtime, calls, get = source_fixture(tmp_path, monkeypatch)
    get()
    p = next((tmp_path / 'cache/source-index').glob('*.json'));p.chmod(0o644)
    d = json.loads(p.read_text());d['identity']['files'] = {};p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match='source index'):
        get()
    assert len(calls) == 1


def test_concurrent_routes_scan_unchanged_sources_only_once(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    raw, source, runtime, calls, get = source_fixture(tmp_path, monkeypatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: get(), range(2)))
    assert results[0] == results[1] and len(calls) == 1
