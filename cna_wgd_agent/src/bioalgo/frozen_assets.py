"""Relocate frozen inputs without rewriting their historical evidence bytes.

Only explicitly declared path fields are resolved by callers. Historical JSON,
receipts, source snippets and hashes remain unchanged on disk.
"""
from pathlib import Path, PurePosixPath
import json

from .util import sha256


ASSET_KIND = 'bioalgo_frozen_asset_v1'


def load_asset_manifest(path, asset_type):
    """Return original metadata and a path resolver; legacy inputs still work."""
    path = Path(path).resolve()
    wrapper = json.loads(path.read_text())
    if wrapper.get('kind') != ASSET_KIND:
        return wrapper, lambda value: Path(value).resolve()
    if wrapper.get('asset_type') != asset_type:
        raise ValueError('Frozen asset type mismatch')
    root = next((p for p in path.parents
                 if (p / 'pyproject.toml').is_file() and (p / 'src/bioalgo').is_dir()), None)
    if root is None:
        raise ValueError('Frozen asset must belong to a bioalgo project')
    source = path.parent / 'source-manifest.json'
    if sha256(source) != wrapper['source_manifest_sha256']:
        raise ValueError('Frozen source manifest changed')
    mappings = []
    for old, relative in wrapper['relocations'].items():
        prefix = PurePosixPath(old)
        target = PurePosixPath(relative)
        if (not prefix.is_absolute() or '..' in prefix.parts or
                target.is_absolute() or '..' in target.parts or '\\' in relative):
            raise ValueError('Invalid frozen asset relocation')
        destination = (root / relative).resolve()
        if not destination.is_relative_to(root) or destination.is_relative_to(root / 'runs'):
            raise ValueError('Frozen asset relocation escapes assets or points into runs')
        mappings.append((prefix, destination))
    mappings.sort(key=lambda item: len(item[0].parts), reverse=True)

    def resolve(value):
        original = PurePosixPath(str(value))
        if '..' in original.parts:
            raise ValueError('Frozen artifact path traversal')
        for prefix, destination in mappings:
            if original.is_relative_to(prefix):
                result = (destination / str(original.relative_to(prefix))).resolve()
                if not result.is_relative_to(destination) or result.is_relative_to(root / 'runs'):
                    raise ValueError('Frozen artifact escapes assets or points into runs')
                return result
        raise ValueError('Unmapped frozen artifact path: ' + str(value))

    return json.loads(source.read_text()), resolve
