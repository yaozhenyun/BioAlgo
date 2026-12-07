import json
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, '/opt/bioalgo/cna_wgd_agent/src')
from bioalgo.dual_campaign import lane_configurations
from bioalgo.literature_catalog import LiteratureCatalogError, load_literature_catalog


def test():
    ns = runpy.run_path(str(ROOT / 'studio/engine.py'))
    configure = ns['configured_lanes']
    config = yaml.safe_load((ROOT / 'dual.yaml').read_text())
    previous_config = dict(config)
    parent = previous_config.pop('parent_literature_catalog')
    original = lane_configurations(previous_config)
    checked = {}
    with patch('socket.socket.connect', side_effect=AssertionError('Unexpected network use')):
        for route in ('dual', 'parent', 'denovo'):
            lanes = configure(config, route)
            assert lanes['denovo'] == original['denovo']
            expected = dict(original['parent'])
            if route in ('dual', 'parent'):
                expected['literature_catalog'] = parent['path']
            assert lanes['parent'] == expected
            checked[route] = True
        for route, path in [('parent', parent['path']), ('denovo', config['literature_catalog'])]:
            context, _ = load_literature_catalog(path)
            assert context['identity_verified']
            checked[route + '_catalog'] = [context['source_count'], context['catalog_manifest_sha256']]
        assert configure(previous_config, 'dual') == original
        broken = {**config, 'parent_literature_catalog': {**parent, 'sha256': '0' * 64}}
        try:
            configure(broken, 'dual')
        except ValueError as exc:
            assert 'hash mismatch' in str(exc)
        else:
            raise AssertionError('Changed binding accepted')
        assert configure(broken, 'denovo') == original
        with TemporaryDirectory(dir=ROOT) as temp:
            incomplete = Path(temp) / 'manifest.json'
            incomplete.write_bytes(Path(parent['path']).read_bytes())
            try:
                configure({**config, 'parent_literature_catalog': {**parent, 'path': str(incomplete)}}, 'parent')
            except LiteratureCatalogError:
                pass
            else:
                raise AssertionError('Missing source cards accepted')
    return checked


if __name__ == '__main__':
    print(json.dumps(test(), sort_keys=True))
