import json
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, '/opt/bioalgo/cna_wgd_agent/src')

class PreflightCaptured(Exception):
    pass


def test():
    launch = runpy.run_path(str(HERE / 'studio/engine.py'))['launch']
    original_write = launch.__globals__['write']
    config = yaml.safe_load((HERE / 'dual.yaml').read_text())
    captured = {}
    for route in ('dual', 'parent', 'denovo'):
        with TemporaryDirectory(dir=HERE) as work:
            folder = Path(work)
            def capture(path, record):
                if path.name == 'desired.json':
                    raise PreflightCaptured
                original_write(path, record)

            controls = {
                'BASE_CONFIG': HERE / 'dual.yaml',
                'folder_for': lambda invocation: folder,
                'protocol': lambda: {'initial_desired': lambda *args: {}},
                'credentials': lambda model: {'api_profile': 'fixture', 'model': 'fixture', 'base_url': 'dummy'},
                'locks': lambda: [],
                'external_active': lambda: False,
                'write': capture,
            }
            row = {'invocation_id': 'isolated', 'model_config': {}, 'route': route, 'max_rounds': 1}
            with patch.dict(launch.__globals__, controls), patch('socket.socket.connect', side_effect=AssertionError('unexpected network')), patch('subprocess.Popen', side_effect=AssertionError('unexpected spawn')):
                try:
                    launch(row, {'request_id': 'isolated'})
                except PreflightCaptured:
                    pass
                else:
                    raise AssertionError('Startup did not reach the lane configuration boundary')
            wanted = {'parent', 'denovo'} if route == 'dual' else {route}
            actual = {p.stem for p in folder.glob('*.json') if p.stem != 'launch-claim'}
            assert actual == wanted
            for lane in sorted(wanted):
                data = json.loads((folder / (lane + '.json')).read_text())
                expected = config['literature_catalog'] if lane == 'denovo' else config['parent_literature_catalog']['path']
                assert data['literature_catalog'] == expected and data['max_rounds'] == 1
                assert data['algorithm_route'] == lane
            captured[route] = sorted(wanted)
    return captured


if __name__ == '__main__':
    print(json.dumps(test(), sort_keys=True))
