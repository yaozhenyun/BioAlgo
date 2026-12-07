"""Use a bounded pool for independent status reads across the retained releases."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy

SERVER = Path('/opt/bioalgo/runtime')
module = runpy.run_path(str(SERVER/'studio-control.py'))
Dispatcher = module['Dispatcher']
native_status = Dispatcher.status

def status(self):
    request = {'action': 'status'}
    caller = self.caller
    names = list(self.config['releases'])
    with ThreadPoolExecutor(max_workers=6) as pool:
        replies = dict(zip(names, pool.map(lambda name: caller(name, request), names)))
    self.caller = lambda name, r: replies.pop(name) if r == request and name in replies else caller(name, r)
    try:
        return native_status(self)
    finally:
        self.caller = caller

Dispatcher.status = status
if __name__ == '__main__':
    import json
    print(json.dumps({'ok': True, 'result': module['main']()}, ensure_ascii=False, allow_nan=False))
