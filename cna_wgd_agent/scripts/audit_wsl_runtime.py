"""Read-only platform, dependency, and legacy cached-artifact acceptance."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sqlite3
import sys

import bioalgo
import deepagents
from bioalgo.paths import resolve_artifact
from bioalgo.reference import load_arrays
from bioalgo.util import read_json

root = Path(__file__).resolve().parents[1]
out = root / 'runs/wsl_migration_20260921'
assert sys.platform == 'linux' and os.getuid() != 0
assert '.venv' not in sys.executable and (Path(sys.prefix) / 'conda-meta').is_dir()
pins = {}
for line in (root / 'requirements.lock.txt').read_text().splitlines():
    if '==' in line and not line.startswith('#'):
        name, version = line.split('==')
        assert importlib.metadata.version(name) == version, name
        pins[name] = version
resolved_sources = 0
with sqlite3.connect((root / 'sources/index.sqlite').as_uri() + '?mode=ro', uri=True) as db:
    for (raw,) in db.execute('SELECT record FROM sources'):
        rec = json.loads(raw)
        if rec.get('cached_artifact'):
            assert resolve_artifact(rec['cached_artifact']).is_file(), rec['id']
            resolved_sources += 1
old_worlds = read_json(root / 'runs/mvp-offline-20260920/worlds.json')
for world in old_worlds['worlds']:
    load_arrays(world['observation_manifest'])
    load_arrays(world['truth_manifest'])
with sqlite3.connect((root / 'runs/state.sqlite').as_uri() + '?mode=ro', uri=True) as db:
    stages = db.execute('SELECT outputs FROM stages WHERE run_id=? AND status=?', ('mvp-offline-20260920', 'completed')).fetchall()
    checked = 0
    for (raw,) in stages:
        for value in json.loads(raw):
            assert resolve_artifact(value).is_file(), value
            checked += 1
result = {'platform': sys.platform, 'kernel': platform.release(), 'linux_user': __import__('pwd').getpwuid(os.getuid()).pw_name,
          'python': sys.executable, 'prefix': sys.prefix, 'python_version': platform.python_version(),
          'preserved_dependency_pins': len(pins), 'dependency_deviations': [],
          'deepagents': importlib.metadata.version('deepagents'), 'cached_source_files_resolved': resolved_sources,
          'legacy_worlds_loaded': len(old_worlds['worlds']), 'legacy_stage_paths_resolved': checked,
          'live_key_present': bool(os.environ.get('LLM_API_KEY')), 'live_probe': 'not attempted' }
(out / 'runtime.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
