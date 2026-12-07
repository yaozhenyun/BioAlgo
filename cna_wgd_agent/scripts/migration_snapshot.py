"""Back up SQLite consistently and fingerprint pre-migration evidence, read-only."""
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

root = Path(__file__).resolve().parents[1]
out = root / 'runs/wsl_migration_20260921'
out.mkdir(exist_ok=True)
snapshot = out / 'historical_hashes.json'
if snapshot.exists():
    raise SystemExit('Snapshot already exists; refusing to replace the baseline')
hashes = {}
for folder in ('data', 'sources', 'runs'):
    for path in (root / folder).rglob('*'):
        if out in path.parents or not path.is_file() or '.sqlite' in path.name:
            continue
        digest = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
        hashes[path.relative_to(root).as_posix()] = digest
backups = out / 'backups'
backups.mkdir(exist_ok=True)
for relative in ('runs/state.sqlite', 'sources/index.sqlite'):
    with sqlite3.connect((root / relative).as_uri() + '?mode=ro', uri=True) as source:
        with sqlite3.connect(backups / (Path(relative).parent.name + '.sqlite')) as target:
            source.backup(target)
            assert target.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
for relative in ('.venv/pyvenv.cfg', 'requirements.lock.txt', 'pyproject.toml'):
    shutil.copyfile(root / relative, backups / Path(relative).name)
snapshot.write_text(json.dumps(hashes, indent=2), encoding='utf-8')
print(json.dumps({'historical_files': len(hashes), 'backups': str(backups)}))
