"""Verify the pre-migration files and every historical SQLite row remain intact."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

root = Path(__file__).resolve().parents[1]
out = root / 'runs/wsl_migration_20260921'
hashes = json.loads((out / 'historical_hashes.json').read_text())
for name, expected in hashes.items():
    with (root / name).open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected, name
counts = {}
for relative, backup in [('runs/state.sqlite', 'runs.sqlite'), ('sources/index.sqlite', 'sources.sqlite')]:
    with sqlite3.connect((out / 'backups' / backup).as_uri() + '?mode=ro', uri=True) as old:
        with sqlite3.connect((root / relative).as_uri() + '?mode=ro', uri=True) as current:
            assert current.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
            tables = old.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
            for (name,) in tables:
                query = 'SELECT * FROM "' + name.replace('"', '""') + '"'
                before, after = Counter(old.execute(query).fetchall()), Counter(current.execute(query).fetchall())
                assert not (before - after), (relative, name, 'Historical rows changed or lost')
                if relative.startswith('sources/'):
                    assert before == after, (relative, name, 'Knowledge database changed')
                counts[relative + ':' + name] = sum(before.values())
result = {'historical_files_unchanged': len(hashes), 'historical_rows_preserved': counts,
          'knowledge_database_rows_unchanged': True}
(out / 'preservation.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
