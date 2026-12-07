"""Final checks after the exact obsolete environment has been removed."""
import json
from pathlib import Path
import subprocess
import sys
import bioalgo
import deepagents

root = Path(__file__).resolve().parents[1]
out = root / 'runs/wsl_migration_20260921'
assert not (root / '.venv').exists()
deleted = json.loads((out / 'venv_deletion.json').read_text())
assert deleted['deleted'] and deleted['python'] == sys.executable
result = subprocess.run(['bash', str(root / 'scripts/bioalgo.sh'), 'doctor'],
                        cwd='/tmp', capture_output=True, text=True, check=True, timeout=60)
doctor = json.loads(result.stdout)
assert doctor['platform'] == 'linux' and doctor['python'] == sys.executable
assert doctor['dedicated_environment'] and doctor['offline_package_readiness']['ready']
(out / 'post_deletion_doctor.json').write_text(json.dumps(doctor, indent=2))
subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True, timeout=60)
print(json.dumps({'old_venv_absent': True, 'launcher_from_tmp': 'passed',
                  'imports': 'bioalgo and deepagents passed', 'python': sys.executable}))
