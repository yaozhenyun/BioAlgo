"""One-time exact-target cleanup, gated on saved Linux migration acceptance."""
import json
import os
from pathlib import Path
import shutil
import sys

root = Path(__file__).resolve().parents[1]
expected = Path('/mnt/d/BioAlgo/cna_wgd_agent')
if sys.platform != 'linux' or root != expected or expected.resolve() != expected:
    raise SystemExit('Unexpected platform or project root; refusing deletion')
target = root / '.venv'
out = root / 'runs/wsl_migration_20260921'
runtime = json.loads((out / 'runtime.json').read_text())
verification = json.loads((out / 'acceptance/verification.json').read_text())
preservation = json.loads((out / 'preservation.json').read_text())
doctor = json.loads((out / 'doctor.json').read_text())
demo = json.loads((out / 'demo.json').read_text())
assert runtime['platform'] == 'linux' and runtime['python'] == sys.executable
assert doctor['offline_package_readiness']['ready'] and demo['status'] == 'completed'
assert '85 passed' in (out / 'pytest.log').read_text()
assert '7 passed' in (out / 'final_targeted_tests.log').read_text()
assert verification['resume_exit_code'] == 0 and verification['stage_attempts_unchanged']
assert verification['experiment_records_unchanged'] and verification['pngs_decoded'] > 0
assert verification['real_prediction_bundles_validated'] == 3
assert preservation['historical_files_unchanged'] > 0
assert not Path(sys.executable).resolve().is_relative_to(target)
assert (Path(sys.prefix) / 'conda-meta').is_dir()
if not target.exists() or target.is_symlink() or target.resolve() != target:
    raise SystemExit('Missing or redirected old environment; refusing deletion')
for line in Path('/proc/self/mountinfo').read_text().splitlines():
    mount = Path(line.split()[4].replace('\\040', ' '))
    if mount == target or mount.is_relative_to(target):
        raise SystemExit('Mount inside old environment; refusing deletion')
for folder, directories, files in os.walk(target, followlinks=False):
    for name in directories + files:
        path = Path(folder) / name
        if path.is_symlink():
            raise SystemExit('Redirected entry in old environment; refusing deletion')
cfg = (target / 'pyvenv.cfg').read_text()
assert r'D:\anaconda' in cfg and r'D:\BioAlgo\cna_wgd_agent\.venv' in cfg
assert (target / 'Scripts/python.exe').is_file() and (target / 'Lib/site-packages').is_dir()
for process in Path('/proc').glob('[0-9]*'):
    try:
        if process.stat().st_uid != os.getuid():
            continue
        command = (process / 'cmdline').read_bytes()
        if str(target).encode() in command or b'cna_wgd_agent\\.venv' in command:
            raise SystemExit('Active process references old environment; refusing deletion')
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
# Only dependency metadata is preserved; never copy configuration/secrets.
versions = []
for metadata in (target / 'Lib/site-packages').glob('*.dist-info/METADATA'):
    fields = {}
    for line in metadata.read_text(encoding='utf-8').splitlines():
        if line.startswith(('Name: ', 'Version: ')):
            key, value = line.split(': ', 1)
            fields[key] = value
        if not line:
            break
    versions.append(fields)
(out / 'backups/windows_installed_versions.json').write_text(json.dumps(versions, indent=2))
assert (out / 'backups/pyvenv.cfg').read_text() == cfg
shutil.rmtree(target)
assert not target.exists() and not target.is_symlink()
result = {'deleted': True, 'exact_target': str(target), 'preserved_package_metadata': len(versions),
          'python': sys.executable, 'acceptance_run': verification['offline_run']}
(out / 'venv_deletion.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
