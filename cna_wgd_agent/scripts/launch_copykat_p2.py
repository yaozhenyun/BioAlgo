"""Run the three frozen P2 sections sequentially with the existing P6 Docker launcher."""
import argparse
import datetime as dt
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bioalgo.util import sha256, write_json

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    assert re.fullmatch(r'copykat-p2-[0-9]{8}-a[0-9]+', root.name)
    prepared = json.loads((root/'preparation.json').read_text())
    assert prepared['status'] == 'verified' and len(prepared['sections']) == 3
    assert not (root/'execution.json').exists(), 'Existing execution must be inspected, never restarted implicitly'
    for rep in (1, 2, 3):
        run = root/f'rep{rep}'
        protocol = json.loads((run/'protocol.json').read_text())
        assert not (run/'output').exists()
        assert protocol['dna_given_to_inference'] is False
        assert {p.name for p in (run/'input').iterdir()} == set(protocol['input_files'])
        for name, digest in protocol['input_files'].items():
            assert sha256(run/'input'/name) == digest, name
        assert subprocess.check_output(['docker', 'image', 'inspect', protocol['image'], '--format', '{{.Id}}'], text=True).strip() == protocol['image']
    launcher = ROOT/'scripts/launch_copykat_p6.sh'
    shutil.copyfile(launcher, root/'launch_copykat_p6.used.sh')
    shutil.copyfile(Path(__file__), root/'launch_copykat_p2.used.py')
    state = dict(status='running', started_at_utc=now(), inference='official CopyKAT 1.2.5',
                 launcher_sha256=sha256(launcher), sections=[])
    write_json(root/'execution.json', state)
    failed = False
    for rep in (1, 2, 3):
        run = root/f'rep{rep}'
        name = f'{root.name}-rep{rep}'
        item = dict(section_id=f'P2_ST_rep{rep}', run_directory=str(run), container=name,
                    status='running', started_at_utc=now(), protocol_sha256=sha256(run/'protocol.json'))
        state['sections'].append(item)
        write_json(root/'execution.json', state)
        print(f'Starting {item["section_id"]} in {name}', flush=True)
        result = subprocess.run(['bash', str(launcher), str(run), name], cwd=ROOT)
        inspect_path = run/'container-terminal.json'
        container_state = json.loads(inspect_path.read_text())[0]['State'] if inspect_path.exists() else {}
        completed = (result.returncode == 0 and container_state.get('ExitCode') == 0
                     and not container_state.get('OOMKilled') and (run/'output/inference_completed.txt').exists())
        item.update(status='completed' if completed else 'failed', completed_at_utc=now(),
                    launcher_exit_code=result.returncode, container_state=container_state)
        failed |= not completed
        write_json(root/'execution.json', state)
        print(json.dumps(item), flush=True)
    state.update(status='failed' if failed else 'completed', completed_at_utc=now())
    write_json(root/'execution.json', state)
    sys.exit(1 if failed else 0)

if __name__ == '__main__':
    main()
