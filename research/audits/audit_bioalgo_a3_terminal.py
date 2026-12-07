"""Read-only terminal integrity audit; output is outside the historical run."""
from pathlib import Path
import json
import sys
import time

ROOT = Path('/mnt/d/BioAlgo/cna_wgd_agent')
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.autonomy_seal import verify_events
from bioalgo.copykat_release_scope import sealed_stage_receipt
from bioalgo.util import read_json, sha256, write_json

folder = ROOT / 'runs/autonomous-copykat-bounded-20260927-a3'
seal = read_json(folder / 'campaign-seal.json')
events = verify_events(folder)
terminal = read_json(folder / 'status.json')
assert terminal['status'] == 'not_qualified'
assert events[-1]['event'] == 'terminal_not_qualified'
assert events[-1]['payload']['rounds'] == terminal['rounds']
assert events[-1]['payload']['reason'] == terminal['reason']
for filename, expected in seal['files'].items():
    path = Path(filename)
    assert path.is_file() and sha256(path) == expected, filename
print(json.dumps({'sealed_files': len(seal['files']), 'events': len(events),
                  'source_integrity': 'passed'}), flush=True)
stages = [e['payload']['name'] for e in events if e['event'] == 'stage_completed']
assert len(stages) == len(set(stages))
assert {p.parent.name for p in (folder / 'stages').glob('*/complete.json')} == set(stages)
checks = 0
for name in stages:
    receipt = sealed_stage_receipt(folder, name, events)
    checks += len(receipt['files'])
    print(json.dumps({'verified_stage': name, 'artifact_hashes': len(receipt['files'])}), flush=True)
out = {
    'run_id': folder.name, 'status': 'verified_terminal_integrity',
    'terminal': terminal, 'sealed_files': len(seal['files']),
    'seal_sha256': sha256(folder / 'campaign-seal.json'),
    'events': len(events), 'terminal_event': events[-1]['event'],
    'completed_stages': stages, 'artifact_hash_checks': checks,
    'verified_unix': time.time(),
    'scope': 'Launch source hashes, event chain, unique ordered stage event pairs, every completed receipt and listed artifact hash, archived result and input bindings. Not scientific qualification.'
}
write_json(Path('/mnt/d/BioAlgo/bioalgo_20260927_a3_integrity_audit.json'), out)
print(json.dumps({'status': out['status'], 'completed_stages': len(stages),
                  'artifact_hash_checks': checks}), flush=True)
