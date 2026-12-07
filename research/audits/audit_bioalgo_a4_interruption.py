"""Read-only audit of an externally stopped campaign; never change its status."""
from pathlib import Path
import json
import sys
import time

ROOT = Path('/mnt/d/BioAlgo/cna_wgd_agent')
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.autonomy_seal import verify_events
from bioalgo.autonomous_release import check_stage_receipt
from bioalgo.copykat_release_scope import sealed_stage_receipt
from bioalgo.util import read_json, sha256, write_json

folder = ROOT / 'runs/autonomous-copykat-bounded-20260927-a4'
seal = read_json(folder / 'campaign-seal.json')
events = verify_events(folder)
for filename, expected in seal['files'].items():
    assert Path(filename).is_file() and sha256(filename) == expected, filename
completed = [e['payload']['name'] for e in events if e['event'] == 'stage_completed']
assert len(completed) == len(set(completed))
checks = 0
for name in completed:
    receipt = sealed_stage_receipt(folder, name, events)
    checks += len(receipt['files'])
nested = []
for path in sorted((folder / 'stages/seed-development/attempt-000/cases').glob('*/complete.json')):
    receipt = check_stage_receipt(path)
    checks += len(receipt['files'])
    nested.append(path.parent.name)
jobs = []
for path in sorted((folder / 'stages/seed-development').glob('**/jobs/*/job.json')):
    job = read_json(path)
    jobs.append({key: job.get(key) for key in ('id', 'status', 'exit_code', 'container')})
report = {
    'run_id': folder.name, 'observation': 'original execution handle missing; WSL restarted and original Python process absent',
    'persisted_status': read_json(folder / 'status.json')['status'],
    'scientific_qualification': False, 'terminal_event_present': any(e['event'].startswith('terminal_') for e in events),
    'sealed_files': len(seal['files']), 'events': len(events), 'last_event': events[-1],
    'completed_stages': completed, 'completed_nested_cases': nested,
    'artifact_hash_checks': checks, 'persisted_jobs_lifecycle': jobs,
    'qualification_started': any('qualification' in e['payload'].get('name', '') for e in events),
    'integrity': 'passed', 'historical_run_modified': False, 'verified_unix': time.time(),
    'scope': 'Integrity and interruption only; no inference about algorithm performance or exact stop cause.'
}
write_json(Path('/mnt/d/BioAlgo/bioalgo_20260927_a4_interruption_audit.json'), report)
print(json.dumps({k: report[k] for k in ('run_id', 'integrity', 'sealed_files', 'events', 'completed_stages',
    'completed_nested_cases', 'artifact_hash_checks', 'persisted_jobs_lifecycle', 'qualification_started')}), flush=True)
