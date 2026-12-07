"""Read-only integrity audit before modifying the framework after a5."""
from pathlib import Path
import json
import sys
import time

ROOT = Path('/mnt/d/BioAlgo/cna_wgd_agent')
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.autonomy_seal import verify_events
from bioalgo.copykat_release_scope import sealed_stage_receipt
from bioalgo.util import read_json, sha256, write_json

folder = ROOT / 'runs/autonomous-copykat-bounded-20260927-a5'
seal = read_json(folder / 'campaign-seal.json')
events = verify_events(folder)
terminal = read_json(folder / 'status.json')
assert terminal['status'] == 'blocked'
assert terminal['category'] == 'role_request_limit'
assert events[-1]['event'] == 'terminal_failure'
assert events[-1]['payload']['reason'] == terminal['reason']
for filename, expected in seal['files'].items():
    assert Path(filename).is_file() and sha256(filename) == expected, filename
completed = [e['payload']['name'] for e in events if e['event'] == 'stage_completed']
assert len(completed) == len(set(completed))
assert {p.parent.name for p in (folder / 'stages').glob('*/complete.json')} == set(completed)
checks = 0
for name in completed:
    receipt = sealed_stage_receipt(folder, name, events)
    checks += len(receipt['files'])
jobs = []
for path in sorted((folder / 'stages').glob('**/jobs/*/job.json')):
    job = read_json(path)
    jobs.append({key: job.get(key) for key in ('id', 'status', 'exit_code', 'container')})
report = {
    'run_id': folder.name, 'status': 'verified_terminal_integrity',
    'terminal': terminal, 'sealed_files': len(seal['files']),
    'seal_sha256': sha256(folder / 'campaign-seal.json'),
    'events': len(events), 'terminal_event': events[-1]['event'],
    'completed_stages': completed, 'artifact_hash_checks': checks,
    'persisted_jobs_lifecycle': jobs,
    'qualification_started': any('qualification' in e['payload'].get('name', '') for e in events),
    'verified_unix': time.time(), 'historical_run_modified': False,
    'scope': 'Source hashes, event chain, ordered completed receipts, artifact hashes and archive/input bindings. Not scientific qualification.'
}
write_json(Path('/mnt/d/BioAlgo/bioalgo_20260927_a5_integrity_audit.json'), report)
print(json.dumps({k: report[k] for k in ('status', 'sealed_files', 'events', 'artifact_hash_checks', 'completed_stages', 'qualification_started')}, indent=2))
print(json.dumps({'job_count': len(jobs), 'job_statuses': sorted({str(j['status']) for j in jobs})}))
