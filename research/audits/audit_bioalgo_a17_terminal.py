"""Read-only A17 terminal integrity audit before new framework changes."""
import sys
from pathlib import Path
ROOT=Path('/mnt/d/BioAlgo/cna_wgd_agent')
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.autonomy_seal import verify_events
from bioalgo.copykat_release_scope import sealed_stage_receipt
from bioalgo.util import read_json,sha256,write_json
folder=ROOT/'runs/autonomous-copykat-bounded-20260928-a17'
status=read_json(folder/'status.json')
events=verify_events(folder)
assert status['status']=='not_qualified' and events[-1]['event']=='terminal_not_qualified'
seal=read_json(folder/'campaign-seal.json')
for filename,expected in seal['files'].items():
    assert sha256(filename)==expected,filename
completed=[e['payload']['name'] for e in events if e['event']=='stage_completed']
assert len(completed)==len(set(completed))
assert {p.parent.name for p in (folder/'stages').glob('*/complete.json')}==set(completed)
checks=sum(len(sealed_stage_receipt(folder,name,events)['files']) for name in completed)
report={'status':'verified_terminal_integrity','run_id':folder.name,'terminal':status,
        'sealed_files':len(seal['files']),'events':len(events),'completed_stages':completed,
        'artifact_hash_checks':checks,'qualification_started':False,
        'scope':'Source and receipt integrity, not scientific qualification'}
assert not any('qualification' in e['payload'].get('name','') for e in events)
write_json(Path('/mnt/d/BioAlgo/bioalgo_20260928_a17_integrity_audit.json'),report)
print({k:v for k,v in report.items() if k!='terminal'})

