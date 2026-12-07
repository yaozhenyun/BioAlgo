from pathlib import Path
import hashlib,json,runpy,sys
import yaml
R=Path(__file__).resolve().parent
paths=json.loads((R/'studio/runtime-paths.json').read_text())
binding=paths['workflow_sources']['bioalgo.knowledge_store']
source=Path(binding['path'])
if hashlib.sha256(source.read_bytes()).hexdigest()!=binding['sha256']:
    raise SystemExit('Knowledge reader source binding differs')
config=yaml.safe_load((R/'dual.yaml').read_text())['knowledge_snapshot']
module=runpy.run_path(str(source))
store=module['KnowledgeStore'](config['root'],config['manifest_sha256'])
store.close()
if any(arg=='--root' or arg.startswith('--root=') for arg in sys.argv[1:]):
    raise SystemExit('This entry reads the active pinned snapshot; use the standalone reader for an explicitly selected historical root.')
sys.argv=[sys.argv[0],'--root',config['root'],*sys.argv[1:]]
module['main']()
