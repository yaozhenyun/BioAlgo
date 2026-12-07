from pathlib import Path
import json,runpy
import yaml
R=Path(__file__).resolve().parent.parent
paths=json.loads((R/'studio/runtime-paths.json').read_text())
config=yaml.safe_load((R/'dual.yaml').read_text())
module=runpy.run_path(paths['workflow_sources']['bioalgo.wgd_task']['path'])
catalog=module['frozen_index'](config.get('wgd_assets'),Path(paths['project_root'])/config['profile'])
for route,seed in config['qualification_seeds'].items():
 if catalog['panels']['qualification_'+route]['seeds']!=[seed]:raise ValueError('Frozen WGD qualification seed mismatch')
print(json.dumps({'status':'verified','panels':{k:v['cases'] for k,v in catalog['panels'].items()},'files_verified':len(catalog['files'])}))
