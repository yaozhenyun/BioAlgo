"""Read-only launch readiness audit; does not execute candidate or model requests."""
from pathlib import Path
import argparse
import importlib.metadata
import json
import os
import subprocess
import sys

import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.autonomous import check_candidate_code
from bioalgo.copykat_native import IMAGE
from bioalgo.copykat_panel import checked_panel
from bioalgo.copykat_real import checked_domain
from bioalgo.copykat_research import load_research
from bioalgo.real_execution import validate_candidates
from bioalgo.simulation_reference import load_reference
from bioalgo.util import read_json,write_json,redact

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=ROOT/'configs/copykat_autonomous.yaml')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Use a fresh setup audit output')
    config=yaml.safe_load(args.config.read_text()); checks={}; errors={}
    def check(name,operation):
        print(json.dumps({'checking':name}),flush=True)
        try: checks[name]=operation()
        except Exception as exc: errors[name]={'type':type(exc).__name__,'reason':redact(exc)}
    def image_present(image):
        result=subprocess.run(['docker','image','inspect',image],capture_output=True,text=True,check=True)
        info=json.loads(result.stdout)
        if len(info)!=1 or info[0]['Id']!=image: raise ValueError('Pinned image mismatch')
        return image
    def seed_check():
        seed=validate_candidates(ROOT,[config['seed_candidate']])[0]
        code=check_candidate_code(seed['code_artifact'])
        if not code['passed']: raise ValueError(code['reason'])
        return {'sha256':seed['code_sha256'],'syntax':code}
    def panel_check():
        path=ROOT/config['development_panel']
        if not path.exists():
            return {'ready':False,'progress':read_json(path.parent/'progress.json')}
        panel=checked_panel(path)
        return {'ready':True,'cases':len(panel['cases']),'seeds':panel['seeds'],'split':panel['split']}
    def regression_check():
        panels=[checked_panel(ROOT/p) for p in [config['development_panel'],*config.get('regression_panels',[])]]
        seeds=[s for p in panels for s in p['seeds']]
        if len(set(seeds))!=len(seeds): raise ValueError('Duplicate regression seeds')
        if config.get('qualification_seed',406007) in seeds: raise ValueError('Qualification seed was consumed')
        if type(config.get('max_rounds'))!=int or not 1<=config['max_rounds']<=10:
            raise ValueError('Finite 1..10 round limit required')
        if config.get('lessons_file') and not (ROOT/config['lessons_file']).is_file():
            raise ValueError('Missing frozen lessons')
        return {'cases':sum(len(p['cases']) for p in panels),'seeds':seeds,
                'max_rounds':config['max_rounds'],'qualification_seed':config.get('qualification_seed',406007),
                'CopyKAT_recomputed':False}
    check('research',lambda:{'bound_files':len(load_research(ROOT/config['research_package'])[1])})
    check('real_domain',lambda:checked_domain(ROOT/config['real_domain'])[1]['CopyKAT'])
    check('simulation_reference',lambda:(load_reference(ROOT/config['profile']) and {'verified':True}))
    check('candidate_image',lambda:image_present(config['candidate_image']))
    check('CopyKAT_image',lambda:image_present(IMAGE))
    check('seed',seed_check)
    check('development_panel',panel_check)
    check('development_regressions',regression_check)
    result={'status':'failed' if errors else ('ready' if checks['development_panel']['ready'] else 'preparing'),
        'checks':checks,'errors':errors,'deepagents_version':importlib.metadata.version('deepagents'),
        'credential_available_in_current_process':bool(os.environ.get('LLM_API_KEY')),
        'model_requests':0,'scope':'Launch inputs and runtime availability; not algorithm qualification'}
    write_json(args.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    sys.exit(1 if errors else 0)
