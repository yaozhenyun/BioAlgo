"""Generate a complete v2 panel and run the frozen official CopyKAT baseline."""
from pathlib import Path
import json
import shutil
import subprocess
import sys

from .autonomous_runtime import Journal
from .copykat_native import freeze_native, IMAGE
from .copykat_protocol import FAMILIES, SCENARIOS
from .simulation_human import generate_human_world
from .simulation_reference import load_reference
from .util import sha256, write_json


def require_previous_copykat_terminal(stage):
    """A lost observer is not permission to duplicate a live baseline job."""
    stage=Path(stage)
    if (stage/'complete.json').exists():
        return
    for marker in stage.glob('attempt-*/copykat/container-id.txt'):
        identifier=marker.read_text().strip()
        if len(identifier)!=64 or any(c not in '0123456789abcdef' for c in identifier):
            raise RuntimeError('Unresolved CopyKAT container identity: '+str(marker))
        try:
            observed=subprocess.run(['docker','inspect',identifier],check=True,capture_output=True,text=True)
            containers=json.loads(observed.stdout)
            if len(containers)!=1 or containers[0].get('Id')!=identifier:
                raise ValueError('Container identity mismatch')
            state=containers[0]['State']
        except (subprocess.SubprocessError,ValueError,KeyError,TypeError,OSError) as exc:
            raise RuntimeError('CopyKAT terminal state cannot be verified; do not relaunch: '+identifier) from exc
        if state.get('Running') is not False or state.get('Status') not in ('exited','dead'):
            raise RuntimeError('CopyKAT job remains unresolved; do not relaunch: '+identifier)


def prepare_panel(root,profile,output,*,seeds,split,spots=400):
    root,profile,output=map(lambda p:Path(p).resolve(),(root,profile,output))
    load_reference(profile)
    if split not in ('development','evaluation'): raise ValueError('Explicit panel split required')
    if not seeds or len(set(seeds))!=len(seeds): raise ValueError('Distinct panel seeds required')
    journal=Journal(output/'cases')
    cases=[]
    scripts=[root/'scripts/prepare_copykat_simulation.py',root/'scripts/run_copykat_simulation.R',root/'scripts/launch_copykat_p6.sh']
    binding={'profile_sha256':sha256(profile/'manifest.json'),'spots':spots,'split':split,'image':IMAGE,
        'generator_sha256':sha256(Path(__file__).with_name('simulation_human.py')),
        'reference_sha256':sha256(Path(__file__).with_name('simulation_reference.py')),
        'scripts_sha256':{str(p):sha256(p) for p in scripts}}
    for seed in seeds:
        for family in FAMILIES:
            for scenario in SCENARIOS:
                case_id=f'{seed}-{family}-{scenario}'
                require_previous_copykat_terminal(output/'cases'/case_id)
                def execute(out,seed=seed,family=family,scenario=scenario):
                    world=generate_human_world(out/'world',profile,seed=seed,family=family,scenario=scenario,split=split,n_spots=spots)
                    subprocess.run([sys.executable,str(scripts[0]),'--observations',world['observation_manifest'],
                                    '--output',str(out/'copykat')],check=True)
                    # Random container identifier avoids collisions, never changes scientific seeds.
                    import uuid
                    name='bioalgo-ck-panel-'+uuid.uuid4().hex[:16]
                    subprocess.run(['bash',str(scripts[2]),str(out/'copykat'),name],check=True)
                    native=freeze_native(out/'copykat',world['observation_manifest'],out/'native')
                    return {**world,'id':case_id,'baseline':native,
                        'baseline_sha256':sha256(native),'observation_sha256':sha256(world['observation_manifest']),
                        'truth_sha256':sha256(world['truth_manifest'])}
                cases.append(journal.stage(case_id,{**binding,'seed':seed,'family':family,'scenario':scenario},execute))
                write_json(output/'progress.json',{'status':'preparing','complete_cases':len(cases),
                    'planned_cases':len(seeds)*len(FAMILIES)*len(SCENARIOS)})
    manifest={'kind':'copykat_v2_panel','status':'completed','seeds':seeds,'split':split,'binding':binding,'cases':cases}
    write_json(output/'manifest.json',manifest)
    return manifest


def checked_panel(path):
    path=Path(path).resolve()
    from .frozen_assets import load_asset_manifest
    panel,resolve=load_asset_manifest(path,'panel')
    expected={(s,f,q) for s in panel['seeds'] for f in FAMILIES for q in SCENARIOS}
    found=[(c['seed'],c['family'],c['scenario']) for c in panel['cases']]
    if panel.get('status')!='completed' or len(found)!=len(expected) or set(found)!=expected:
        raise ValueError('Incomplete or duplicate CopyKAT panel')
    resolved_cases=[]
    for case in panel['cases']:
        for artifact,digest in [('observation_manifest','observation_sha256'),('truth_manifest','truth_sha256'),('baseline','baseline_sha256')]:
            if sha256(resolve(case[artifact]))!=case[digest]: raise ValueError('Panel source changed')
        # Durable receipt binds every baseline input/output and all truth arrays.
        receipt=path.parent/'cases'/case['id']/'complete.json'
        from .autonomous_release import check_stage_receipt
        verified_receipt=check_stage_receipt(receipt)
        if verified_receipt['result']!=case: raise ValueError('Panel receipt mismatch')
        from .reference_free_evidence import verified_case_provenance
        provenance=verified_case_provenance(case,receipt,verified_receipt,resolve)
        resolved_cases.append({**case,**{key:str(resolve(case[key]))
            for key in ('observation_manifest','truth_manifest','baseline')},
            **({'reference_free_provenance':provenance} if provenance is not None else {})})
    return {**panel,'cases':resolved_cases}
