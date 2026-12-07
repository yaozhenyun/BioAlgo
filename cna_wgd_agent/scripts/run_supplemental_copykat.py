"""Bounded official CopyKAT jobs for source-verified HRA000437 full inputs.

No candidate code, DNA, reference labels, image or source identity is mounted.
Existing jobs are inspected and never restarted by this launcher.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import datetime as dt
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.util import read_json, write_json, sha256
from bioalgo.copykat_native import IMAGE
from bioalgo.copykat_image_identity import bind_launch, checked_terminal_image
from bioalgo.observations import ObservationReader
from bioalgo.real_execution import freeze_protocol


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic(path, value):
    path=Path(path);tmp=path.with_suffix('.pending');write_json(tmp,value);os.replace(tmp,path)


def prepare(protocol, output):
    import numpy as np
    from scipy import sparse
    from scipy.io import mmwrite, mmread
    output.mkdir(parents=True, exist_ok=False)
    frozen = freeze_protocol(ROOT, protocol)
    write_json(output / 'source-frozen.json', frozen)
    wrapper = (ROOT / 'scripts/run_copykat_section.R').read_text()
    wrapper = wrapper.replace("# No external normal labels were acquired for P2: use the official default\n# automatic baseline. FACETS data are never mounted in the inference container.",
        "# Full input; official automatic normal baseline. DNA and reference labels are absent.\nset.seed(20261014)")
    cases=[]
    for case in frozen['protocol']['datasets']:
        run = output / case['id']; inp = run / 'input';inp.mkdir(parents=True)
        with ObservationReader(case['observation']) as reader:
            genes=reader.axes['gene_ids'].astype(str);spots=reader.axes['spot_ids'].astype(str)
            if len(set(genes))!=len(genes) or len(set(spots))!=len(spots):raise ValueError('Duplicate input axes')
            if any(not x.startswith('ENSG') for x in genes):raise ValueError('Ensembl gene IDs required')
            matrix=sparse.vstack([block for _,_,block in reader.blocks(128)],format='csr')
            if not np.isfinite(matrix.data).all() or (matrix.data<0).any() or (matrix.data!=np.floor(matrix.data)).any():raise ValueError('Invalid counts')
            (inp/'genes.txt').write_text('\n'.join(genes)+'\n');(inp/'spots.txt').write_text('\n'.join(spots)+'\n')
            (inp/'sample.txt').write_text(case['id']+'\n');(inp/'run.R').write_text(wrapper)
            mmwrite(inp/'counts.mtx',matrix.T,field='integer',symmetry='general')
            roundtrip=mmread(inp/'counts.mtx').T.tocsr()
            if roundtrip.shape!=matrix.shape or (roundtrip!=matrix).nnz:raise ValueError('Counts export mismatch')
            shape=list(matrix.shape);total=int(matrix.sum());del matrix,roundtrip
        record={'dataset_id':case['id'],'patient_id':case['patient_id'],'section_id':case['section_id'],
            'source_observation':case['observation'],'source_identity':case['identity'],
            'observation_sha256':sha256(case['observation']),'identity_sha256':sha256(case['identity']),
            'image':IMAGE,'copykat_version':'1.2.5','reference_mode':'official_auto','dna_given_to_inference':False,
            'reference_labels_given_to_inference':False,'genome_argument':'hg20','input_genome_build':'GRCh37',
            'coordinate_policy':'Official gene-ID scores re-associated to source GRCh37 Ensembl coordinates; official hg20 coordinates never relabeled',
            'input_shape':shape,'count_sum':total,'input_files':{x.name:sha256(x) for x in inp.iterdir()},
            'parameters':{'id.type':'E','norm.cell.names':'','ngene.chr':5,'min.gene.per.cell':200,'LOW.DR':0.05,'UP.DR':0.1,
            'win.size':25,'KS.cut':0.1,'distance':'euclidean','genome':'hg20','n.cores':2,'cell.line':'no','seed':20261014},
            'resource_limits':{'cpus':2,'memory':'24g','memory_swap':'24g','timeout_seconds':21600}}
        write_json(run/'protocol.json',record);cases.append({'id':case['id'],'run':str(run)})
        print('prepared',case['id'],shape,flush=True)
    policy=ROOT/'configs/supplemental_copykat_hra000437_v1.json'
    (output/'acceptance-policy.json').write_bytes(policy.read_bytes())
    write_json(output/'preparation.json',{'status':'verified','source_protocol':str(protocol),'source_protocol_sha256':sha256(protocol),
         'frozen_source_sha256':sha256(output/'source-frozen.json'),'cases':cases,'acceptance_policy_sha256':sha256(policy),'prepared_at':now()})


def execute(case):
    run=Path(case['run']);spec=read_json(run/'protocol.json');name='bioalgo-hcc-copykat-v1-'+case['id'].lower()
    for filename,digest in spec['input_files'].items():
        if sha256(run/'input'/filename)!=digest:raise ValueError('Input hash changed')
    existing=(run/'container-id.txt').exists() or (run/'output').exists()
    if existing:
        if not (run/'container-id.txt').exists() or not (run/'output').exists():
            raise FileExistsError('Partially created job needs manual inspection')
        cid=(run/'container-id.txt').read_text().strip()
        observed=json.loads(subprocess.check_output(['docker','inspect',cid],text=True,timeout=30))
        if len(observed)!=1 or observed[0]['Id']!=cid or observed[0]['Name']!='/'+name:
            raise ValueError('Existing container identity mismatch')
        checked_terminal_image(run,spec,observed[0]['Image'],IMAGE)
        if observed[0]['State']['Status']=='created':
            raise RuntimeError('Existing never-started container requires explicit reconciliation')
        atomic(run/'observer-resume.json',{'container_id':cid,'host_launcher_pid':os.getpid(),
            'observed_at':now(),'prior_state':observed[0]['State'],'restarted':False})
    else:
        image=bind_launch(run,IMAGE);(run/'output').mkdir()
        cmd=['docker','create','--pull=never','--name',name,'--network','none','--read-only','--user',f'{os.getuid()}:{os.getgid()}',
            '--cpus','2','--memory','24g','--memory-swap','24g','--pids-limit','256','--cap-drop','ALL','--security-opt','no-new-privileges',
            '--tmpfs','/tmp:rw,nosuid,nodev,size=512m','-e','HOME=/tmp','-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1','-e','R_GC_MEM_GROW=0',
            '-v',str(run/'input')+':/input:ro','-v',str(run/'output')+':/work','-w','/work',image,
            'timeout','--signal=TERM','--kill-after=30s','21600s','Rscript','/input/run.R']
        cid=subprocess.check_output(cmd,text=True).strip();(run/'container-id.txt').write_text(cid+'\n')
        write_json(run/'command.json',{'argv':cmd,'container_id':cid,'host_launcher_pid':os.getpid(),'started_at':now()})
        with (run/'inference.log').open('wb') as log:
            subprocess.run(['docker','start',cid],stdout=log,stderr=subprocess.STDOUT,check=True)
        atomic(run/'container-start.json',json.loads(subprocess.check_output(['docker','inspect',cid],text=True)))
    start=time.monotonic();observer_errors=0;terminal=None
    while True:
        try:
            observed=json.loads(subprocess.check_output(['docker','inspect',cid],text=True,timeout=30))
            state=observed[0]['State'];observer_errors=0
            atomic(run/'progress.json',{'dataset_id':case['id'],'container_id':cid,'host_launcher_pid':os.getpid(),
                'container_pid':state.get('Pid'),'state':state,'elapsed_seconds':round(time.monotonic()-start,2),'observed_at':now()})
            if not state['Running']:terminal=observed;break
            if time.monotonic()-start>21700:
                subprocess.run(['docker','stop','--time','30',cid],timeout=50,check=False)
        except (subprocess.SubprocessError,ValueError,KeyError) as exc:
            observer_errors+=1
            atomic(run/'observation-error.json',{'error':str(exc),'observed_at':now(),'failures':observer_errors,'container_id':cid,'relaunch':False})
            if observer_errors>=10:raise RuntimeError('Container observation lost; inspect existing ID before any intervention') from exc
        time.sleep(15)
    atomic(run/'container-terminal.json',terminal)
    with (run/'inference.log').open('ab') as log:subprocess.run(['docker','logs',cid],stdout=log,stderr=subprocess.STDOUT,timeout=60)
    state=terminal[0]['State'];passed=state['ExitCode']==0 and not state['OOMKilled'] and (run/'output/inference_completed.txt').exists()
    result={'dataset_id':case['id'],'status':'completed' if passed else 'failed','state':state,'container_id':cid,'elapsed_seconds':round(time.monotonic()-start,2),'completed_at':now()}
    atomic(run/'execution.json',result);return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    if args.workers not in range(1,5):raise ValueError('Maximum four 2 CPU / 24 GiB jobs')
    if args.output.exists():
        if not args.resume:raise FileExistsError('Existing run requires explicit --resume')
        prep=read_json(args.output/'preparation.json')
        if prep['source_protocol_sha256']!=sha256(args.protocol) or prep['acceptance_policy_sha256']!=sha256(args.output/'acceptance-policy.json'):raise ValueError('Resumed source or policy changed')
    else:
        if args.resume:raise FileNotFoundError('Nothing to resume')
        prepare(args.protocol.resolve(),args.output.resolve());prep=read_json(args.output/'preparation.json')
    results=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(execute,c):c for c in prep['cases']}
        for f in as_completed(futures):
            try:result=f.result()
            except Exception as exc:result={'dataset_id':futures[f]['id'],'status':'failed','error':str(exc)}
            results.append(result);atomic(args.output/'execution.json',{'status':'running','workers':args.workers,'results':results,'updated_at':now()})
            print(json.dumps(result),flush=True)
    atomic(args.output/'execution.json',{'status':'completed' if all(r['status']=='completed' for r in results) else 'partial','workers':args.workers,'results':results,'completed_at':now()})

if __name__=='__main__':main()
