"""Conditional external CopyKAT adapter, derived from inspected MIT benchmark wrapper.

Requires a separately approved R library environment. It does not install packages.
No fixed clone count is requested and no genomic truth is supplied.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys
from .datasets import BENCH_COMMIT
from .execution import EnvironmentRegistry, EnvironmentSpec, JobRunner, active_host_environment

WRAPPER_REL='sources/cache/YangLabHKUST_ST-CNABench/src/st_cnabench/model/tools_scripts/copykat/run_copykat.R'
COPYKAT_COMMIT='01924c0999bb660064da8d3e1561615ac6efb76f'

def inspect_baseline(root: str | Path,rscript: str | None=None,r_library: str | None=None) -> dict:
    root=Path(root).resolve(); source=root/WRAPPER_REL
    binary=Path(rscript) if rscript else Path(shutil.which('Rscript') or '__missing_Rscript__')
    matrix=root/'data'/'P6_vis_rep1'/'acquired'/'P6_vis'/'P6_vis_rep1'/'filtered_feature_bc_matrix'
    missing=[]
    if not binary.is_file(): missing.append('Explicit approved Rscript executable (R is not installed on PATH)')
    if not r_library or not Path(r_library).is_dir(): missing.append('Separate approved R library with copykat, Seurat and data.table; package readiness checked at execution')
    if not source.exists(): missing.append('Inspected pinned MIT ST-CNABench CopyKAT wrapper source')
    if not (matrix/'matrix.mtx.gz').exists(): missing.append('Real 10x gene-by-spot counts with Ensembl IDs')
    return {'baseline':'CopyKAT','status':'blocked' if missing else 'ready_for_dependency_probe','missing':missing,'wrapper_commit':BENCH_COMMIT,'upstream_commit':COPYKAT_COMMIT,'source_url':f'https://github.com/YangLabHKUST/ST-CNABench/blob/{BENCH_COMMIT}/src/st_cnabench/model/tools_scripts/copykat/run_copykat.R','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None,'license':'MIT benchmark wrapper; CopyKAT custom Copyright: nonprofit research/education or evaluation only; redistribution requires written approval','information_tier':'expression with supplied-reference option','unsupported_outputs':['WGD history','allele copy','phylogeny','clone count'],'rscript':str(binary.resolve()) if binary.is_file() else None,'r_library':r_library,'input_dir':str(matrix),'deviations':['Fresh minimal R driver preserves inspected copykat call, omits fixed-K cutree and RDS input. Outputs remain CopyKAT native units.','genome=hg20 denotes CopyKAT human hg38 bins, as documented in upstream README.']}

def run_baseline(root: str | Path,*,rscript: str | None=None,r_library: str | None=None,allow_local_execution: bool=False,timeout: float=600) -> dict:
    root=Path(root).resolve(); info=inspect_baseline(root,rscript,r_library)
    output=root/'runs'/'external_copykat'; output.mkdir(parents=True,exist_ok=True)
    if info['status']=='blocked':
        (output/'status.json').write_text(json.dumps(info,indent=2),encoding='utf-8'); return info
    if not allow_local_execution:
        info.update(status='blocked',missing=['Explicit --allow-local-execution is required; this adapter runs a credential-filtered host R process, not a security sandbox.'])
        (output/'status.json').write_text(json.dumps(info,indent=2),encoding='utf-8'); return info
    workspace=output/'workspace'; workspace.mkdir(exist_ok=True)
    copied=workspace/'counts'; shutil.copytree(info['input_dir'],copied,dirs_exist_ok=True)
    # This is a locally authored adapter of the inspected call, not execution of a downloaded script.
    rdriver='''args <- commandArgs(trailingOnly=TRUE)
.libPaths(c(args[3], .libPaths()))
for (pkg in c("Seurat", "copykat", "data.table")) if (!requireNamespace(pkg, quietly=TRUE)) stop(paste("Missing approved dependency",pkg))
desc <- utils::packageDescription("copykat")
if (is.null(desc$RemoteSha) || desc$RemoteSha != "01924c0999bb660064da8d3e1561615ac6efb76f") stop("Approved CopyKAT package must record the inspected pinned RemoteSha; build environment separately")
setwd(args[2])
raw <- as.matrix(Seurat::Read10X(data.dir=args[1],gene.column=1))
res <- copykat::copykat(rawmat=raw,id.type="E",ngene.chr=5,win.size=25,sam.name="P6_vis_rep1",distance="euclidean",output.seg=FALSE,plot.genes=FALSE,genome="hg20",n.cores=1)
writeLines(capture.output(sessionInfo()),"R_session.txt")
writeLines("External CopyKAT finished; no independent accuracy or WGD claim.","completed.txt")
'''
    (workspace/'driver.R').write_text(rdriver,encoding='utf-8')
    bridge='''import os, subprocess, sys
from pathlib import Path
output=Path(sys.argv[1]); output.mkdir(exist_ok=True,parents=True)
command=[sys.argv[2],"--vanilla",str(Path(__file__).with_name("driver.R")),str(Path(__file__).with_name("counts")),str(output),sys.argv[3]]
subprocess.run(command,check=True,env=dict(os.environ),cwd=output)
'''
    (workspace/'bridge.py').write_text(bridge,encoding='utf-8')
    environments=EnvironmentRegistry(output/'environments.json')
    environments.register(active_host_environment('approved_copykat_bridge'))
    runner=JobRunner(output/'jobs',environments,allow_local_execution=True)
    job=runner.submit_job('approved_copykat_bridge',workspace,'bridge.py',['{output}',info['rscript'],str(Path(r_library).resolve())],['completed.txt','R_session.txt'],timeout=timeout)
    import time
    while job['status'] in ('queued','running'):
        time.sleep(.1); job=runner.get_job_status(job['id'])
    info.update(status=job['status'],job=job,inference_condition='reference_free',normal_reference_labels_used=False)
    (output/'status.json').write_text(json.dumps(info,indent=2),encoding='utf-8'); return info
