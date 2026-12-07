"""Immutable region-matched official CopyKAT comparison for supplemental HCC.

Native CopyKAT scores are never labeled log2. Compare PCC and directional AUC
on the same source GRCh37 gene/bin domain, then average regions within patients.
DNA, baseline arrays and identities remain host-only scoring inputs.
"""
from collections import defaultdict
from pathlib import Path
import json
import ast
import platform
import importlib
import sys
from importlib.metadata import version
import math

import numpy as np
import pandas as pd

from .autonomous_release import bound_file, arrays_path
from .artifact_storage import open_array_manifest
from .copykat_image_identity import checked_terminal_image, verify_proof
from .copykat_native import AXES, IMAGE
from .copykat_protocol import native_metrics
from .benchmark_grch37 import reference_bins, chromosome_info, load_total_copy, align_total_copy
from .observations import ObservationReader
from .real_benchmark import checked_facets_truth, upstream
from .execution import validate_execution_limits
from .util import read_json, write_json, sha256, stable_hash
from .supplemental_copykat_retry import checked_retry_timeout, check_retry_runtime_equivalence, selected_runs, validate_retry_plan, normalized_binds

KIND='supplemental_official_copykat_baseline_v1'
POLICY={'version':'supplemental-copykat-hra000437-v1','baseline':'official CopyKAT 1.2.5',
    'population':['HCC-1L','HCC-1T','CHC-1L','CHC-1T','HCC-3L','HCC-3T','HCC-4L','HCC-4T','ICC-1L'],
    'patient_count':5,'bin_size':100000,'genome_build':'GRCh37',
    'mean_delta_PCC_min':0.0,'mean_delta_Macro_AUC_min':0.0,
    'patient_PCC_drop_max':0.02,'patient_Macro_AUC_drop_max':0.02,
    'patient_Gain_AUC_drop_max':0.03,'patient_Loss_AUC_drop_max':0.03,
    'baseline_domain_coverage_required':1.0,'candidate_full_coverage_min':0.95,
    'aggregation':'Region-specific DNA scoring, equal regions within patient, equal five patients',
    'undefined_metrics':'fail closed; absent DNA class cannot be imputed',
    'primary_four_patient_gates':'unchanged',
    'truth_scope':'Same-region adjacent bulk DNA model estimates; development evidence, no spot DNA or WGD accuracy',
    'preregistered_before_new_candidate_evaluation':True}
METRICS=('PCC','Gain_AUC','Loss_AUC','Macro_AUC')
PATIENTS={region:('cHC-1' if region.startswith('CHC-1') else region[:-1]) for region in POLICY['population']}


# The official R jobs do not execute the evolving campaign/controller package.
# Pin the source/identity and scientific scoring dependencies that they do use;
# retain the original whole-package hash and every framework delta as provenance.
BASELINE_SCIENTIFIC_DEPENDENCIES=(
    'observations.py','benchmark_grch37.py','real_benchmark.py','copykat_protocol.py',
    'copykat_native.py','copykat_image_identity.py','sample_identity.py','gsa_hcc_identity.py',
    'spacna_hcc_observations.py','spacna_hcc_truth.py','zzh_hcc_expansion.py',
    'datasets.py','paths.py','util.py','evaluators/__init__.py','evaluators/common.py')

SOURCE_SCIENTIFIC_SYMBOLS={
    'contracts.py':('Record','GenomicInterval','ObservationManifest'),
    'autonomous_release.py':('bound_file',),
    'execution.py':('validate_execution_limits',)}
OFFICIAL_R_SHA256='b7e580b88d88ca7017a5262bad6b5459d06652110e73e336c821491ed001a808'
OFFICIAL_ARGV=['timeout','--signal=TERM','--kill-after=30s','21600s','Rscript','/input/run.R']
OFFICIAL_PARAMETERS={'id.type':'E','norm.cell.names':'','ngene.chr':5,'min.gene.per.cell':200,
    'LOW.DR':0.05,'UP.DR':0.1,'win.size':25,'KS.cut':0.1,'distance':'euclidean',
    'genome':'hg20','n.cores':2,'cell.line':'no','seed':20261014}
COORDINATE_POLICY='Official gene-ID scores re-associated to source GRCh37 Ensembl coordinates; official hg20 coordinates never relabeled'



def _scientific_runtime():
    return {'python':platform.python_version(),'libraries':{name:version(name)
        for name in ('numpy','pandas','scipy','scikit-learn','pyranges','h5py','pydantic')},
        'capture_scope':'freeze-time versions; prepare-time library source hashes unavailable'}


def _symbol_hashes(path,names):
    tree=ast.parse(Path(path).read_text())
    nodes={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    return {name:stable_hash(ast.dump(nodes[name],include_attributes=False)) for name in names}


def _verify_source_symbols(frozen,approval,source):
    bindings=approval.get('scientific_symbol_sources',{})
    if set(bindings)!=set(SOURCE_SCIENTIFIC_SYMBOLS):raise ValueError('Incomplete scientific symbol sources')
    result={}
    for name,symbols in SOURCE_SCIENTIFIC_SYMBOLS.items():
        original=_checked_binding(bindings[name])
        if sha256(original)!=frozen['evaluator_files'][name]:raise ValueError('Original scientific symbol source changed: '+name)
        before=_symbol_hashes(original,symbols);after=_symbol_hashes(source/name,symbols)
        if before!=after:raise ValueError('Frozen baseline scientific symbol changed: '+name)
        # ObservationManifest also depends on module imports/constants, not only its class body.
        if name=='contracts.py':
            def observation_contract_ast(path):
                tree=ast.parse(Path(path).read_text())
                tree.body=[n for n in tree.body if not isinstance(n,ast.ClassDef) or n.name!='PredictionBundle']
                return ast.dump(tree,include_attributes=False)
            if observation_contract_ast(original)!=observation_contract_ast(source/name):
                raise ValueError('Frozen baseline observation contract dependency changed')
        result[name]={'original_file':bindings[name],'symbols':before}
    return result


def _official_environment(run):
    binding=read_json(run/'container-image-binding.json')
    _,image_config=verify_proof(IMAGE,binding['proof'])
    entries=image_config['config']['Env']
    expected=dict(item.split('=',1) for item in entries)
    if len(entries)!=len(expected):raise ValueError('Ambiguous official image environment')
    expected.update({'HOME':'/tmp','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','R_GC_MEM_GROW':'0'})
    return expected


def _verify_upstream_file_set(source,metadata):
    expected={entry['path']:entry['sha256'] for entry in metadata['files'] if entry['path'].endswith('.py')}
    actual={str(path.relative_to(source)):sha256(path) for path in source.rglob('*.py')}
    if actual!=expected:raise ValueError('Pinned upstream Python source set or hashes changed')
    return expected


def _verify_loaded_upstream(source,expected):
    for name,module in list(sys.modules.items()):
        if name!='st_cnabench' and not name.startswith('st_cnabench.'):continue
        filename=getattr(module,'__file__',None)
        if not filename:
            spec=getattr(module,'__spec__',None);paths=list(getattr(module,'__path__',[]))
            canonical=source.resolve()/'src'/Path(*name.split('.'))
            relative=str(canonical.relative_to(source.resolve()))+'/'
            if (spec is None or spec.origin is not None or spec.has_location
                    or not isinstance(spec.loader,importlib.machinery.NamespaceLoader)
                    or paths!=[str(canonical)] or list(spec.submodule_search_locations or [])!=paths
                    or not any(path.startswith(relative) for path in expected)):
                raise ValueError('Unbound loaded upstream namespace module: '+name)
            continue
        path=Path(filename).resolve()
        if not path.is_relative_to(source.resolve()):raise ValueError('Foreign loaded upstream module: '+name)
        relative=str(path.relative_to(source.resolve()))
        if relative not in expected or sha256(path)!=expected[relative]:raise ValueError('Changed loaded upstream module: '+name)


def _verified_upstream(root):
    source=upstream(root);metadata=read_json(root/'data/st_cnabench/upstream.json')
    expected=_verify_upstream_file_set(source,metadata)
    importlib.import_module('st_cnabench.evaluate.utils.binning')
    _verify_loaded_upstream(source,expected)
    return {'metadata':bound_file(root/'data/st_cnabench/upstream.json'),'commit':metadata['commit'],
        'source_directory':str(source),'python_files':expected}


def _validate_frozen_upstream(binding):
    metadata=read_json(_checked_binding(binding['metadata']))
    source=Path(binding['source_directory']).resolve()
    if metadata['commit']!=binding['commit']:raise ValueError('Frozen upstream commit changed')
    expected=_verify_upstream_file_set(source,metadata)
    if expected!=binding['python_files']:raise ValueError('Frozen upstream source manifest changed')
    _verify_loaded_upstream(source,expected)


def _checked_scoring_root(root,upstream_binding):
    if bound_file(Path(root)/'data/st_cnabench/upstream.json')!=upstream_binding['metadata']:
        raise ValueError('Scoring root uses a different frozen upstream source')


def _scoring_input_dependencies():
    source=Path(__file__).parent
    return {'artifact_storage.py':{'sha256':sha256(source/'artifact_storage.py')},
        'supplemental_copykat_retry.py':{'sha256':sha256(source/'supplemental_copykat_retry.py')},
        'autonomous_release.py':{'symbols':_symbol_hashes(source/'autonomous_release.py',('arrays_path',))}}


def _checked_official_execution(run,protocol,terminal):
    timeout=checked_retry_timeout(run,protocol)
    argv=list(OFFICIAL_ARGV);argv[3]=str(timeout)+'s'
    if (protocol.get('parameters')!=OFFICIAL_PARAMETERS or protocol.get('copykat_version')!='1.2.5'
            or protocol.get('coordinate_policy')!=COORDINATE_POLICY or protocol.get('input_genome_build')!='GRCh37'
            or protocol.get('genome_argument')!='hg20' or protocol.get('reference_mode')!='official_auto'
            or protocol.get('image')!=IMAGE or protocol.get('resource_limits')!={'cpus':2,'memory':'24g','memory_swap':'24g','timeout_seconds':timeout}
            or sha256(run/'input/run.R')!=OFFICIAL_R_SHA256 or protocol['input_files'].get('run.R')!=OFFICIAL_R_SHA256):
        raise ValueError('Official CopyKAT frozen R source or parameters changed')
    config=terminal['Config'];host=terminal['HostConfig']
    env=config.get('Env',[]);actual_env=dict(item.split('=',1) for item in env)
    if len(env)!=len(actual_env) or actual_env!=_official_environment(run):
        raise ValueError('Official CopyKAT execution environment changed')
    if config.get('Cmd')!=argv or config.get('Entrypoint') is not None or config.get('WorkingDir')!='/work':
        raise ValueError('Official CopyKAT execution argv changed')
    if (normalized_binds(host.get('Binds'))!=sorted([str(run/'input')+':/input:ro',str(run/'output')+':/work'])
            or host.get('Mounts') or host.get('VolumesFrom')
            or host.get('NetworkMode')!='none' or host.get('ReadonlyRootfs') is not True
            or host.get('Privileged') is not False or host.get('Memory')!=24*1024**3
            or host.get('MemorySwap')!=24*1024**3 or host.get('NanoCpus')!=2*10**9):
        raise ValueError('Official CopyKAT inference isolation or resource bounds changed')
    mounts=sorted([(item.get('Type'),item.get('Source'),item.get('Destination'),item.get('RW'))
        for item in terminal.get('Mounts',[])],key=lambda row:str(row[2]))
    if mounts!=[('bind',str(run/'input'),'/input',False),('bind',str(run/'output'),'/work',True)]:
        raise ValueError('Official CopyKAT effective mounts changed')
    check_retry_runtime_equivalence(run,protocol,terminal)


def _verify_frozen_baseline_sources(frozen,approval):
    if stable_hash(frozen['protocol'])!=frozen.get('protocol_sha256'):
        raise ValueError('Frozen baseline source protocol changed')
    validate_execution_limits(frozen['protocol'].get('execution_limits'))
    for name,digest in frozen['files'].items():
        if sha256(Path(name))!=digest:raise ValueError('Frozen baseline source input changed: '+name)
    initial=frozen['evaluator_files']
    if stable_hash(initial)!=frozen['evaluator_code_sha256']:
        raise ValueError('Initial baseline preparation code binding changed')
    source=Path(__file__).parent
    current={str(p.relative_to(source)):sha256(p) for p in sorted(source.rglob('*.py'))}
    scientific={}
    for name in BASELINE_SCIENTIFIC_DEPENDENCIES:
        if name not in initial or current.get(name)!=initial[name]:
            raise ValueError('Frozen baseline scientific dependency changed: '+name)
        scientific[name]=initial[name]
    changed={name:{'preparation_sha256':initial.get(name),'freezing_sha256':current.get(name)}
        for name in sorted(set(initial)|set(current)) if initial.get(name)!=current.get(name)}
    allowed=approval.get('changes',{})
    if set(allowed)!=set(changed):raise ValueError('Unreviewed baseline package change or stale allowed change')
    for name,delta in changed.items():
        if (allowed[name].get('preparation_sha256')!=delta['preparation_sha256']
                or allowed[name].get('freezing_sha256')!=delta['freezing_sha256']
                or not isinstance(allowed[name].get('reason'),str) or not allowed[name]['reason'].strip()):
            raise ValueError('Unreviewed baseline package hash changed: '+name)
    symbols=_verify_source_symbols(frozen,approval,source)
    return {'scope':'Official R inference; all source bindings and initial scientific dependencies verified',
        'source_file_count':len(frozen['files']),'protocol_sha256':frozen['protocol_sha256'],
        'preparation_evaluator_code_sha256':frozen['evaluator_code_sha256'],
        'freezing_evaluator_code_sha256':stable_hash(current),
        'scientific_dependencies':scientific,'scientific_symbols':symbols,'other_python_code_changes':allowed,
        'generic_real_evaluator_validation':'unchanged'}


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def _metrics(frame,column):
    return native_metrics(frame.GT_Score.to_numpy(),frame.GT_Event.to_numpy(),frame[column].to_numpy())


def _checked_binding(binding):
    if not isinstance(binding,dict) or binding!=bound_file(binding['path']):raise ValueError('Supplemental CopyKAT artifact binding changed')
    return Path(binding['path'])


def _freeze_region(root,case,run,out):
    protocol=read_json(run/'protocol.json');terminal=read_json(run/'container-terminal.json')[0]
    _checked_official_execution(run,protocol,terminal)
    if (protocol['source_observation']!=case['observation'] or protocol['source_identity']!=case['identity']
            or protocol['observation_sha256']!=sha256(case['observation']) or protocol['identity_sha256']!=sha256(case['identity'])
            or protocol['dataset_id']!=case['id'] or protocol['patient_id']!=case['patient_id']
            or protocol.get('reference_labels_given_to_inference') is not False or protocol.get('dna_given_to_inference') is not False):
        raise ValueError('CopyKAT source identity or inference isolation mismatch')
    for filename,digest in protocol['input_files'].items():
        if sha256(run/'input'/filename)!=digest:raise ValueError('CopyKAT input changed')
    checked_terminal_image(run,protocol,terminal['Image'],IMAGE)
    state=terminal['State']
    if state['Status']!='exited' or state['ExitCode']!=0 or state['OOMKilled'] or (run/'output/inference_completed.txt').read_text().strip()!='completed':
        raise ValueError('Official CopyKAT did not complete')
    files=list((run/'output').glob('*_copykat_raw_results_gene_by_cell.txt'))
    if len(files)!=1:raise ValueError('Expected one raw official gene score matrix')
    with ObservationReader(case['observation']) as reader:
        if reader.manifest['genome_build']!='GRCh37':raise ValueError('Supplemental baseline requires declared GRCh37')
        axes={key:reader.axes[key].copy() for key in AXES};reference=reader.axes['reference_mask'].copy();shape=reader.shape
    header=pd.read_csv(files[0],sep='\t',nrows=0).columns
    allrows=np.flatnonzero(np.isin(axes['spot_ids'].astype(str),header))
    rows=allrows[~reference[allrows]]
    if not len(rows):raise ValueError('CopyKAT retains no eligible non-reference spots')
    columns=axes['spot_ids'][rows].astype(str).tolist();gene_ids=[];means=[]
    for block in pd.read_csv(files[0],sep='\t',chunksize=256,usecols=['ensembl_gene_id',*columns]):
        values=block[columns].to_numpy(float)
        if not np.isfinite(values).all():raise ValueError('Nonfinite CopyKAT scores')
        gene_ids.extend(block.ensembl_gene_id.astype(str));means.extend(values.mean(axis=1))
    if not gene_ids or len(set(gene_ids))!=len(gene_ids):raise ValueError('Empty/duplicate CopyKAT gene IDs')
    cols=pd.Index(axes['gene_ids'].astype(str)).get_indexer(gene_ids)
    if (cols<0).any():raise ValueError('CopyKAT reported foreign gene IDs')
    profile=pd.DataFrame({'Chromosome':axes['chromosomes'][cols].astype(str),'Start':axes['starts'][cols],
        'End':axes['ends'][cols],'ID':axes['gene_ids'][cols],'CN_Score':means})
    declaration=next(e for e in case['evaluations'] if e['task']=='cna_profile')
    truth=Path(declaration['truth']);tm,truth_file=checked_facets_truth(truth,require_minor=False,supported_builds=('GRCh37',))
    if any(tm.get(k)!=case[v] for k,v in [('dataset_id','id'),('patient_id','patient_id'),('section_id','section_id')]):
        raise ValueError('Region-specific DNA identity mismatch')
    upstream(root);bins,ref=reference_bins(root,POLICY['bin_size']);info,_=chromosome_info(root)
    gt=load_total_copy(truth_file,info);gt=gt[gt.Chromosome.isin([str(x) for x in range(1,23)])]
    aligned=align_total_copy(gt,{'CopyKAT':profile},bins)['CN_Profile']
    if len(aligned)<2 or not aligned.BinID.is_unique:raise ValueError('Invalid fixed GRCh37 bins')
    metrics=_metrics(aligned,'CopyKAT_CN_Score')
    if not all(_finite(metrics[k]) for k in METRICS):raise ValueError('Undefined CopyKAT or DNA metrics; cannot freeze a passing baseline')
    out.mkdir(parents=True,exist_ok=False)
    profile.to_csv(out/'baseline_profile.tsv',sep='\t',index=False);gt.to_csv(out/'dna_profile.tsv',sep='\t',index=False)
    aligned.to_csv(out/'baseline_bins.tsv',sep='\t',index=False)
    np.savez_compressed(out/'domain.npz',rows=rows,cols=cols,reference_mask=reference,**axes)
    result={'dataset_id':case['id'],'patient_id':case['patient_id'],'section_id':case['section_id'],
        'observation':bound_file(case['observation']),'identity':bound_file(case['identity']),'truth':bound_file(truth),
        'truth_array':bound_file(truth_file),'protocol':bound_file(run/'protocol.json'),'terminal':bound_file(run/'container-terminal.json'),
        'image_binding':bound_file(run/'container-image-binding.json'),'official_raw':bound_file(files[0]),
        'CopyKAT':metrics,'input_shape':list(shape),'spots_eligible':int((~reference).sum()),'spots_retained':len(rows),
        'all_retained_spots':len(allrows),'genes_retained':len(cols),'bins':len(aligned),'reference':ref,
        'coordinate_policy':protocol['coordinate_policy'],
        'files':{name:bound_file(out/name) for name in ['baseline_profile.tsv','dna_profile.tsv','baseline_bins.tsv','domain.npz']}}
    write_json(out/'manifest.json',result);return bound_file(out/'manifest.json')


def freeze_supplemental_baseline(root,run_root,output,*,source_approval=None):
    root,run_root,output=map(lambda x:Path(x).resolve(),(root,run_root,output))
    preparation=read_json(run_root/'preparation.json');frozen=read_json(run_root/'source-frozen.json')
    if preparation['frozen_source_sha256']!=sha256(run_root/'source-frozen.json'):raise ValueError('Frozen source protocol changed')
    runs,retry_plan=selected_runs(run_root,preparation)
    approval_path=Path(source_approval).resolve() if source_approval is not None else run_root/'source-code-change-approval.json'
    approval=read_json(approval_path)
    if source_approval is not None:
        if (approval.get('source_frozen')!=bound_file(run_root/'source-frozen.json')
                or approval.get('previous_review')!=bound_file(run_root/'source-code-change-approval.json')):
            raise ValueError('Explicit supplemental approval must bind preserved preparation and prior approval')
    source_verification=_verify_frozen_baseline_sources(frozen,approval)
    upstream_path=(root/'data/st_cnabench/upstream.json').resolve()
    if frozen['files'].get(str(upstream_path))!=sha256(upstream_path):
        raise ValueError('Baseline root upstream metadata is not in original frozen sources')
    source_verification['upstream']=_verified_upstream(root)
    source_verification['scoring_input_dependencies']=_scoring_input_dependencies()
    if read_json(run_root/'acceptance-policy.json')!=POLICY:raise ValueError('Pre-registered policy changed')
    if preparation['acceptance_policy_sha256']!=sha256(run_root/'acceptance-policy.json'):raise ValueError('Pre-registered policy hash changed')
    cases=frozen['protocol']['datasets']
    if [c['id'] for c in cases]!=POLICY['population']:raise ValueError('Unexpected supplemental region population')
    if (output/'manifest.json').exists():
        existing,_=validate_supplemental_copykat(output/'manifest.json')
        if existing['frozen_source']!=bound_file(run_root/'source-frozen.json'):raise ValueError('Existing frozen baseline has a different source')
        return str(output/'manifest.json')
    output.mkdir(parents=True,exist_ok=True)
    producer=output/('freeze_implementation-'+sha256(__file__)[:16]+'.py')
    if not producer.exists():producer.write_bytes(Path(__file__).read_bytes())
    if sha256(producer)!=sha256(__file__):raise ValueError('Frozen producer snapshot changed')
    regions=[]
    for case,selection in zip(cases,runs):
        if case['id']!=selection['id']:raise ValueError('Baseline selection order differs')
        target=output/case['id'];attempt=0
        while target.exists():
            attempt+=1;target=output/(case['id']+'-attempt-'+str(attempt).zfill(3))
        regions.append(_freeze_region(root,case,Path(selection['run']),target))
    result={'kind':KIND,'status':'frozen','policy':POLICY,'policy_file':bound_file(run_root/'acceptance-policy.json'),
        'source_protocol':{'path':preparation['source_protocol'],'sha256':preparation['source_protocol_sha256']},
        'frozen_source':bound_file(run_root/'source-frozen.json'),'producer':bound_file(producer),'regions':regions,
        'source_verification':source_verification,'source_code_change_approval':bound_file(approval_path),
        'scientific_runtime':_scientific_runtime(),
        'candidate_measurements_used':False,'official_source_image':IMAGE}
    if retry_plan is not None:result['retry_plan']=retry_plan
    result['baseline_digest']=stable_hash(result);write_json(output/'manifest.json',result)
    return str(output/'manifest.json')


def validate_supplemental_copykat(baseline_manifest,prepared=None,*,compatibility_receipt=None):
    path=Path(baseline_manifest).resolve();meta=read_json(path)
    if meta.get('kind')!=KIND or meta.get('status')!='frozen' or meta.get('policy')!=POLICY:
        raise ValueError('Supplemental CopyKAT baseline or frozen policy is invalid')
    if meta.get('baseline_digest')!=stable_hash({k:v for k,v in meta.items() if k!='baseline_digest'}):raise ValueError('Supplemental baseline binding changed')
    if read_json(_checked_binding(meta['policy_file']))!=POLICY:raise ValueError('Supplemental policy file changed')
    _checked_binding(meta['source_protocol']);_checked_binding(meta['frozen_source']);_checked_binding(meta['producer'])
    approval=read_json(_checked_binding(meta['source_code_change_approval']))
    frozen=read_json(meta['frozen_source']['path']);source=Path(__file__).parent
    saved_receipt=(prepared or {}).get('supplemental_copykat',{}).get('compatibility_receipt')
    if saved_receipt is not None:
        if compatibility_receipt is not None and compatibility_receipt!=saved_receipt:
            raise ValueError('Prepared supplemental compatibility receipt differs')
        compatibility_receipt=saved_receipt
    if compatibility_receipt is None:
        if sha256(__file__)!=meta['producer']['sha256']:raise ValueError('Frozen supplemental scoring implementation changed')
        for name in BASELINE_SCIENTIFIC_DEPENDENCIES:
            if sha256(source/name)!=frozen['evaluator_files'][name]:raise ValueError('Frozen scientific scoring dependency changed: '+name)
        _verify_source_symbols(frozen,approval,source)
        if _scoring_input_dependencies()!=meta['source_verification']['scoring_input_dependencies']:
            raise ValueError('Frozen scoring input reader dependency changed')
    else:
        from .supplemental_copykat_compat import verify_compatibility_receipt
        verify_compatibility_receipt(compatibility_receipt,path,meta,source,sys.modules[__name__])
    _validate_frozen_upstream(meta['source_verification']['upstream'])
    if meta['scientific_runtime']!=_scientific_runtime():raise ValueError('Frozen baseline scientific library versions changed')
    retry=validate_retry_plan(_checked_binding(meta['retry_plan'])) if 'retry_plan' in meta else None
    expected_runs={row['id']:row['run'] for row in retry['selected_runs']} if retry else None
    regions=[]
    for binding in meta['regions']:
        region=read_json(_checked_binding(binding))
        for key in ('observation','identity','truth','truth_array','protocol','terminal','image_binding'):_checked_binding(region[key])
        for value in region['files'].values():_checked_binding(value)
        for filename,digest in region['reference']['evidence_files'].items():
            if sha256(filename)!=digest:raise ValueError('GRCh37 reference changed')
        protocol=read_json(region['protocol']['path']);terminal=read_json(region['terminal']['path'])[0]
        if expected_runs is not None and str(Path(region['protocol']['path']).parent)!=expected_runs.get(region['dataset_id']):
            raise ValueError('Frozen retry region selection differs')
        if ('retry_plan' in protocol)!=(retry is not None and region['dataset_id']=='HCC-3T'):
            raise ValueError('Frozen retry lineage is missing or applied to another region')
        _checked_official_execution(Path(region['protocol']['path']).parent,protocol,terminal)
        checked_terminal_image(Path(region['protocol']['path']).parent,protocol,terminal['Image'],IMAGE)
        if terminal['State']['ExitCode']!=0 or terminal['State']['OOMKilled']:raise ValueError('Invalid baseline terminal state')
        regions.append(region)
    if [r['dataset_id'] for r in regions]!=POLICY['population'] or len({r['patient_id'] for r in regions})!=POLICY['patient_count']:
        raise ValueError('Supplemental baseline patient/region population changed')
    if prepared is not None:
        if prepared['source_protocol']!=meta['source_protocol']:raise ValueError('Prepared/source supplemental protocol differs')
        if len(prepared['cases'])!=len(regions):raise ValueError('Prepared supplemental population differs')
        for case,region in zip(prepared['cases'],regions):
            if (case['id']!=region['dataset_id'] or case['patient_id']!=region['patient_id'] or case['section_id']!=region['section_id']
                or bound_file(case['source_observation'])!=region['observation'] or bound_file(case['identity'])!=region['identity']):
                raise ValueError('Prepared candidate input/source identity differs from baseline')
    return meta,regions


def prepare_supplemental_copykat(root,prepared,baseline_manifest,*,compatibility_receipt=None):
    meta,regions=validate_supplemental_copykat(baseline_manifest,prepared,
        **({'compatibility_receipt':compatibility_receipt} if compatibility_receipt is not None else {}))
    compatibility_receipt=compatibility_receipt or prepared.get('supplemental_copykat',{}).get('compatibility_receipt')
    _checked_scoring_root(root,meta['source_verification']['upstream'])
    return {'manifest':bound_file(baseline_manifest),'baseline_digest':meta['baseline_digest'],'policy':POLICY,
        'independent_patient_count':POLICY['patient_count'],'regions':len(regions),
        **({'compatibility_receipt':compatibility_receipt} if compatibility_receipt is not None else {})}


def _score_region(root,region,prediction):
    pm=read_json(prediction);om=read_json(region['observation']['path'])
    if (pm.get('signal_units')!='log2_relative_expression' or pm.get('observation_id')!=om['id']
        or pm.get('genome_build')!='GRCh37' or pm.get('interval_convention')!='0-based-half-open'):
        raise ValueError('Candidate identity or signal/coordinate semantics differ')
    arrays=arrays_path(prediction)
    if pm.get('arrays_sha256') and sha256(arrays)!=pm['arrays_sha256']:raise ValueError('Candidate arrays changed')
    with np.load(region['files']['domain.npz']['path'],allow_pickle=False) as domain,open_array_manifest(prediction) as (_,pred):
        for key in AXES:
            if not np.array_equal(domain[key],pred[key]):raise ValueError('Supplemental prediction axes differ: '+key)
        rows,cols=domain['rows'],domain['cols'];shape=tuple(region['input_shape'])
        from .binning import is_binned_prediction, validate_bin_axes, project_gene_block
        binned=is_binned_prediction(pm)
        if binned:validate_bin_axes(pred,pm.get('genes_per_bin',25))
        values=pred['relative_cna'];called=pred['callable_mask']
        output_shape=(shape[0],len(pred['bin_ids'])) if binned else shape
        if values.shape!=output_shape or called.shape!=output_shape or called.dtype!=bool:raise ValueError('Invalid prediction shape or mask')
        view={'relative_cna':values,'callable_mask':called,'gene_ids':pred['gene_ids'],'spot_ids':pred['spot_ids']}
        if binned:view['gene_to_bin']=pred['gene_to_bin']
        sums=np.zeros(len(cols),float);valid_entries=eligible_entries=0
        block_size=max(1,min(128,4_000_000//max(1,shape[1]))) if binned else 128
        with ObservationReader(region['observation']['path']) as source:
            for start in range(0,len(rows),block_size):
                rr=rows[start:start+block_size]
                if binned:
                    observed=np.stack([source.read_mask(int(row),int(row)+1)[0,cols] for row in rr])
                    vv,cc=project_gene_block(pm,view,rr,cols,count_mask=observed)
                else:cc=called[np.ix_(rr,cols)];vv=values[np.ix_(rr,cols)]
                if not cc.all() or not np.isfinite(vv).all():raise ValueError('Candidate drops or invalidates frozen CopyKAT domain')
                sums+=vv.sum(axis=0,dtype=np.float64)
            means=sums/len(rows)
            for start in range(0,shape[0],block_size):
                stop=min(start+block_size,shape[0]);eligible=source.read_mask(start,stop)&~source.axes['reference_mask'][start:stop,None]
                if binned:vv,cc=project_gene_block(pm,view,np.arange(start,stop),np.arange(shape[1]),count_mask=eligible)
                else:cc=called[start:stop]&eligible;vv=values[start:stop]
                if not np.isfinite(vv[cc]).all():raise ValueError('Nonfinite eligible candidate calls')
                valid_entries+=int(cc.sum());eligible_entries+=int(eligible.sum())
        if not eligible_entries:raise ValueError('Empty eligible input')
    profile=pd.read_csv(region['files']['baseline_profile.tsv']['path'],sep='\t',dtype={'Chromosome':str,'ID':str},float_precision='round_trip')
    candidate=profile.copy();candidate['CN_Score']=means
    gt=pd.read_csv(region['files']['dna_profile.tsv']['path'],sep='\t',dtype={'Chromosome':str},float_precision='round_trip')
    _verified_upstream(root);bins,_=reference_bins(root,POLICY['bin_size'])
    aligned=align_total_copy(gt,{'CopyKAT':profile,'Candidate':candidate},bins)['CN_Profile']
    frozen=pd.read_csv(region['files']['baseline_bins.tsv']['path'],sep='\t',dtype={'Chromosome':str},float_precision='round_trip')
    for key in ('BinID','Chromosome','Start','End','GT_Event'):
        if not np.array_equal(aligned[key],frozen[key]):raise ValueError('Candidate altered fixed DNA bin domain')
    for key in ('GT_Score','CopyKAT_CN_Score'):
        if not np.allclose(aligned[key],frozen[key],rtol=0,atol=1e-12):raise ValueError('Frozen reference score changed')
    baseline=_metrics(aligned,'CopyKAT_CN_Score')
    for key in METRICS:
        if not _finite(baseline[key]) or not math.isclose(baseline[key],region['CopyKAT'][key],rel_tol=0,abs_tol=1e-12):raise ValueError('Frozen baseline metric changed')
    return {'dataset_id':region['dataset_id'],'patient_id':region['patient_id'],'section_id':region['section_id'],
        'status':'completed','fixed_domain_verified':True,'domain_coverage':1.0,'full_coverage':valid_entries/eligible_entries,
        'candidate':_metrics(aligned,'Candidate_CN_Score'),'CopyKAT':baseline,'bins':len(aligned),
        'prediction':bound_file(prediction),'candidate_arrays_sha256':sha256(arrays),
        **({'output_resolution':'bin','genes_per_bin':pm.get('genes_per_bin',25),
            'scoring_space':'fixed_gene_reference_projection'} if binned else {})}


def assess_supplemental_copykat(rows,policy=None):
    policy=POLICY if policy is None else policy
    if policy!=POLICY:raise ValueError('Supplemental frozen acceptance policy changed')
    ids=[r.get('dataset_id') for r in rows]
    checks={'complete_regions':ids==POLICY['population'],
        'region_execution':bool(rows) and all(r.get('status')=='completed' for r in rows),
        'fixed_domain':bool(rows) and all(r.get('fixed_domain_verified') is True and r.get('domain_coverage')==1.0 for r in rows),
        'full_input_coverage':bool(rows) and all(_finite(r.get('full_coverage')) and r['full_coverage']>=POLICY['candidate_full_coverage_min'] for r in rows),
        'defined_metrics':bool(rows) and all(_finite(r.get(m,{}).get(k)) and (-1 if k=='PCC' else 0)<=r[m][k]<=1 for r in rows for m in ('candidate','CopyKAT') for k in METRICS),
        'source_patient_membership':bool(rows) and all(r.get('patient_id')==PATIENTS.get(r.get('dataset_id')) for r in rows)}
    checks['macro_auc_consistency']=checks['defined_metrics'] and all(math.isclose(r[m]['Macro_AUC'],(r[m]['Gain_AUC']+r[m]['Loss_AUC'])/2,abs_tol=1e-12) for r in rows for m in ('candidate','CopyKAT'))
    groups=defaultdict(list)
    for row in rows:groups[row.get('patient_id')].append(row)
    checks['five_patients']=len(groups)==POLICY['patient_count'] and None not in groups
    patients=[]
    for patient,group in sorted(groups.items(),key=lambda item:str(item[0])):
        result={'patient_id':patient,'regions':[r.get('dataset_id') for r in group]}
        for method in ('candidate','CopyKAT'):
            result[method]={key:float(np.mean([r[method][key] for r in group])) if all(_finite(r.get(method,{}).get(key)) for r in group) else None for key in METRICS}
        result['delta']={key:result['candidate'][key]-result['CopyKAT'][key] if all(_finite(result[m][key]) for m in ('candidate','CopyKAT')) else None for key in METRICS}
        for key in METRICS:
            checks[str(patient)+'_'+key+'_noninferiority']=_finite(result['delta'][key]) and result['delta'][key]>=-POLICY['patient_'+key+'_drop_max']-1e-12
        patients.append(result)
    means={key:float(np.mean([p['delta'][key] for p in patients])) if patients and all(_finite(p['delta'][key]) for p in patients) else None for key in METRICS}
    for key in ('PCC','Macro_AUC'):checks['mean_'+key+'_noninferiority']=_finite(means[key]) and means[key]>=POLICY['mean_delta_'+key+'_min']-1e-12
    return {'passed':all(checks.values()),'checks':checks,'patient_metrics':patients,'mean_deltas':means,
        'regions':rows,'policy':POLICY,'independent_patient_count':len(groups),'held_out_validation':False}


def score_supplemental_copykat(root,prepared,saved,baseline_manifest,output,*,compatibility_receipt=None):
    meta,regions=validate_supplemental_copykat(baseline_manifest,prepared,
        **({'compatibility_receipt':compatibility_receipt} if compatibility_receipt is not None else {}))
    compatibility_receipt=compatibility_receipt or prepared.get('supplemental_copykat',{}).get('compatibility_receipt')
    _checked_scoring_root(root,meta['source_verification']['upstream'])
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    rows=[];saved_rows=saved.get('rows',[])
    if (saved.get('prepared_sha256')!=prepared['prepared_sha256'] or [r['dataset_id'] for r in saved_rows]!=POLICY['population']):
        raise ValueError('Supplemental saved evaluation membership/binding differs')
    for region,saved_row in zip(regions,saved_rows):
        try:
            app=read_json(_checked_binding(saved_row['application']))
            if app.get('status')!='completed' or saved_row['summary'].get('scoring_status')!='completed':raise ValueError('Incomplete supplemental application')
            row=_score_region(root,region,app['prediction'])
        except (ValueError,KeyError,OSError) as exc:
            row={'dataset_id':region['dataset_id'],'patient_id':region['patient_id'],'section_id':region['section_id'],'status':'failed','error_type':type(exc).__name__,'error':str(exc)}
        rows.append(row)
    result=assess_supplemental_copykat(rows);result.update(baseline_manifest=bound_file(baseline_manifest),baseline_digest=meta['baseline_digest'],
        candidate_sha256=saved['candidate']['code_sha256'],prepared_sha256=prepared['prepared_sha256'])
    if compatibility_receipt is not None:result['compatibility_receipt']=compatibility_receipt
    write_json(output/'result.json',result);return result
