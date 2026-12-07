"""Measure a model-authored partition function before asking for full CNA/WGD integration."""
from collections import defaultdict
from hashlib import sha256
import ast
import json
from pathlib import Path
import zipfile
import tempfile

import numpy as np

from .artifact_storage import open_array_manifest
from .autonomous import check_candidate_code
from .execution import EnvironmentRegistry, EnvironmentSpec, JobRunner, validate_execution_limits
from .live import export_candidate_inputs
from .subclone_partition import _align, _partition_counts
from .util import write_json


TASK = """Write one Python function partition(obs) for blinded spatial tumour subclone discovery. Return two arrays aligned to input spot_ids: signed integer clone labels (-1 for background or unresolved, nonnegative arbitrary clone identities), and boolean normal_reference_mask. The observation is a dictionary of NumPy arrays. counts and count_mask have shape (spots,genes); coordinates is (spots,2) with spatial_valid_mask and section_ids; gene_to_bin maps genes to bin_chromosomes, with negative values for unmapped genes. The boolean reference_mask marks supplied normal spots or is entirely false. Gene intervals and optional image arrays can also be present. Negative labels must cover all accepted normal references. Handle missing data, constant blocks, and multiple sections. Return no clones when observations give insufficient evidence. Choose the number of groups from observations, without a fixed tumour clone count. Use numpy, scipy or sklearn only. Make this standalone source importable, without file, network or process operations. Do not access truth, scenario, family, seeds, run IDs, or special-case input sizes or encoded spot/gene identifiers.

Develop a population-level grouping experiment. In at least one proposal let within-section coordinates AND spatially denoised contiguous genomic RNA blocks both contribute to distances between spots before cutting groups. A many-column molecular block can drown out two coordinate columns even after each column is standardized. Show in code how each block influences distances, and how the automatic cut distinguishes several coherent populations from one normal tissue. Before committing to a cut, check that an additional group can win under your objective at the observed scale. Compare the total one-group fitting error with the per-group cost in the same units, and bound the largest possible improvement. A per-group cost greater than the entire baseline loss forces one group regardless of the memberships tried. Preserve a justified no-clone outcome on null tissue; an additional group must earn its place using observed evidence. The clinical observation contract has RNA, without allelic DNA measurements. Pooled gene-block corroboration can also occur in a transcriptional-only domain. Consider how to distinguish evidence for distinct sibling clone profiles from one shared spatial program. When marked normals are absent, provisional broad grouping may precede background inference. Decide the actual algorithms, thresholds, combination, calibration and speed tradeoffs yourself. Check both true matches and the number of predicted groups: many redundant fragments can recover some true identities while giving low precision. Separate the decision that a tissue lacks convincing CNA from the reassignment of members within a supported group. Keep the original memberships usable when independent evidence supports a proposed group. Aggregate development results describe a failure to investigate. When testing an early molecular veto, also develop a genuine alternative in which whole-specimen or regional tumour evidence and fine spatial membership are separate decisions. A weak sibling-specific RNA contrast need not prevent the program from ever proposing the provisional population boundary. Compare the actual positive memberships and negative calls rather than loosening all filters together. For your own revisions to see where matches are lost, add a module-level no-op def report_membership(name, labels): pass. Call it with "proposed" and the complete spot-aligned preliminary labels before any molecular rejection, and with "confirmed" immediately before final reassignment. -1 is an unassigned spot. The development runner records those actual arrays and returns aggregate one-to-one matches and false groups to you. The normal standalone program sees a no-op. If the first method reaches no matches, test a materially different membership and tissue-confirmation decision in the next attempt. Respond with exactly one JSON object with string fields method, source. This is a focused research module; the ordinary candidate must subsequently integrate its reference and memberships consistently with CNA and WGD before any qualification."""

DRIVER = '''import argparse
from pathlib import Path
import numpy as np
import partition_head
from partition_head import partition

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as z:
        obs = {key: z[key] for key in z.files}
    size = len(obs["spot_ids"])
    stages = {}
    def report(name, values):
        if name in ("proposed","confirmed"):
            x = np.asarray(values)
            if x.shape == (size,) and x.dtype.kind == "i" and np.all(x >= -1):
                stages[name] = x.astype(np.int64, copy=True)
    partition_head.report_membership = report
    labels, reference = partition(obs)
    np.savez(args.output, clone_labels=np.asarray(labels), normal_reference_mask=np.asarray(reference))
    for name, values in stages.items():
        path = Path(args.output).with_name("trace-" + name + ".npz")
        np.savez(path, clone_labels=values, normal_reference_mask=np.zeros(size, dtype=bool))

if __name__ == "__main__":
    main()
'''


def authored_response(out, response):
    text = response.text.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    item = json.loads(text)
    if set(item) != {'source','method'} or not all(isinstance(v,str) and v.strip() for v in item.values()):
        raise ValueError('Expected nonempty method and source strings')
    if len(item['source'].encode()) > 40000 or len(item['method']) > 3000:
        raise ValueError('Partition source or explanation exceeds artifact bound')
    text = item['source']
    module = ast.parse(text)
    heads = [f for f in module.body if isinstance(f,ast.FunctionDef) and f.name=='partition']
    if len(heads)!=1 or len(heads[0].args.args)!=1:
        raise ValueError('Expected one module-level partition(obs) function')
    path = Path(out)/'partition_head.py'
    path.write_bytes(text.encode())
    if not check_candidate_code(path)['passed']:
        raise ValueError('Invalid candidate source')
    return dict(origin='runtime_api_generated',method=item['method'],source_path=str(path),
                source_sha256=sha256(path.read_bytes()).hexdigest(),response_id=response.response_id,
                model=response.model,scope='membership-only research module')


def load_source(head):
    data=Path(head['source_path']).read_bytes()
    if head['origin']!='runtime_api_generated' or sha256(data).hexdigest()!=head['source_sha256']:
        raise ValueError('Partition module provenance mismatch')
    return data


def read_output(path, size):
    # Check the lengths before loading any untrusted NPY payload.
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32*size+16384:
        raise ValueError('Invalid membership artifact size')
    names={'clone_labels.npy','normal_reference_mask.npy'}
    with zipfile.ZipFile(path) as arc:
        items=arc.infolist()
        if len(items)!=2 or {z.filename for z in items}!=names or any(z.file_size>8*size+1024 for z in items):
            raise ValueError('Invalid membership archive members')
        for z in items:
            with arc.open(z) as stream:
                version=np.lib.format.read_magic(stream)
                if version!=(1,0):
                    raise ValueError('Expected a v1 NPY member')
                shape,_,dtype=np.lib.format.read_array_header_1_0(stream)
                if shape!=(size,) or dtype.kind!=('i' if z.filename=='clone_labels.npy' else 'b'):
                    raise ValueError('Membership axes or dtype differ')
    with np.load(path,allow_pickle=False) as ar:
        labels,normal=ar['clone_labels'],ar['normal_reference_mask']
    if np.any(labels < -1) or np.any(normal & (labels>=0)):
        raise ValueError('Clone and reference assignments overlap or use invalid labels')
    return labels,normal


def outcome_counts(truth, labels):
    pure=truth['pure_mask'].astype(bool)
    y=truth['clone_labels']
    called=np.unique(labels[labels>=0])
    counts=defaultdict(int)
    for clone in np.unique(y[pure & (y!=0)]):
        member=pure & (y==clone)
        size=int(member.sum())
        intersections=[int(np.count_nonzero(member & (labels==k))) for k in called]
        if 2*int(np.count_nonzero(member & (labels>=0))) < size:
            counts['insufficient_assigned_members']+=1
        elif 2*max(intersections,default=0) < size:
            counts['fragmented']+=1
        elif not any(2*i >= int(np.count_nonzero(pure & (member | (labels==k)))) for k,i in zip(called,intersections)):
            counts['mixed_with_other_spots']+=1
        else:
            counts['individually_reachable']+=1
    return dict(counts)


def prepare_reference_input(inputs, condition):
    """Keep the content-addressed public export intact when hiding donor markings."""
    with np.load(inputs, allow_pickle=False) as original:
        before = np.asarray(original['reference_mask'], dtype=bool)
        if condition.endswith('_inferred'):
            data = {k: original[k] for k in original.files}
            data['reference_mask'] = np.zeros_like(before)
        else:
            data = None
    if data is not None:
        # Exported inputs may be hard links to this campaign's immutable cache.
        # Replace this one directory entry only. The container sees one input.
        with tempfile.NamedTemporaryFile(dir=inputs.parent, suffix='.npz', delete=False) as f:
            private = Path(f.name)
        try:
            np.savez(private, **data)
            private.replace(inputs)
        finally:
            private.unlink(missing_ok=True)
    with np.load(inputs, allow_pickle=False) as ready:
        count = int(np.count_nonzero(ready['reference_mask']))
    supplied = condition == 'supplied' or condition.endswith('_supplied')
    if supplied != (count > 0):
        raise ValueError('Prepared reference markings disagree with the declared evaluation condition')
    return count


def stage_measurements(output_dir, size, truth):
    """Score optional intermediate labels separately from the deployed partition."""
    measured = {}
    for name in ('proposed', 'confirmed'):
        path = Path(output_dir)/('trace-'+name+'.npz')
        if not path.is_file():
            continue
        try:
            labels, unused = read_output(path, size)
        except (ValueError, OSError, EOFError, zipfile.BadZipFile):
            continue
        if unused.any():
            continue
        row = {'groups': int(len(np.unique(labels[labels>=0])))}
        if truth is not None:
            score = _partition_counts(truth, labels, unused)
            row.update(truth=int(score['truth']), matched=int(score['matched']))
        measured[name] = row
    return measured


def run_case(case, condition, source, out, image, limits, timeout):
    out=Path(out);out.mkdir()
    workspace=out/'workspace'
    inputs=export_candidate_inputs(case['observation_manifest'], workspace, io_contract='npz_multimodal_v2',
                                   output_resolution='bin', genes_per_bin=25)
    observed_reference_count=prepare_reference_input(inputs, condition)
    submitted_input_sha256=sha256(inputs.read_bytes()).hexdigest()
    (workspace/'partition_head.py').write_bytes(source)
    (workspace/'partition_driver.py').write_text(DRIVER)
    registry=EnvironmentRegistry(out/'environments.json')
    registry.register(EnvironmentSpec(id='partition-research',kind='docker',image=image,**validate_execution_limits(limits)))
    runner=JobRunner(out/'jobs',registry)
    job=runner.submit_job('partition-research',workspace,'partition_driver.py',
                          args=['--input','{workspace}/'+inputs.name,'--output','{output}/labels.npz'],
                          expected_artifacts=['labels.npz'],job_id='membership',timeout=timeout,measure_resources=True)
    artifact=out/'application.json'
    execution={'scope':'membership-only development', 'status':job['status'],'job':job,
               'candidate_sha256':sha256(source).hexdigest(),'image':image}
    write_json(artifact,execution)
    job=runner.wait_until_terminal(job['id'],observation_seconds=min(30,timeout+15))
    write_json(artifact,{**execution,'status':job['status'],'job':job})
    row={'status':job['status'],'job_id':job['id'],'elapsed_seconds':job.get('elapsed_seconds')}
    row['input_sha256']=sha256(inputs.read_bytes()).hexdigest()
    row['observed_reference_spots']=observed_reference_count
    if row['input_sha256']!=submitted_input_sha256:
        raise ValueError('Membership input changed during execution')
    row['observation_sha256']=sha256(Path(case['observation_manifest']).read_bytes()).hexdigest()
    row['module_sha256']=sha256(source).hexdigest()
    if job['status']!='completed':
        log=Path(job['log_path'])
        if log.is_file():
            lines=log.read_text(errors='replace').splitlines()
            row['error']=next((line[-280:] for line in reversed(lines) if 'Error:' in line),'Candidate execution failed')
        return row
    with np.load(inputs,allow_pickle=False) as obs:
        spot=obs['spot_ids']; supplies=obs['reference_mask'].astype(bool)
    try:
        labels,reference=read_output(Path(job['output_dir'])/'labels.npz',len(spot))
        if supplies.any() and (np.any(reference & ~supplies) or np.any(labels[supplies]>=0)):
            raise ValueError('Supplied normal spots entered a tumour clone or a new reference was asserted')
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as problem:
        return {**row,'status':'invalid_output','error':str(problem)[:280]}
    row.update(labels_sha256=sha256(labels.tobytes()).hexdigest(),reference_sha256=sha256(reference.tobytes()).hexdigest())
    row.update(status='scored',groups=int(len(np.unique(labels[labels>=0]))),truth=0,matched=0)
    truth=None
    if condition in ('supplied','inferred'):
        with open_array_manifest(case['truth_manifest']) as (_,t):
            truth={k:t[k] for k in ('clone_ids','wgd_clone')}
            for k in ('clone_labels','pure_mask'):
                truth[k]=_align(t['spot_ids'],t[k],spot)
            scores=_partition_counts(truth,labels,reference)
            row.update(truth=int(scores['truth']),matched=int(scores['matched']),failure_location=outcome_counts(truth,labels))
    row['membership_stages']=stage_measurements(job['output_dir'],len(spot),truth)
    return row


def measure(head, wgd_panel, cna_panel, out, image, limits, timeout, deadline=None):
    from .partition_pilot import examples
    positives,negatives=examples(wgd_panel,cna_panel)
    cases=[(c,c['reference_mode']) for c in positives]+[(c,c['scenario']+'_'+m) for c in negatives for m in ('supplied','inferred')]
    source=load_source(head)
    totals={key:dict(planned=0,scored=0,matched=0,truth=0,groups=0,called=0) for key in ('supplied','inferred','no_cna_supplied','no_cna_inferred','transcriptional_supplied','transcriptional_inferred')}
    stage_totals={key:{} for key in totals}
    reasons={key:defaultdict(int) for key in ('supplied','inferred')}
    errors=defaultdict(int)
    time_by_condition=defaultdict(list)
    for i,(c,key) in enumerate(cases):
        limit=timeout
        if deadline is not None:
            remaining=deadline.remaining()
            if remaining is not None:limit=min(timeout,max(1,int(remaining)))
        row=run_case(c,key,source,Path(out)/('case-'+str(i)),image,limits,limit)
        write_json(Path(out)/('receipt-'+str(i)+'.json'),row)
        aggregate=totals[key];aggregate['planned']+=1
        if row['status']=='scored':
            if row.get('elapsed_seconds') is not None:time_by_condition[key].append(float(row['elapsed_seconds']))
            aggregate['scored']+=1;aggregate['called']+=int(row['groups']>0)
            for field in ('groups','matched','truth'):aggregate[field]+=row[field]
            for name,metrics in row.get('membership_stages',{}).items():
                stage=stage_totals[key].setdefault(name,dict(cases=0,groups=0,truth=0,matched=0,called=0))
                stage['cases']+=1
                stage['called']+=int(metrics['groups']>0)
                for field in ('groups','truth','matched'):stage[field]+=metrics.get(field,0)
            for name,n in row.get('failure_location',{}).items():reasons[key][name]+=n
        else:
            errors[row.get('error') or row['status']]+=1
    return dict(scope='development only, membership and inferred reference, no CNA/WGD qualification',
                source_sha256=head['source_sha256'],measurement_root=str(Path(out).resolve()),results=totals,membership_stages=stage_totals,
                execution_seconds={k:dict(median=float(np.median(v)),maximum=max(v)) for k,v in time_by_condition.items()},failure_location={k:dict(v) for k,v in reasons.items()},errors=dict(errors))


GUIDANCE = """The two routes may perform a bounded membership-only development study before proposing the complete algorithm. A model-authored partition function and its measured counts are available to the builder when this study succeeds. Consider its source and precision, recall, negative calls and execution failures. A useful function can be incorporated into the full candidate. The full candidate must apply its own consistent normal calibration, CNA estimation, group membership and clone-level WGD readout. Verify measured modules through the normal CLI before crediting the complete algorithm. The study does not supply simulation truths or guarantee that any grouping should be retained."""

def score_study(result):
    rows=result['results']
    if any(r['planned']!=r['scored'] or r['planned']==0 for r in rows.values()):
        return None
    def f1(row):
        return 2*row['matched']/max(1,row['truth']+row['groups'])
    observed=[1-r['called']/r['planned'] for k,r in rows.items() if k not in ('supplied','inferred')]
    specificity=min(observed)
    a,b=f1(rows['supplied']),f1(rows['inferred'])
    return (a*(.5+.5*specificity),specificity,a,b)


def author(provider, out, prompt):
    from .workers import _worker_request
    response=_worker_request(provider,[{'role':'user','content':prompt}],
                              role='developer',instructions=TASK)
    out=Path(out)
    if response.tool_calls:
        return {'status':'invalid_source','error':'Expected one JSON text artifact'}
    (out/'model-response.txt').write_text(response.text)
    try:
        head=authored_response(out,response)
    except (TypeError,ValueError,SyntaxError) as exc:
        return {'status':'invalid_source','error':str(exc)[:400]}
    head.update(status='authored',response_text_sha256=sha256(response.text.encode()).hexdigest())
    return head


def study(route, tag, provider, stage, budget_for, wgd, cna, image, limits, timeout, deadline):
    if route not in ('parent','denovo'):
        raise ValueError('Unknown partition study route')
    trials=[]
    prior_error=None
    for number in (1,2,3):
        context={'scope':'blind membership development','route':route,
                 'goal':'Find genuine clone boundaries, especially with supplied normals. Test the inferred-normal case and negative tissue as well.'}
        if route=='parent':
            prior_path=Path(__file__).resolve().parents[1]/'evidence'/'objective-scale-development.json'
            context['parent_prior_evidence']=json.loads(prior_path.read_bytes())
            context['design_question']='How can a full-population cut resolve broad regions with weak but coherent differences, while preventing a shared regulatory signal from producing several tumour clones?'
        else:
            context['design_question']='How can a multiscale geometric and genomic representation decide which boundaries to keep, even when provisional reference estimates are uncertain?'
        if prior_error:
            context['source_submission_issue']=prior_error
        if trials:
            prior=trials[-1]
            context.update(previous_source=load_source(prior['head']).decode(),previous_scores=prior['score'],
                           task='Revise the actual partition function at the first observed failure. Keep successful membership boundaries when testing how to reject null tissue.')
        stage_name=tag+'-partition-module-'+str(number)
        budget=budget_for(stage_name)
        if budget is None:
            break
        prompt=json.dumps(context,ensure_ascii=False,allow_nan=False)
        def generate(out):
            with provider.role_budget('developer',**budget):
                return author(provider,out,prompt)
        head=stage(stage_name+'-source',{'scope':TASK,'prompt':prompt,'model':provider.model},generate)
        if head.get('status')!='authored':
            prior_error=head.get('error','Missing submitted source')
            continue
        if any(t['head']['source_sha256']==head['source_sha256'] for t in trials):
            prior_error='This source was already measured. Submit a different executable grouping or confirmation hypothesis.'
            continue
        score=stage(stage_name+'-scores',{'head':head['source_sha256'],'split':'development',
                                         'image':image,'scoring':'partition-only-v1'},
                    lambda out:measure(head,wgd,cna,out,image,limits,timeout,deadline))
        score=dict(score)
        storage=score.pop('measurement_root',None)
        trials.append({'head':head,'score':score,'measurement_root':storage})
        rank=score_study(score)
        if rank and rank[1]==1 and rank[2]>=.8 and rank[3]>=.7:
            break
    completed=[t for t in trials if score_study(t['score']) is not None and
               any(t['score']['results'][k]['matched'] for k in ('supplied','inferred'))]
    chosen=max(completed,key=lambda t:score_study(t['score'])) if completed else None
    return {'scope':'model-authored module, separate from full candidate',
            'chosen':chosen,'trials':[{'source_sha256':t['head']['source_sha256'],'method':t['head']['method'],'score':t['score']} for t in trials],
            'last_source_issue':prior_error}


def role_context(role, prompt, initial, result):
    if not result or role!='developer':
        return prompt,initial
    public={'scope':result['scope'],'trials':result['trials'],'last_source_issue':result['last_source_issue']}
    chosen=result['chosen']
    public['selected_module']=chosen['head']['source_sha256'] if chosen else None
    prompt+='\n'+GUIDANCE+'\nSource-bound module study (only development observations):\n'+json.dumps(public,allow_nan=False)
    if chosen:
        initial={**(initial or {}),'partition_study_source.py':load_source(chosen['head']).decode()}
        prompt+='\nRead partition_study_source.py. Incorporate and refit it in the one self-contained candidate.py when supported. The extra workspace file is not shipped in the ordinary candidate. Document differences between the measured module and the deployed estimator.'
    return prompt,initial



def same_memberships(left, right):
    """Require the same assigned spots and a bijection between arbitrary clone IDs."""
    left=np.asarray(left)
    right=np.asarray(right)
    if left.shape!=right.shape or not np.array_equal(left<0,right<0):
        return False
    assigned=left>=0
    pairs=np.column_stack((left[assigned],right[assigned]))
    return len(np.unique(pairs,axis=0))==len(np.unique(left[assigned]))==len(np.unique(right[assigned]))


def compare_full_output(chosen, cases, evaluated):
    if not chosen or not chosen.get('measurement_root'):
        return {}
    origin=Path(chosen['measurement_root'])
    by_id={r['case_id']:r for r in evaluated}
    comparisons={}
    for i,c in enumerate(cases):
        mode=c['reference_mode']
        summary=comparisons.setdefault(mode,dict(planned=0,compared=0,identical_partitions=0,
                reference_masks_changed=0,spots_entering_or_leaving_groups=0,module_matches=0,full_candidate_matches=0,truth=0))
        summary['planned']+=1
        result=by_id[c['id']];app=result['application']
        row=json.loads((origin/('receipt-'+str(i)+'.json')).read_bytes())
        if row['status']!='scored' or result['score']['status']!='evaluated':
            continue
        if row['module_sha256']!=chosen['head']['source_sha256'] or row['observation_sha256']!=app['observation_manifest_sha256']:
            raise ValueError('Cannot compare partition measurements with different source or observation')
        folder=origin/('case-'+str(i))
        native=json.loads((folder/'application.json').read_bytes())
        with np.load(folder/'workspace/input.npz',allow_pickle=False) as obs:
            ids=obs['spot_ids']
        labels,normal=read_output(Path(native['job']['output_dir'])/'labels.npz',len(ids))
        if row['labels_sha256']!=sha256(labels.tobytes()).hexdigest() or row['reference_sha256']!=sha256(normal.tobytes()).hexdigest():
            raise ValueError('Measured module assignments changed after scoring')
        with open_array_manifest(app['prediction']) as (_,pred):
            deployed=_align(pred['spot_ids'],pred['clone_labels'],ids)
            refs=_align(pred['spot_ids'],pred['normal_reference_mask'],ids)
        summary['compared']+=1
        summary['identical_partitions']+=int(same_memberships(labels,deployed))
        summary['reference_masks_changed']+=int(not np.array_equal(normal,refs))
        summary['spots_entering_or_leaving_groups']+=int(np.count_nonzero((labels>=0)!=(deployed>=0)))
        summary['module_matches']+=row['matched'];summary['full_candidate_matches']+=result['score']['matched_clones']
        summary['truth']+=int(row['truth'])
    return {'scope':'same observed spot axes, paired module vs full CLI, label names ignored',
            'module':chosen['head']['source_sha256'],'by_reference':comparisons}
