"""Explicit, source-bound CNA + section-level historical WGD extension.

CNA evaluators remain canonical. This module owns a separate, balanced simulation
subpanel, WGD output validation, fixed permissive gates, and diagnostic plots.
"""
from pathlib import Path
import json,hashlib,copy,math
import numpy as np

VERSION='joint-cna-wgd-v1'
POLICY={
 'version':VERSION,'target_unit':'section','target':'any contributing clone with a historical WGD event',
 'input_scope':'existing RNA, genomic axes, reference flags and H&E when available; no DNA or hidden truth',
 'world_coverage_min':.75,'class_coverage_min':.75,'auroc_min':.65,'balanced_accuracy_min':.60,'brier_max':.25,
 'ambiguity_probability_band':[.35,.65],'ambiguity_uncertain_fraction_min':.90,'paired_probability_atol':1e-6,
 'cna_selection_weight':.8,'wgd_selection_weight':.2,
 'copykat_comparison':'not_applicable_no_historical_WGD_output',
 'scope':'Model-conditional simulation agreement; RNA-only probabilities do not establish unique biological WGD history. No real WGD ground truth.'}
CONTRACT="""
JOINT CNA + WGD TASK (supersedes the previous CNA-only target, not the CNA output scale):
Every candidate must emit BOTH relative CNA and section-level historical WGD probability.
Keep relative_cna and callable_mask under the existing host-defined bin contract.
Also save wgd_section_ids=np.unique(input['section_ids']) as a one-dimensional string array
and wgd_score as a matching one-dimensional floating array. These are already approved
prediction fields. IDs must cover each input section exactly once. Scores are probabilities
in [0,1]; use np.nan for explicitly unsupported/abstaining sections. Never use infinity.
The target is presence of a historical WGD event in any contributing tumor ancestry in
that section, NOT current mean ploidy, chromosome gains, cell-cycle state, or read depth.
A probability in [0.35,0.65] is displayed as uncertain. Always emit the two WGD fields,
even when unsupported. Do not add custom output axes or unapproved status arrays.
The parent-improvement route MUST inspect actual parent source and measured WGD support:
if WGD output/inference is absent, ADD a real WGD inference module and document its
assumptions; carrying forward CNA-only code or only writing constant scores is insufficient.
The de novo route designs both outputs from the beginning. Joint latent inference and
separate/two-stage CNA + WGD inference are both allowed. Do not assume one is preferred.
Compare diverse mechanisms from available literature: integer-state/dosage-pattern models,
clone/section aggregation, generative mixture models, uncertainty-aware probabilistic models,
and jointly versus separately fitted CNA and WGD. Choose a testable mechanism, identify its
information requirements, then explore materially different mechanisms when observed evidence
warrants it. Do not simply keep changing one threshold. Do not suppress good CNA behavior
while adding WGD; preserve useful independent branches and report each task's tradeoff.
Only current approved observation arrays may be used. No truth, DNA/allelic measurements,
scenario names, seed IDs, filenames, reference labels as tumor truth, or hardcoded predictions.
Total RNA counts alone do not establish WGD: library depth is independently generated.
Some paired worlds have EXACTLY identical allowed inputs but opposite historical WGD truth.
For those, return the same uncertain probability or abstain, not confident contradictory claims.
For other worlds, assess distributional evidence under explicit assumptions rather than claim
universal identifiability. Always-abstaining/constant predictions fail WGD discrimination gates.
WGD uses a balanced simulator subpanel with separate, permissive fixed gates and no CopyKAT
WGD requirement. Original CNA/real-data gates remain authoritative. Distinguish per-task passes
from combined qualification. No real WGD accuracy claim is permitted without independent truth.
"""
ROLE_GUIDANCE={
 'experiment_manager':'Check parent WGD support first. Propose an actual WGD module if missing. Compare joint versus separate inference and at least two distinct mechanism families; select one falsifiable change using measured CNA/WGD tradeoffs. Broaden exploration after failed hypotheses; do not repeat unchanged failed mechanisms.',
 'idea_generator':'Design both CNA and historical WGD outputs. Compare at least one joint inference and one separate/two-stage alternative plus another distinct mechanism. Explain identifiability, nuisance variation, uncertainty, complexity and falsifiable tests.',
 'developer':'Implement both CNA and section-level WGD fields. Missing WGD in the parent is a required feature gap. Probability/uncertainty must depend on allowed evidence, not case IDs or a fixed answer. Keep robust CNA handling and exact bin/section axes. Include assumptions and rejection behavior in design.md.',
 'code_reviewer':'Audit BOTH tasks: exact WGD section alignment, float probabilities/NaN, meaningful inference versus placeholder, absence of label/depth shortcuts, handling of identical-input ambiguity, and preservation of CNA. Review either joint or separate inference on its evidence; do not impose a preferred architecture.',
 'performance_analyst':'Read WGD metrics and WGD plots together with CNA metrics. Separate missing-module/engineering failure, weak discrimination, calibration, abstention and exact-input ambiguity. Compare joint and separate inference hypotheses, identify concrete informative next tests, and never equate ploidy or RNA depth with historical WGD. Do not compare WGD against CopyKAT or claim real WGD accuracy.'}

def worker_prompt(role, prompt):
 """Carry public joint instructions without changing role-specific file contracts."""
 guidance=ROLE_GUIDANCE.get(role, "Assess both CNA and WGD under the fixed joint contract.")
 return prompt+'\n'+guidance+'\n'+CONTRACT+'\nFixed WGD policy:\n'+json.dumps(POLICY,sort_keys=True)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False));return str(p)
def enabled(config):
 value=config.get('wgd_task')
 if value is None:return False
 if value!={'version':VERSION}:raise ValueError('WGD task policy is version-bound; thresholds cannot be changed by candidate configuration')
 return True

def contract(base):
 # Remove the inherited categorical CNA-only output prohibition, retaining lack of ground truth.
 base=base.replace('No integer copy-state or historical WGD claim is justified.','CNA remains relative log2 expression, not absolute copy; WGD probabilities follow the joint task below.')
 base=base.replace('robust relative CNA estimation under transcriptional confounding','joint relative CNA and uncertainty-aware historical WGD estimation')
 return base+'\n'+CONTRACT+'\nFixed WGD policy:\n'+json.dumps(POLICY)

def prepare_panel(profile,output,*,seeds,split,spots=160):
 """Balanced paired biological worlds; never overwrite frozen CNA/CopyKAT panels."""
 from .simulation_human import generate_human_world,generate_human_nonidentifiable_pair
 from .copykat_protocol import FAMILIES
 out=Path(output);out.mkdir(parents=True,exist_ok=False)
 if split not in {'development','evaluation'} or not seeds or len(set(seeds))!=len(seeds):raise ValueError('Explicit distinct WGD seeds and split required')
 cases=[]
 for seed in seeds:
  for family in FAMILIES:
   for scenario in ['cna','mixed','low_depth']:
    for has_wgd in [False,True]:
     cid=f'{seed}-{family}-{scenario}-{int(has_wgd)}'
     world=generate_human_world(out/cid,profile,seed=seed,scenario=scenario,wgd_history=has_wgd,
       family=family,split=split,n_spots=spots,n_sections=2,morphology='unrelated')
     cases.append({**world,'id':cid,'stratum':'distributional','pair_group':f'{seed}-{family}-{scenario}'})
   worlds=generate_human_nonidentifiable_pair(out/f'{seed}-{family}-coupled',profile,seed=seed,
       family=family,split=split,n_spots=spots)
   for i,world in enumerate(worlds):cases.append({**world,'id':f'{seed}-{family}-coupled-{i}','stratum':'exact_input_ambiguity','pair_group':f'{seed}-{family}-coupled'})
 for case in cases:
  case['observation_sha256']=sha(case['observation_manifest']);case['truth_sha256']=sha(case['truth_manifest'])
  for field in ['observation','truth']:
   path=Path(case[field+'_manifest']);meta=json.loads(path.read_text());case[field+'_arrays_sha256']=sha(path.parent/meta['arrays_file'])
 result={'kind':'joint_wgd_simulation_panel_v1','policy':POLICY,'status':'completed','split':split,'seeds':seeds,'spots':spots,'cases':cases,
   'generator_sha256':sha(Path(__file__)), 'independence':'Sections nested in worlds; paired worlds share nuisance draws; families are simulator robustness checks, not independent clinical datasets.'}
 write(out/'manifest.json',result);return result

def verify_panel(panel):
 if panel.get('kind')!='joint_wgd_simulation_panel_v1' or panel.get('policy')!=POLICY:raise ValueError('WGD panel contract changed')
 from .copykat_protocol import FAMILIES
 expected={(s,f,q,w) for s in panel['seeds'] for f in FAMILIES for q in ['cna','mixed','low_depth'] for w in [False,True]}
 found=set();ids=[];ambiguous={}
 for c in panel['cases']:
  ids.append(c['id'])
  for field in ['observation','truth']:
   path=Path(c[field+'_manifest']);meta=json.loads(path.read_text())
   if sha(path)!=c[field+'_sha256'] or sha(path.parent/meta['arrays_file'])!=c[field+'_arrays_sha256']:raise ValueError('WGD panel artifact changed')
  with np.load(Path(c['truth_manifest']).parent/json.loads(Path(c['truth_manifest']).read_text())['arrays_file'],allow_pickle=False) as t:
   label=bool(np.any(t['wgd_section']))
  if c['stratum']=='distributional':found.add((c['seed'],c['family'],c['scenario'],label))
  else:ambiguous.setdefault(c['pair_group'],[]).append(c)
 if found!=expected or len(ids)!=len(set(ids)) or len(panel['cases'])!=len(expected)+len(panel['seeds'])*len(FAMILIES)*2:raise ValueError('Incomplete/duplicate WGD panel')
 for pair in ambiguous.values():
  if len(pair)!=2:raise ValueError('Incomplete ambiguity pair')
  from .copykat_ambiguity import verify_pair
  verify_pair(pair)
 if len(ambiguous)!=len(panel['seeds'])*len(FAMILIES):raise ValueError('Missing WGD ambiguity stratum')
 return panel

def prediction(observation,prediction_manifest):
 """Validate only WGD fields, without hiding an otherwise valid CNA result."""
 from .artifact_storage import open_array_manifest,npz_headers
 om=json.loads(Path(observation).read_text());op=Path(observation).parent/om['arrays_file']
 with np.load(op,allow_pickle=False) as obs:expected=np.unique(obs['section_ids']).astype(str)
 with open_array_manifest(prediction_manifest) as (pm,arr):
  if pm.get('observation_id')!=om['id'] or pm.get('wgd_unit')!='section':raise ValueError('WGD observation or unit mismatch')
  if not {'wgd_score','wgd_section_ids'}<=set(arr):return {'status':'unsupported','reason':'Candidate has no WGD module/output','sections':[]}
  score=np.asarray(arr['wgd_score']);ids=np.asarray(arr['wgd_section_ids'])
  if score.shape!=expected.shape or ids.shape!=expected.shape or ids.dtype.kind not in 'US':raise ValueError('WGD shape/type mismatch')
  if len(set(ids.astype(str)))!=len(ids) or set(ids.astype(str))!=set(expected):raise ValueError('WGD section IDs must match observed sections exactly')
  if not np.issubdtype(score.dtype,np.floating) or np.any(np.isinf(score)) or np.any((score[np.isfinite(score)]<0)|(score[np.isfinite(score)]>1)):raise ValueError('Invalid WGD probability')
  lookup=dict(zip(ids.astype(str),score.astype(float)))
  rows=[{'section_id':str(s),'probability':float(lookup[s]) if np.isfinite(lookup[s]) else None,
         'interpretation':'unsupported' if not np.isfinite(lookup[s]) else 'uncertain' if .35<=lookup[s]<=.65 else 'WGD_supported' if lookup[s]>.65 else 'no_WGD_supported'} for s in expected]
 return {'status':'valid','unit':'section','sections':rows,'truth_available':False}

def score_case(case,app):
 base={k:case[k] for k in ['id','seed','family','scenario','stratum','pair_group']};base['status']='not_measured'
 if app.get('status')!='completed':return {**base,'reason':app.get('reason',app.get('status','unknown'))}
 try:
  pred=prediction(case['observation_manifest'],app['prediction'])
  if pred['status']!='valid':return {**base,**pred}
  path=Path(case['truth_manifest']);meta=json.loads(path.read_text())
  with np.load(path.parent/meta['arrays_file'],allow_pickle=False) as truth:labels=dict(zip(truth['wgd_section_ids'].astype(str),truth['wgd_section'].astype(bool)))
  rows=[{**row,'truth':bool(labels[row['section_id']])} for row in pred['sections']]
  finite=[x['probability'] for x in rows if x['probability'] is not None]
  # A world is called only when every section has a probability; no favorable-section selection.
  score=max(finite) if len(finite)==len(rows) else None
  return {**base,'status':'evaluated','sections':rows,'world_truth':any(x['truth'] for x in rows),'world_score':score,
          'prediction_manifest':app['prediction'],'prediction_manifest_sha256':sha(app['prediction'])}
 except (ValueError,KeyError,TypeError,OSError) as exc:return {**base,'status':'invalid_output','reason':str(exc)[:1000]}

def aggregate(rows):
 from sklearn.metrics import roc_auc_score,balanced_accuracy_score
 regular=[x for x in rows if x['stratum']=='distributional'];valid=[x for x in regular if x.get('status')=='evaluated' and x.get('world_score') is not None]
 counts={str(label):sum(x.get('world_truth') is label for x in valid) for label in [False,True]}
 # The balanced generator fixes the denominator even if an application failed before truth readback.
 expected_per_class=len(regular)//2;coverage=len(valid)/max(1,len(regular));classes=[x['world_truth'] for x in valid];scores=[x['world_score'] for x in valid]
 both=len(set(classes))==2
 metrics={'world_coverage':coverage,'class_coverage':{k:v/max(1,expected_per_class) for k,v in counts.items()},
  'auroc':float(roc_auc_score(classes,scores)) if both else None,
  'balanced_accuracy':float(balanced_accuracy_score(classes,np.asarray(scores)>=.5)) if both else None,
  'brier':float(np.mean((np.asarray(scores)-np.asarray(classes))**2)) if valid else None,
  'worlds_planned':len(regular),'worlds_scored':len(valid),'seed_units':len({r['seed'] for r in rows})}
 pairs={}
 for row in rows:
  if row['stratum']=='exact_input_ambiguity':pairs.setdefault(row['pair_group'],[]).append(row)
 consistent=[];uncertain=[]
 for pair in pairs.values():
  ok=len(pair)==2 and all(x.get('status')=='evaluated' for x in pair)
  if ok:
   a={x['section_id']:x['probability'] for x in pair[0]['sections']};b={x['section_id']:x['probability'] for x in pair[1]['sections']}
   ok=set(a)==set(b) and all((a[k] is None and b[k] is None) or (a[k] is not None and b[k] is not None and abs(a[k]-b[k])<=POLICY['paired_probability_atol']) for k in a)
  consistent.append(ok)
  for row in pair:
   if row.get('status')=='evaluated':uncertain.extend(x['probability'] is None or .35<=x['probability']<=.65 for x in row['sections'])
   else:uncertain.append(False)
 metrics['ambiguous_pair_consistency']=bool(consistent) and all(consistent)
 metrics['ambiguous_uncertain_fraction']=sum(uncertain)/max(1,len(uncertain))
 checks={
 'output_contract':bool(rows) and all(x.get('status')=='evaluated' for x in rows),
 'coverage':coverage>=POLICY['world_coverage_min'] and all(v>=POLICY['class_coverage_min'] for v in metrics['class_coverage'].values()),
 'discrimination':both and metrics['auroc']>=POLICY['auroc_min'] and metrics['balanced_accuracy']>=POLICY['balanced_accuracy_min'],
 'calibration':metrics['brier'] is not None and metrics['brier']<=POLICY['brier_max'],
 'ambiguity':metrics['ambiguous_pair_consistency'] and metrics['ambiguous_uncertain_fraction']>=POLICY['ambiguity_uncertain_fraction_min']}
 return {'version':VERSION,'target_unit':'section','status':'measured' if valid else 'unsupported_or_unmeasured','metrics':metrics,'checks':checks,'passed':all(checks.values()),'policy':POLICY,
  'cases':[ {k:v for k,v in row.items() if k not in {'prediction_manifest','prediction_manifest_sha256','sections'}} for row in rows],
  'by_family':{f:{'worlds':sum(x['family']==f for x in regular),'scored':sum(x['family']==f for x in valid)} for f in sorted({x['family'] for x in rows})}}

def evaluate_panel(panel,candidate,output,*,image,limits,timeout,deadline=None,max_workers=1):
 from .autonomous_runtime import Journal
 from .real_execution import apply_candidate
 from .parallel_cases import bounded_map
 verify_panel(panel);out=Path(output);journal=Journal(out/'cases')
 def run(case):
  case_timeout=deadline.execution_timeout(timeout) if deadline else timeout
  def operation(at):
   app=apply_candidate(case['observation_manifest'],candidate,at/'application',image=image,timeout=case_timeout,execution_limits=limits)
   return {'case_id':case['id'],'application':app,'score':score_case(case,app),'timeout':case_timeout}
  return journal.stage(case['id'],{'case':case,'candidate':candidate,'image':image,'limits':limits,'timeout':case_timeout,'policy':POLICY},operation)
 results=bounded_map(panel['cases'],run,max_workers=max_workers,deadline=deadline,progress=lambda values:write(out/'partial.json',{'completed':len(values),'planned':len(panel['cases'])}))
 summary=aggregate([x['score'] for x in results]);result={'panel':panel,'candidate_sha256':candidate['code_sha256'],'results':results,'summary':summary}
 write(out/'result.json',result);return result

def real_summary(real):
 rows=[]
 for sid,modes in real.get('applications',{}).items():
  for mode,app in modes.items():
   if app.get('status')!='completed':rows.append({'section':sid,'mode':mode,'status':'not_measured'});continue
   try:
    # The application binds its exact observed input via the prediction axes. Load only WGD fields.
    from .artifact_storage import open_array_manifest
    with open_array_manifest(app['prediction']) as (meta,arr):
     expected=np.unique(arr['section_ids']).astype(str)
     if not {'wgd_score','wgd_section_ids'}<=set(arr):rows.append({'section':sid,'mode':mode,'status':'unsupported','reason':'No WGD output'});continue
     ids=np.asarray(arr['wgd_section_ids']);score=np.asarray(arr['wgd_score'])
     if ids.shape!=expected.shape or score.shape!=expected.shape or ids.dtype.kind not in 'US' or len(set(ids.astype(str)))!=len(ids) or set(ids.astype(str))!=set(expected):raise ValueError('Invalid WGD real section axes')
     if not np.issubdtype(score.dtype,np.floating) or np.isinf(score).any() or ((score[np.isfinite(score)]<0)|(score[np.isfinite(score)]>1)).any():raise ValueError('Invalid WGD real probabilities')
     rows.append({'section':sid,'mode':mode,'status':'valid','probabilities':[float(x) if np.isfinite(x) else None for x in score]})
   except (ValueError,KeyError,TypeError,OSError) as exc:rows.append({'section':sid,'mode':mode,'status':'invalid_output','reason':str(exc)[:500]})
 return {'output_contract':bool(rows) and all(x['status']=='valid' for x in rows),'sections':rows,'ground_truth_available':False,'accuracy':None,'scope':'Unvalidated historical WGD hypotheses on real RNA/H&E; unsupported output is allowed if explicitly NaN.'}

def apply_gate(gate,summary,real_output=None):
 result=copy.deepcopy(gate);result['cna_only_gate']=copy.deepcopy(gate)
 checks={'wgd_'+k:bool(v) for k,v in summary['checks'].items()}
 if real_output is not None:checks['wgd_real_output_contract']=real_output['output_contract']
 result['checks'].update(checks);result['wgd']=summary;result['qualified']=bool(gate.get('qualified')) and all(checks.values());return result

def joint_merit(gate,base):
 if not gate or 'wgd' not in gate:return base(gate)
 old=base(gate['cna_only_gate']);checks=[v for k,v in gate['checks'].items() if k.startswith('wgd_')]
 fraction=sum(v is True for v in checks)/max(1,len(checks))
 return (POLICY['cna_selection_weight']*old[0]+POLICY['wgd_selection_weight']*fraction,old[1])

def verify_saved(saved,candidate,*,image,limits,timeout):
 from .copykat_release import check_bounded_application
 from .autonomous_release import bound_file
 verify_panel(saved['panel'])
 if saved['candidate_sha256']!=candidate['code_sha256']:raise ValueError('WGD candidate identity changed')
 byid={r['case_id']:r for r in saved['results']}
 if len(byid)!=len(saved['results']) or set(byid)!={x['id'] for x in saved['panel']['cases']}:raise ValueError('WGD saved case coverage differs')
 rows=[]
 for case in saved['panel']['cases']:
  item=byid[case['id']];app=item['application']
  if type(item.get('timeout')) not in (int,float) or not 0<item['timeout']<=timeout:raise ValueError('WGD saved timeout exceeds frozen ceiling')
  check_bounded_application(app,{'candidate':candidate,'image':image,'execution_limits':limits,'timeout_seconds':item['timeout'],'observation_manifest':bound_file(case['observation_manifest'])})
  rows.append(score_case(case,app))
 actual=aggregate(rows)
 if actual!=saved['summary']:raise ValueError('WGD recomputed metrics differ from saved summary')
 return {'status':'verified' if actual['passed'] else 'rejected','summary':actual,'cases_recomputed':len(rows)}

def render_report(renderer,output,**kwargs):
 report=renderer(output,**kwargs)
 summary=(kwargs.get('feedback') or {}).get('wgd')
 if summary is None:return report
 from .round_visualization import _plt,_worker_report_context,_bounded_interpretation_context
 import html
 plt=_plt();out=Path(output);fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
 rows=summary.get('cases',[]);regular=[r for r in rows if r['stratum']=='distributional'];ambiguous=[r for r in rows if r['stratum']=='exact_input_ambiguity']
 for label,color in [(False,'#377eb8'),(True,'#e41a1c')]:
  values=[(i,r['world_score']) for i,r in enumerate(regular) if r.get('world_truth') is label and r.get('world_score') is not None]
  if values:axes[0,0].scatter([x[0] for x in values],[x[1] for x in values],s=16,color=color,label='WGD truth' if label else 'No-WGD truth')
 axes[0,0].axhspan(.35,.65,color='gray',alpha=.12);axes[0,0].axhline(.5,color='black',ls=':',lw=.6);axes[0,0].set(xlabel='Fixed world order (sections nested)',ylabel='Max section WGD probability',ylim=(-.04,1.04),title='Simulation predictions vs historical truth')
 if axes[0,0].collections:axes[0,0].legend(fontsize=8)
 values=[r for r in regular if r.get('world_score') is not None]
 axes[0,1].plot([0,1],[0,1],ls=':',color='gray')
 for lo,hi in zip(np.arange(0,1,.2),np.arange(.2,1.01,.2)):
  group=[r for r in values if lo<=r['world_score']<=hi and (lo==0 or r['world_score']>lo)]
  if group:axes[0,1].scatter(np.mean([r['world_score'] for r in group]),np.mean([r['world_truth'] for r in group]),s=20+len(group)*3,color='#377eb8')
 axes[0,1].set(xlabel='Mean predicted probability',ylabel='Observed simulated WGD fraction',xlim=(0,1),ylim=(0,1),title='Calibration (descriptive, dependent worlds)')
 vals=[(i,r['world_score']) for i,r in enumerate(ambiguous) if r.get('world_score') is not None]
 if vals:axes[1,0].scatter([v[0] for v in vals],[v[1] for v in vals],s=18,color='#984ea3')
 axes[1,0].axhspan(.35,.65,color='gray',alpha=.15);axes[1,0].set(xlabel='Identical-input paired worlds; abstentions omitted',ylabel='Max section WGD probability',ylim=(-.04,1.04),title='Ambiguity: must agree and remain uncertain')
 metrics=summary['metrics'];lines=['Historical WGD: simulation-only accuracy','CopyKAT WGD: not applicable','']+[k+': '+str(metrics.get(k)) for k in ['world_coverage','class_coverage','auroc','balanced_accuracy','brier','ambiguous_pair_consistency','ambiguous_uncertain_fraction']]+['','WGD passed: '+str(summary['passed']),'CNA gate unchanged; combined pass requires both.','Real WGD has no independent truth.']
 axes[1,1].axis('off');axes[1,1].text(0,1,'\n'.join(lines),va='top',fontsize=9,wrap=True)
 fig.suptitle('CNA + WGD | '+str(kwargs['candidate_id']));target=out/'wgd-summary.png';fig.savefig(target,dpi=120);plt.close(fig)
 item={'id':'wgd-summary','type':'wgd','file':target.name,'sha256':sha(target),'title':'Historical WGD simulation and uncertainty',
 'method':'candidate','scope':'joint_wgd_simulation_panel_v1','comparison_key':'wgd-summary',
 'caption':'Fixed balanced WGD worlds, with max section probability per world. Sections and paired worlds are not independent samples. Missing predictions are not zeros. Identical observations require consistent uncertain scores. No CopyKAT WGD comparison or real WGD accuracy claim.'}
 path=Path(report['manifest']);context=json.loads(path.read_text());context['figure_inventory'].append(item);context['measured_summary']['wgd']=summary
 context['measured_summary']['wgd_real']=(kwargs.get('feedback') or {}).get('wgd_real')
 context['metric_figures'].append(item)
 context['required_figures'].append({'case_id':'wgd-panel','type':'wgd','title':item['title'],'status':'rendered','required_for_selected_detail':True,'reason':'Fixed joint task diagnostics'})
 context['required_figure_status_counts']['rendered']=context['required_figure_status_counts'].get('rendered',0)+1
 context['limitations'].append(POLICY['scope']);write(path,context)
 page=Path(report['index_html']);markup='<section><h2>CNA + WGD</h2><figure><img src="wgd-summary.png" alt="Historical WGD diagnostics"/><figcaption>'+html.escape(item['caption'])+'</figcaption></figure><pre>'+html.escape(json.dumps({'metrics':metrics,'checks':summary['checks'],'real':context['measured_summary']['wgd_real']},indent=2))+'</pre></section>'
 page.write_text(page.read_text().replace('</body>',markup+'</body>'))
 report.update(manifest_sha256=sha(path),figures=len(context['figure_inventory']))
 worker_context=_worker_report_context({**context,'required_figures':[x for x in context['required_figures'] if x['type']!='wgd']})
 worker_context['wgd_figure_status']={'id':item['id'],'status':'rendered','required':True,'scope':POLICY['scope']}
 report['worker_initial_files']['report_context.json']=_bounded_interpretation_context(worker_context)
 return report
