"""Versioned subclone historical-WGD task; canonical CNA science remains unchanged."""
from pathlib import Path
import copy, hashlib, json
import numpy as np

VERSION = 'joint-cna-wgd-subclone-v2'
PANEL_KIND = 'joint_wgd_subclone_panel_v3'
PANEL_RECIPES = {
 'development': {'id': 'compact-development-v1', 'scenarios': ['mixed']},
 'evaluation': {'id': 'full-qualification-v2', 'scenarios': ['cna','mixed','low_depth']},
}

def panel_recipe(split):
 if split not in PANEL_RECIPES:raise ValueError('Explicit development/evaluation split required')
 return copy.deepcopy(PANEL_RECIPES[split])

POLICY = {
    'version': VERSION, 'target_unit': 'clone',
    'target': 'historical WGD in each inferred tumor subclone ancestry',
    'clone_coverage_min': .75, 'class_coverage_min': .75,
    'clone_match_iou_min': .5, 'clone_match_precision_min': .75,
    'auroc_min': .65, 'balanced_accuracy_min': .60, 'brier_max': .25,
    'ambiguity_probability_band': [.35,.65], 'ambiguity_uncertain_fraction_min': .90,
    'paired_probability_atol': 1e-6,
    'cna_selection_weight': .8, 'wgd_selection_weight': .2,
    'reference_policy': 'One shared normal_reference_mask and fitted calibration for CNA and WGD; supplied or inferred once from allowed observations.',
    'matching': 'Evaluator-only one-to-one maximum-IoU matching on prespecified pure spots (>=0.8); includes normal spots in false-positive unions; missing clones remain in coverage denominator.',
    'copykat_comparison': 'not_applicable_no_historical_WGD_output',
    'scope': 'Model-conditional simulation agreement, not unique biological identification. Clones, sections and paired reference conditions are dependent. No real WGD ground truth.'}
CONTRACT = """
JOINT CNA + WGD TASK:
Emit relative CNA under the existing host-owned bin contract, plus historical WGD
probabilities for inferred tumor subclones. Do NOT emit spot-level WGD probabilities
or burdens. Do NOT emit wgd_section_ids or a section-level wgd_score.
Required additional NPZ fields:
  clone_labels: integer array (n_spots,), inferred tumor subclone ID per spot;
                -1 means normal, mixed/unresolved or unassigned. These are clone
                assignments used to identify groups, NOT spot-level WGD output.
  wgd_clone_ids: unique nonnegative integer array (K,), one ID per inferred tumor
                 subclone; every ID must occur in clone_labels, and every label
                 other than -1 must have exactly one WGD row. IDs are local to this
                 input, shared across its sections where supported by CNA evidence.
  wgd_score: floating array (K,), probability of a historical WGD event in that
             subclone's ancestry; NaN explicitly abstains, infinity is forbidden.
  normal_reference_mask: boolean array (n_spots,), the ONE normal-spot set used
                         by both CNA and WGD branches.
Clone IDs must be inferred from allowed observations, never evaluator truth. Never
assume K=3 or use fixed clone labels. Clone membership should have CNA evidence,
not just expression-state clustering. If clone_profiles are emitted, retain the
existing clone_ids/profile contract and align these IDs to the same clone system.
When references are supplied, use that calibration for both branches; any removal
of contaminated references must be performed ONCE and shared. The used mask must
be a subset of supplied references; an empty set requires explicit WGD abstention. When references are absent, infer
normal spots ONCE, without hidden labels, and reuse that set and its fitted normal
profile in both branches. Do not independently select different reference sets.
Exclude used normal references from tumor clone assignments. If no normal spots
can be identified, emit an all-False used mask and abstain on WGD; document any
CNA-only virtual-reference fallback. Do not falsely label tumor as normal.
An empty clone table with all labels -1 is explicit unsupported clone inference;
it does not pass simulated clone coverage. Do not fabricate clones to avoid it.
Probability [0.35,0.65] is uncertain. WGD is lineage history, NOT mean ploidy,
cell cycle, aneuploidy or library depth. Total RNA depth is independently drawn.
Shared normal references calibrate relative expression; they do not guarantee
absolute ploidy or historical WGD identifiability.
The parent route MUST add actual WGD inference when absent. De novo designs BOTH
tasks. Compare joint inference and separate/two-stage inference plus materially
different mechanisms; use one shared reference-calibration object in either case.
Only current approved RNA/genomic/spatial/H&E observation arrays may be used.
No private truth, clone counts, scenario/seed IDs, filenames, DNA or allelic diagnostics.
The evaluator matches inferred subclones to truth one-to-one using pure-spot overlap,
NOT WGD probabilities. Missed/merged clones lose coverage; spurious clones lose
matching precision. It scores clone probabilities directly, never max-per-section.
Development uses mixed-clone worlds; independent-seed final qualification additionally
requires pure-clone and low-depth worlds. Both retain all count families, WGD regimes,
reference pairs and exact-input ambiguity controls. Numeric gates are unchanged.
The panel tests absent, ancestral and branch-specific WGD, each with supplied and
hidden normal-reference labels on otherwise identical observations. Identical-input
opposite-history controls require identical inferred partitions/reference sets and
consistent uncertain probabilities or abstention. Clone ID renaming is immaterial.
Always-constant or always-abstaining output cannot pass. Preserve all existing CNA
gates. No CopyKAT WGD comparison or real-data WGD accuracy claim is permitted.
"""
ROLE_GUIDANCE = {
 'experiment_manager': 'Inspect actual parent WGD and clone support; implement the missing subclone module. Evaluate shared-reference and partial-WGD failures.',
 'idea_generator': 'Design subclone CNA/WGD outputs, shared normal-reference inference/calibration, identifiable evidence, matching limits and uncertainty.',
 'developer': 'Implement a single reference-selection/calibration function and pass its result to BOTH CNA and WGD; output the actual used mask. Implement subclone WGD, not spot or section probabilities.',
 'code_reviewer': 'Trace actual reference-selection/calibration dataflow into BOTH CNA and WGD branches; a claimed mask alone is not proof of shared use. Reject duplicated independent selection, unused diagnostics, fixed clone counts and scalar scores copied to clones.',
 'performance_analyst': 'Separate clone recovery, subclone WGD discrimination/calibration, supplied/inferred-reference performance and ambiguous-input behavior. Report CNA tradeoffs and no real WGD accuracy.'}

def worker_prompt(role,prompt):
 return prompt+'\n'+ROLE_GUIDANCE.get(role,'Assess subclone CNA/WGD with shared normal references.')+'\n'+CONTRACT+'\nFixed WGD policy:\n'+json.dumps(POLICY,sort_keys=True)

def contract(base):
 base=base.replace('No integer copy-state or historical WGD claim is justified.','CNA stays relative; historical WGD follows the explicit subclone contract.')
 base=base.replace('robust relative CNA estimation under transcriptional confounding','joint relative CNA and subclone historical WGD estimation')
 return base+'\n'+CONTRACT+'\nFixed WGD policy:\n'+json.dumps(POLICY)

def enabled(config):
 value=config.get('wgd_task')
 if value is None:return False
 if value!={'version':VERSION}:raise ValueError('WGD task policy is version-bound')
 return True

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False));return str(path)

def load_arrays(path):
 path=Path(path);meta=json.loads(path.read_text())
 with np.load(path.parent/meta['arrays_file'],allow_pickle=False) as arr:
  return meta,{k:arr[k] for k in arr.files}

def validate_arrays(obs,arr,meta):
 if meta.get('wgd_unit')!='clone':raise ValueError('WGD must declare clone unit')
 required={'wgd_clone_ids','wgd_score','clone_labels','normal_reference_mask'}
 if not required<=set(arr):raise ValueError('Missing subclone WGD or shared normal-reference fields')
 if 'wgd_section_ids' in arr:raise ValueError('Section WGD output is not part of the subclone contract')
 ids=np.asarray(arr['wgd_clone_ids']);score=np.asarray(arr['wgd_score']);labels=np.asarray(arr['clone_labels']);refs=np.asarray(arr['normal_reference_mask'])
 n=len(obs['spot_ids'])
 if ids.ndim!=1 or ids.dtype.kind not in 'iu' or (ids<0).any() or len(np.unique(ids))!=len(ids):raise ValueError('Unique nonnegative integer WGD clone IDs required')
 if labels.shape!=(n,) or labels.dtype.kind not in 'iu' or (labels < -1).any():raise ValueError('Invalid inferred clone assignments')
 if score.shape!=ids.shape or score.dtype.kind!='f' or np.isinf(score).any() or ((score[np.isfinite(score)]<0)|(score[np.isfinite(score)]>1)).any():raise ValueError('Invalid subclone WGD probabilities')
 if set(labels[labels!=-1].tolist())!=set(ids.tolist()):raise ValueError('WGD IDs must exactly cover inferred tumor clones')
 if refs.shape!=(n,) or refs.dtype!=np.dtype(bool):raise ValueError('Invalid shared normal-reference mask')
 supplied=np.asarray(obs['reference_mask'],bool)
 if supplied.any() and np.any(refs & ~supplied):raise ValueError('Shared supplied references must be a subset of the supplied mask')
 if np.any(labels[refs]!=-1):raise ValueError('Used normal references cannot be tumor clones')
 if not refs.any() and np.isfinite(score).any():raise ValueError('No identified normal references: WGD must abstain')
 return [{'clone_id':int(c),'probability':float(p) if np.isfinite(p) else None,
          'interpretation':'unsupported' if not np.isfinite(p) else 'uncertain' if .35<=p<=.65 else 'WGD_supported' if p>.65 else 'no_WGD_supported',
          'assigned_spots':int(np.sum(labels==c))} for c,p in zip(ids,score)]

def prediction(observation,prediction_manifest):
 from .artifact_storage import open_array_manifest
 observation=Path(observation);om=json.loads(observation.read_text())
 with np.load(observation.parent/om['arrays_file'],allow_pickle=False) as source:
  obs={k:source[k] for k in ['spot_ids','reference_mask']}
 with open_array_manifest(prediction_manifest) as (meta,arr):
  if meta.get('observation_id')!=om['id']:raise ValueError('WGD observation identity mismatch')
  if meta.get('observation_manifest_sha256') is not None and meta['observation_manifest_sha256']!=sha(observation):raise ValueError('WGD original observation manifest changed')
  if not {'wgd_score','wgd_clone_ids'}<=set(arr):return {'status':'unsupported','reason':'No subclone WGD module/output','clones':[]}
  rows=validate_arrays(obs,arr,meta)
  labels=np.asarray(arr['clone_labels']);refs=np.asarray(arr['normal_reference_mask'])
  # A signature is membership-based, invariant to arbitrary clone-ID renaming.
  groups=sorted((tuple(sorted(obs['spot_ids'][labels==row['clone_id']].astype(str).tolist())),row['probability']) for row in rows)
  partition=[{'members_sha256':hashlib.sha256(json.dumps(m).encode()).hexdigest(),'probability':p} for m,p in groups]
  return {'status':'valid','unit':'clone','clones':rows,'reference_mode':'supplied' if np.any(obs['reference_mask']) else 'inferred',
          'reference_spots':int(refs.sum()),'reference_sha256':hashlib.sha256(json.dumps(sorted(obs['spot_ids'][refs].astype(str).tolist())).encode()).hexdigest(),
          'partition':partition,'truth_available':False}

def match_truth(truth,pred=None):
 """Match by membership only, before looking at WGD scores. No oracle IDs in input."""
 from scipy.optimize import linear_sum_assignment
 y=np.asarray(truth['clone_labels']);pure=np.asarray(truth['pure_mask'],bool)
 true_ids=np.asarray(truth['clone_ids']);history=np.asarray(truth['wgd_clone'],bool)
 # Clone 0 is the known evaluator-only normal ancestor in both existing simulators.
 eligible=[int(c) for c in true_ids if c!=0 and np.any(pure&(y==c))]
 lookup={int(c):bool(w) for c,w in zip(true_ids,history)}
 result=[{'truth_clone_id':c,'truth':lookup[c],'predicted_clone_id':None,'match_iou':0.,'probability':None} for c in eligible]
 if pred is None:return result
 ids=np.asarray(pred['wgd_clone_ids']);labels=np.asarray(pred['clone_labels']);scores=np.asarray(pred['wgd_score'])
 if not len(ids) or not eligible:return result
 overlap=np.zeros((len(eligible),len(ids)))
 for i,c in enumerate(eligible):
  for j,p in enumerate(ids):
   a=pure&(y==c);b=pure&(labels==p);union=np.sum(a|b)
   overlap[i,j]=np.sum(a&b)/union if union else 0.
 ii,jj=linear_sum_assignment(-overlap)
 for i,j in zip(ii,jj):
  if overlap[i,j]>=POLICY['clone_match_iou_min']:
   result[i].update(predicted_clone_id=int(ids[j]),match_iou=float(overlap[i,j]),probability=float(scores[j]) if np.isfinite(scores[j]) else None)
 return result

REGIMES={'none':[], 'ancestral':[1], 'branch_2':[2], 'branch_3':[3]}

def prepare_panel(profile,output,*,seeds,split,spots=160):
 from .wgd_simulation import generate_human_world,generate_human_nonidentifiable_pair
 from .copykat_protocol import FAMILIES
 recipe=panel_recipe(split)
 if not seeds or len(set(seeds))!=len(seeds):raise ValueError('Explicit distinct seeds and split required')
 out=Path(output);out.mkdir(parents=True,exist_ok=False)
 cases=[]
 def add(world,cid,stratum,regime,group,ref):
  _,truth=load_arrays(world['truth_manifest'])
  cases.append({**world,'id':cid,'stratum':stratum,'wgd_regime':regime,'pair_group':group,'reference_mode':ref,
                'truth_targets':match_truth(truth)})
 for seed in seeds:
  for family in FAMILIES:
   for scenario in recipe['scenarios']:
    for regime,events in REGIMES.items():
     for ref in ['supplied','inferred']:
      cid=f'{seed}-{family}-{scenario}-{regime}-{ref}'
      world=generate_human_world(out/cid,profile,seed=seed,scenario=scenario,wgd_event_clones=events,family=family,split=split,n_spots=spots,n_sections=2,morphology='unrelated',supplied_reference=ref=='supplied')
      add(world,cid,'distributional',regime,f'{seed}-{family}-{scenario}-{regime}',ref)
   for ref in ['supplied','inferred']:
    group=f'{seed}-{family}-coupled-{ref}'
    worlds=generate_human_nonidentifiable_pair(out/group,profile,seed=seed,family=family,split=split,n_spots=spots,supplied_reference=ref=='supplied')
    for i,world in enumerate(worlds):add(world,group+f'-{i}','exact_input_ambiguity','none' if i==0 else 'ancestral',group,ref)
 for case in cases:
  for field in ['observation','truth']:
   path=Path(case[field+'_manifest']);meta=json.loads(path.read_text());case[field+'_sha256']=sha(path);case[field+'_arrays_sha256']=sha(path.parent/meta['arrays_file'])
 result={'kind':PANEL_KIND,'policy':POLICY,'status':'completed','split':split,'recipe':recipe,'seeds':seeds,'spots':spots,'cases':cases,'generator_sha256':sha(__file__),
         'independence':'World is the dependence unit. Clones nested; paired reference conditions and families share underlying biology.'}
 write(out/'manifest.json',result);return result

def verify_panel(panel):
 from .copykat_protocol import FAMILIES
 from .copykat_ambiguity import verify_pair
 if panel.get('kind')!=PANEL_KIND or panel.get('policy')!=POLICY:raise ValueError('WGD panel contract changed')
 recipe=panel_recipe(panel.get('split'))
 if panel.get('recipe')!=recipe or panel.get('generator_sha256')!=sha(__file__):raise ValueError('WGD panel recipe/source changed')
 if not panel.get('seeds') or len(set(panel['seeds']))!=len(panel['seeds']):raise ValueError('Distinct panel seeds required')
 expected={(s,f,q,r,m) for s in panel['seeds'] for f in FAMILIES for q in recipe['scenarios'] for r in REGIMES for m in ['supplied','inferred']}
 found=[];ambiguous={};reference_pairs={}
 for c in panel['cases']:
  for field in ['observation','truth']:
   path=Path(c[field+'_manifest']);meta=json.loads(path.read_text())
   if sha(path)!=c[field+'_sha256'] or sha(path.parent/meta['arrays_file'])!=c[field+'_arrays_sha256']:raise ValueError('WGD panel artifact changed')
  tm,t=load_arrays(c['truth_manifest'])
  if match_truth(t)!=c['truth_targets']:raise ValueError('WGD truth targets changed')
  om,o=load_arrays(c['observation_manifest'])
  if bool(o['reference_mask'].any())!=(c['reference_mode']=='supplied'):raise ValueError('Reference condition mismatch')
  if c['stratum']=='distributional':
   found.append((c['seed'],c['family'],c['scenario'],c['wgd_regime'],c['reference_mode']))
   if tm['wgd_event_clones']!=REGIMES[c['wgd_regime']]:raise ValueError('WGD lineage recipe mismatch')
   reference_pairs.setdefault(c['pair_group'],[]).append(c)
  elif c['stratum']=='exact_input_ambiguity':ambiguous.setdefault(c['pair_group'],[]).append(c)
  else:raise ValueError('Unknown WGD stratum')
 if len(found)!=len(expected) or set(found)!=expected or len({c['id'] for c in panel['cases']})!=len(panel['cases']):raise ValueError('Incomplete or duplicate WGD panel')
 expected_ambiguity={(s,f,m) for s in panel['seeds'] for f in FAMILIES for m in ['supplied','inferred']}
 observed_ambiguity=[]
 for group,pair in ambiguous.items():
  identities={(c['seed'],c['family'],c['reference_mode']) for c in pair}
  if len(identities)!=1 or len(pair)!=2 or {c['wgd_regime'] for c in pair}!={'none','ancestral'}:raise ValueError('Incomplete ambiguity identity')
  observed_ambiguity.extend(identities)
 if len(observed_ambiguity)!=len(expected_ambiguity) or set(observed_ambiguity)!=expected_ambiguity:raise ValueError('Missing ambiguity stratum')
 for pair in ambiguous.values():
  if len(pair)!=2:raise ValueError('Incomplete ambiguity pair')
  verify_pair(pair)
 for pair in reference_pairs.values():
  if len(pair)!=2 or {c['reference_mode'] for c in pair}!={'supplied','inferred'}:raise ValueError('Incomplete reference pair')
  _,a=load_arrays(pair[0]['observation_manifest']);_,b=load_arrays(pair[1]['observation_manifest'])
  if set(a)!=set(b) or any(not np.array_equal(a[k],b[k]) for k in a if k!='reference_mask'):raise ValueError('Reference pairing changed observations')
 return panel

def score_case(case,app):
 base={k:case[k] for k in ['id','seed','family','scenario','stratum','pair_group','reference_mode','wgd_regime']}
 _,truth=load_arrays(case['truth_manifest']);base.update(status='not_measured',clones=match_truth(truth),predicted_clones=0,matched_clones=0)
 if app.get('status')!='completed':return {**base,'reason':app.get('reason',app.get('status','unknown'))}
 try:
  pred=prediction(case['observation_manifest'],app['prediction'])
  if pred['status']!='valid':return {**base,'status':pred['status'],'reason':pred['reason']}
  from .artifact_storage import open_array_manifest
  with open_array_manifest(app['prediction']) as (_,arr):matched=match_truth(truth,arr)
  return {**base,'status':'evaluated','clones':matched,'predicted_clones':len(pred['clones']),
          'matched_clones':sum(x['predicted_clone_id'] is not None for x in matched),
          'partition':pred['partition'],'reference_sha256':pred['reference_sha256'],
          'prediction_manifest':app['prediction'],'prediction_manifest_sha256':sha(app['prediction'])}
 except (ValueError,KeyError,TypeError,OSError) as exc:return {**base,'status':'invalid_output','reason':str(exc)[:1000]}

def metrics_for(rows):
 from sklearn.metrics import roc_auc_score,balanced_accuracy_score
 targets=[(x,1/max(1,len(r['clones']))) for r in rows for x in r['clones']]
 valid=[(x,w) for x,w in targets if x['probability'] is not None]
 labels=[x['truth'] for x,w in valid];scores=[x['probability'] for x,w in valid];weights=[w for x,w in valid];both=len(set(labels))==2
 total=sum(w for x,w in targets);called=sum(weights)
 classes={str(v):sum(w for x,w in valid if x['truth']==v)/max(1e-20,sum(w for x,w in targets if x['truth']==v)) for v in [False,True]}
 pred=sum(r['predicted_clones'] for r in rows);matched=sum(r['matched_clones'] for r in rows)
 return {'clone_coverage':called/max(1e-20,total),'class_coverage':classes,
         'auroc':float(roc_auc_score(labels,scores,sample_weight=weights)) if both else None,
         'balanced_accuracy':float(balanced_accuracy_score(labels,np.asarray(scores)>=.5,sample_weight=weights)) if both else None,
         'brier':float(np.average((np.asarray(scores)-np.asarray(labels))**2,weights=weights)) if valid else None,
         'clone_match_precision':matched/max(1,pred),'clones_planned':len(targets),'clones_scored':len(valid),'worlds_planned':len(rows)}

def performance_checks(m):
 return {'coverage':m['clone_coverage']>=POLICY['clone_coverage_min'] and all(v>=POLICY['class_coverage_min'] for v in m['class_coverage'].values()),
         'clone_recovery':m['clone_match_precision']>=POLICY['clone_match_precision_min'],
         'discrimination':m['auroc'] is not None and m['auroc']>=POLICY['auroc_min'] and m['balanced_accuracy']>=POLICY['balanced_accuracy_min'],
         'calibration':m['brier'] is not None and m['brier']<=POLICY['brier_max']}

def aggregate(rows):
 regular=[r for r in rows if r['stratum']=='distributional'];metrics=metrics_for(regular)
 pairs={}
 for row in rows:
  if row['stratum']=='exact_input_ambiguity':pairs.setdefault(row['pair_group'],[]).append(row)
 consistent=[];uncertain=[]
 for pair in pairs.values():
  ok=len(pair)==2 and all(r['status']=='evaluated' for r in pair)
  if ok:
   a,b=pair;aa={x['members_sha256']:x['probability'] for x in a['partition']};bb={x['members_sha256']:x['probability'] for x in b['partition']}
   ok=a['reference_sha256']==b['reference_sha256'] and set(aa)==set(bb) and all((aa[k] is None and bb[k] is None) or (aa[k] is not None and bb[k] is not None and abs(aa[k]-bb[k])<=POLICY['paired_probability_atol']) for k in aa)
  consistent.append(ok)
  for r in pair:
   uncertain.extend(x['probability'] is None or .35<=x['probability']<=.65 for x in r.get('partition',[])) if r['status']=='evaluated' else uncertain.append(False)
   if r['status']=='evaluated' and not r.get('partition'):uncertain.append(True)
 metrics['ambiguous_pair_consistency']=bool(consistent) and all(consistent)
 metrics['ambiguous_uncertain_fraction']=sum(uncertain)/max(1,len(uncertain))
 checks=performance_checks(metrics)
 byref={mode:metrics_for([r for r in regular if r['reference_mode']==mode]) for mode in ['supplied','inferred']}
 partial=metrics_for([r for r in regular if r['wgd_regime'].startswith('branch_')])
 checks.update(output_contract=bool(rows) and all(r['status']=='evaluated' for r in rows),
               reference_conditions=all(all(performance_checks(m).values()) for m in byref.values()),
               partial_wgd=all(performance_checks(partial).values()),
               ambiguity=metrics['ambiguous_pair_consistency'] and metrics['ambiguous_uncertain_fraction']>=POLICY['ambiguity_uncertain_fraction_min'])
 return {'version':VERSION,'target_unit':'clone','status':'measured' if metrics['clones_scored'] else 'unsupported_or_unmeasured',
         'metrics':metrics,'by_reference':byref,'partial_wgd':partial,'checks':checks,'passed':all(checks.values()),'policy':POLICY,
         'cases':[{k:v for k,v in r.items() if k not in {'prediction_manifest','prediction_manifest_sha256','partition','reference_sha256'}} for r in rows]}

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
 from .artifact_storage import open_array_manifest
 rows=[]
 for sid,modes in real.get('applications',{}).items():
  for mode,app in modes.items():
   if app.get('status')!='completed':rows.append({'section':sid,'mode':mode,'status':'not_measured'});continue
   try:
    with open_array_manifest(app['prediction']) as (meta,arr):
     # The assembled manifest records the original observation path for validation.
     obs_path=meta.get('observation_manifest')
     if not obs_path:raise ValueError('Missing original observation binding for shared-reference validation')
    pred=prediction(obs_path,app['prediction'])
    rows.append({'section':sid,'mode':mode,**{k:v for k,v in pred.items() if k not in {'partition','reference_sha256'}}})
   except (ValueError,KeyError,TypeError,OSError) as exc:rows.append({'section':sid,'mode':mode,'status':'invalid_output','reason':str(exc)[:500]})
 return {'target_unit':'clone','output_contract':bool(rows) and all(r['status']=='valid' for r in rows),'sections':rows,
         'ground_truth_available':False,'accuracy':None,'scope':'Section entries contain subclone tables, not section WGD probabilities. Real hypotheses have no independent WGD truth.'}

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
 from .round_visualization import _plt,_worker_report_context,_report_initial_files
 import html
 plt=_plt();out=Path(output);fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
 rows=summary.get('cases',[]);regular=[c for r in rows if r['stratum']=='distributional' for c in r['clones']];ambiguous=[c for r in rows if r['stratum']=='exact_input_ambiguity' for c in r['clones']]
 for label,color in [(False,'#377eb8'),(True,'#e41a1c')]:
  values=[(i,r['probability']) for i,r in enumerate(regular) if r.get('truth') is label and r.get('probability') is not None]
  if values:axes[0,0].scatter([x[0] for x in values],[x[1] for x in values],s=16,color=color,label='WGD truth' if label else 'No-WGD truth')
 axes[0,0].axhspan(.35,.65,color='gray',alpha=.12);axes[0,0].axhline(.5,color='black',ls=':',lw=.6);axes[0,0].set(xlabel='Matched subclones (nested within worlds)',ylabel='Subclone WGD probability',ylim=(-.04,1.04),title='Simulation predictions vs historical truth')
 if axes[0,0].collections:axes[0,0].legend(fontsize=8)
 values=[r for r in regular if r.get('probability') is not None]
 axes[0,1].plot([0,1],[0,1],ls=':',color='gray')
 for lo,hi in zip(np.arange(0,1,.2),np.arange(.2,1.01,.2)):
  group=[r for r in values if lo<=r['probability']<=hi and (lo==0 or r['probability']>lo)]
  if group:axes[0,1].scatter(np.mean([r['probability'] for r in group]),np.mean([r['truth'] for r in group]),s=20+len(group)*3,color='#377eb8')
 axes[0,1].set(xlabel='Mean predicted probability',ylabel='Observed simulated WGD fraction',xlim=(0,1),ylim=(0,1),title='Calibration (descriptive, dependent worlds)')
 vals=[(i,r['probability']) for i,r in enumerate(ambiguous) if r.get('probability') is not None]
 if vals:axes[1,0].scatter([v[0] for v in vals],[v[1] for v in vals],s=18,color='#984ea3')
 axes[1,0].axhspan(.35,.65,color='gray',alpha=.15);axes[1,0].set(xlabel='Identical-input paired worlds; abstentions omitted',ylabel='Subclone WGD probability',ylim=(-.04,1.04),title='Ambiguity: must agree and remain uncertain')
 metrics=summary['metrics'];lines=['Historical WGD: simulation-only accuracy','CopyKAT WGD: not applicable','']+[k+': '+str(metrics.get(k)) for k in ['clone_coverage','class_coverage','auroc','balanced_accuracy','brier','ambiguous_pair_consistency','ambiguous_uncertain_fraction']]+['','WGD passed: '+str(summary['passed']),'CNA gate unchanged; combined pass requires both.','Real WGD has no independent truth.']
 axes[1,1].axis('off');axes[1,1].text(0,1,'\n'.join(lines),va='top',fontsize=9,wrap=True)
 fig.suptitle('CNA + WGD | '+str(kwargs['candidate_id']));target=out/'wgd-summary.png';fig.savefig(target,dpi=120);plt.close(fig)
 item={'id':'wgd-summary','type':'wgd','file':target.name,'sha256':sha(target),'title':'Subclone historical WGD and uncertainty',
 'method':'candidate','scope':'joint_wgd_subclone_panel_v2','comparison_key':'wgd-summary',
 'caption':'Subclone WGD probabilities after evaluator-only one-to-one clone matching. Clones, worlds and paired reference conditions are dependent. Missing predictions are not zeros. Identical observations require consistent uncertain scores. No CopyKAT WGD comparison or real WGD accuracy claim.'}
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
 report['worker_initial_files']=_report_initial_files(worker_context)
 return report


FROZEN_ASSET_KIND = 'frozen_wgd_subclone_assets_v1'

def file_sha(path):
 digest=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
 return digest.hexdigest()

def frozen_path(root,relative):
 from pathlib import PurePosixPath
 value=PurePosixPath(relative)
 if not relative or value.is_absolute() or '..' in value.parts or '\\' in relative:raise ValueError('Invalid frozen WGD relative path')
 path=Path(root).joinpath(*value.parts)
 if path.resolve()!=path.absolute() or not path.is_file():raise ValueError('Missing or indirect frozen WGD artifact')
 return path

def frozen_index(binding,profile):
 """Read-only admission: verify the bound catalog, source/profile and every asset byte."""
 if not isinstance(binding,dict) or set(binding)!={'manifest','sha256'}:raise ValueError('Frozen WGD asset binding required; generation at startup is disabled')
 path=Path(binding['manifest'])
 if not path.is_absolute() or path.resolve()!=path.absolute() or not path.is_file() or file_sha(path)!=binding['sha256']:raise ValueError('Frozen WGD catalog binding changed')
 catalog=json.loads(path.read_text());root=path.parent
 if catalog.get('kind')!=FROZEN_ASSET_KIND or catalog.get('status')!='sealed' or catalog.get('policy')!=POLICY:raise ValueError('Frozen WGD catalog contract changed')
 expected_sources={'wgd_task':Path(__file__),'wgd_simulation':Path(__file__).with_name('wgd_simulation.py')}
 if set(catalog.get('sources',{}))!={'wgd_task','wgd_simulation','reference_loader'}:raise ValueError('Incomplete WGD source provenance')
 for name,row in catalog['sources'].items():
  source=Path(row['path'])
  if (name in expected_sources and source!=expected_sources[name]) or source.resolve()!=source.absolute() or file_sha(source)!=row['sha256']:raise ValueError('Frozen WGD source changed')
 reference=catalog['reference'];profile=Path(profile).resolve()
 if Path(reference['root'])!=profile:raise ValueError('Frozen WGD reference profile mismatch')
 actual_profile={p.relative_to(profile).as_posix() for p in profile.rglob('*') if p.is_file()}
 if actual_profile!=set(reference['files']):raise ValueError('Frozen WGD reference inventory changed')
 for relative,digest in reference['files'].items():
  if file_sha(frozen_path(profile,relative))!=digest:raise ValueError('Frozen WGD reference bytes changed')
 actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=path}
 if actual!=set(catalog['files']):raise ValueError('Frozen WGD asset inventory changed')
 for relative,digest in catalog['files'].items():
  if file_sha(frozen_path(root,relative))!=digest:raise ValueError('Frozen WGD asset bytes changed: '+relative)
 if set(catalog.get('panels',{}))!={'development','qualification_parent','qualification_denovo'}:raise ValueError('Incomplete frozen WGD panel set')
 for key,row in catalog['panels'].items():
  panel_path=frozen_path(root,row['manifest'])
  if catalog['files'].get(row['manifest'])!=row['sha256']:raise ValueError('Frozen WGD panel manifest binding changed')
  panel=json.loads(panel_path.read_text());split='development' if key=='development' else 'evaluation'
  if panel['split']!=split or panel['recipe']!=panel_recipe(split) or panel['seeds']!=row['seeds'] or len(panel['cases'])!=row['cases'] or panel['spots']!=catalog['shape']['spots']:raise ValueError('Frozen WGD panel identity changed')
  for case in panel['cases']:
   if case['n_spots']!=catalog['shape']['spots'] or case['n_genes']!=catalog['shape']['genes']:raise ValueError('Frozen WGD case shape changed')
   for field in ['observation','truth']:
    cp=Path(case[field+'_manifest'])
    try:relative=cp.relative_to(root).as_posix()
    except ValueError:raise ValueError('Frozen WGD case escapes asset root') from None
    if catalog['files'].get(relative)!=case[field+'_sha256']:raise ValueError('Frozen WGD case manifest binding changed')
    cm=json.loads(frozen_path(root,relative).read_text());array=cp.parent/cm['arrays_file']
    try:relative_array=array.relative_to(root).as_posix()
    except ValueError:raise ValueError('Frozen WGD array escapes asset root') from None
    if catalog['files'].get(relative_array)!=case[field+'_arrays_sha256']:raise ValueError('Frozen WGD case array binding changed')
 return catalog

def frozen_startup(config,profile,*,seeds,route,qualification_seed,spots=160):
 """Load both required panels before creating any provider or starting model work."""
 if route not in {'parent','denovo'}:raise ValueError('Explicit frozen WGD route required')
 binding=config.get('wgd_assets');catalog=frozen_index(binding,profile);root=Path(binding['manifest']).parent
 if catalog['shape']['spots']!=spots:raise ValueError('Frozen WGD spot count differs from the task')
 result={}
 for key,expected_seeds,name in [('development',list(seeds),'development'),('qualification_'+route,[qualification_seed],'qualification')]:
  row=catalog['panels'][key]
  if row['seeds']!=expected_seeds:raise ValueError('Frozen WGD seeds differ from the configured lane')
  path=frozen_path(root,row['manifest']);panel=json.loads(path.read_text());verify_panel(panel)
  result[name]={**panel,'frozen_asset':{'catalog':dict(binding),'panel_manifest':str(path),'panel_manifest_sha256':row['sha256'],'key':key}}
 return result

def record_frozen_panel(panel,output):
 """Record a pointer-rich manifest in a run; never generate or copy scientific arrays."""
 if 'frozen_asset' not in panel:raise ValueError('Frozen WGD panel required')
 write(Path(output)/'manifest.json',panel)
 return panel
