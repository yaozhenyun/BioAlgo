"""Docker experiment execution and bounded aggregate feedback for CopyKAT search."""
from pathlib import Path
import json
import numpy as np
from .autonomous_runtime import Journal
from .copykat_native import score_simulation
from .copykat_protocol import FAMILIES, NEGATIVE_SCENARIOS
from .copykat_protocol import assess_campaign
from .real_execution import apply_candidate
from .campaign_evidence import mechanism_diagnostics, execution_summary, sanitize_mechanism_diagnostics
from .util import write_json,sha256,redact
from .parallel_cases import bounded_map


def evaluate_panel(root,panel,candidate,output,*,image,limits,timeout,deadline=None,max_workers=1):
    journal=Journal(Path(output)/'cases'); rows=[]
    def run_case(case):
        case_timeout=deadline.execution_timeout(timeout) if deadline is not None else timeout
        def execute(out,case=case):
            app=apply_candidate(case['observation_manifest'],candidate,out/'application',image=image,
                                timeout=case_timeout,execution_limits=limits)
            row={'seed':case['seed'],'family':case['family'],'scenario':case['scenario'],
                 'observation_manifest':case['observation_manifest'],'truth_manifest':case['truth_manifest'],
                 'baseline':case['baseline'],'application':app,
                 'mechanism_diagnostics':mechanism_diagnostics(app),
                 'execution_summary':execution_summary(app)}
            if app['status']!='completed':
                row.update(failure=app.get('reason',app['status']))
            else:
                row['prediction']=app['prediction']
                try: row.update(score_simulation(case['observation_manifest'],case['truth_manifest'],app['prediction'],case['baseline']))
                except (ValueError,KeyError) as exc: row['failure']='Scoring/input contract: '+redact(exc)
            return row
        return journal.stage(case['id'],{'candidate':candidate,'case':case,'image':image,'limits':limits,'timeout':case_timeout},execute)
    rows=bounded_map(panel['cases'],run_case,max_workers=max_workers,deadline=deadline,
        progress=lambda partial:write_json(Path(output)/'rows.json',partial))
    return {'rows':rows,'seeds':panel['seeds'],'split':panel['split']}


def aggregate_feedback(rows):
    """Never include truth arrays, per-locus scores, paths or patient raw logs."""
    result=[]
    for family in FAMILIES:
        family_rows=[r for r in rows if r['family']==family]
        for scenario in dict.fromkeys(r['scenario'] for r in family_rows):
            subset=[r for r in family_rows if r['scenario']==scenario]
            metrics={}
            for method in ('candidate','CopyKAT'):
                metrics[method]={}
                for name in ('PCC','Gain_AUC','Loss_AUC','Macro_AUC'):
                    values=[r.get(method,{}).get(name) for r in subset]
                    valid=[v for v in values if isinstance(v,(int,float)) and not isinstance(v,bool) and np.isfinite(v)]
                    metrics[method][name]={'mean':float(np.mean(valid)) if valid else None,'defined':len(valid),'planned':len(subset)}
            result.append({'family':family,'scenario':scenario,'metrics':metrics,
                'failures':[r['failure'] for r in subset if r.get('failure')],
                'mechanism_diagnostics':[{'seed':r['seed'],**sanitize_mechanism_diagnostics(r.get('mechanism_diagnostics'))} for r in subset],
                'execution_summaries':[{'seed':r['seed'],**execution_summary(r.get('application',{}))} for r in subset],
                'coverage':[r.get('full_coverage') for r in subset],
                'negative_rmse':[r.get('negative_rmse') for r in subset] if scenario in NEGATIVE_SCENARIOS else [],
                'negative_altered_fraction':[r.get('negative_altered_fraction') for r in subset] if scenario in NEGATIVE_SCENARIOS else []})
    return result


SEARCH_MERIT_VERSION = 'shared-observations-once-v2'


def search_merit(gate):
    """A fixed search ordering, not the release gate or an LLM-written score."""
    if not gate: return (-1.,-1.)
    # Rank on the actual weakest observed batch, not only a pooled mean.
    # Qualification still uses the full gates, independently of this search score.
    gates=list(gate.get('per_seed',{}).values()) or [gate]
    # Every seed assesses its own simulation cases, but the same semantic and
    # P6 observations are copied into every per-seed gate. Count shared results
    # once so adding a simulation seed cannot silently multiply P6's weight.
    shared_keys={key for item in gates for key in item['checks']
                 if key=='semantics' or key.startswith('real_')}
    shared=[]
    for key in sorted(shared_keys):
        values=[item['checks'].get(key) for item in gates]
        if any(value is not values[0] for value in values[1:]):
            raise ValueError('Inconsistent shared observation check: '+key)
        shared.append(values[0])
    # Supplemental patients are measured once after the seed-specific panels.
    # Their top-level checks must affect parent selection without being multiplied
    # by seed count; this is additive to, and never replaces, the release gates.
    supplemental={key:value for key,value in gate.get('checks',{}).items()
                  if key.startswith('supplemental_copykat_')}
    for key,value in supplemental.items():
        if any(key in item['checks'] and item['checks'][key] is not value for item in gates):
            raise ValueError('Inconsistent shared supplemental check: '+key)
    checks=shared+[value for item in gates for key,value in item['checks'].items()
                   if key not in shared_keys and key not in supplemental]+list(supplemental.values())
    passed=sum(value is True for value in checks)/max(1,len(checks))
    values=[v for item in gates for v in item.get('simulation_improvements',{}).values()]
    margin=min(values) if values and all(isinstance(v,(float,int)) and np.isfinite(v) for v in values) else -1.
    return (passed,float(margin))


def assess_development(rows, real, *, seeds, semantics_passed):
    """A good average cannot conceal a failed previously observed seed."""
    result=assess_campaign(rows,real,seeds=seeds,semantics_passed=semantics_passed)
    per_seed={str(seed):assess_campaign([r for r in rows if r['seed']==seed],real,
        seeds=[seed],semantics_passed=semantics_passed) for seed in seeds}
    result['per_seed']=per_seed
    result['checks']['all_development_seeds']=all(g['qualified'] for g in per_seed.values())
    result['qualified']=all(result['checks'].values())
    return result
