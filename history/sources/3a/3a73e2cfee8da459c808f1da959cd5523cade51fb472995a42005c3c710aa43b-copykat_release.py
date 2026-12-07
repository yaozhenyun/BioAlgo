"""Recompute final qualification from saved Docker outputs, not summary flags."""
from pathlib import Path
from .engineering_limits import validate as validate_engineering_limits
import math
import re

from .autonomous_release import bound_file,check_application
from .copykat_native import score_simulation
from .copykat_real import score_real
from .copykat_protocol import assess_campaign
from .copykat_campaign_runtime import assess_development
from .copykat_release_scope import sealed_stage_receipt, sealed_real_observation, verify_panel_scope
from .util import write_json,read_json,sha256


def check_bounded_application(app, inputs):
    """Accept a shortened deadline only from the actual, fully verified job.

    The sealed configuration remains an upper bound. Source, environment,
    persisted job fingerprint and outputs still use the original strict checker.
    """
    ceiling=inputs['timeout_seconds']
    actual=app.get('job',{}).get('spec',{}).get('timeout')
    if (type(ceiling) not in (int,float) or not math.isfinite(ceiling) or ceiling<=0
            or type(actual) not in (int,float) or not math.isfinite(actual)
            or not 0<actual<=ceiling):
        raise ValueError('Release execution timeout must be positive and bounded by frozen configuration')
    return check_application(app,{**inputs,'timeout_seconds':actual})


def original_model_submissions(folder,tag,events,configuration):
    """Only sealed, successful developer stages can provide a delivered source."""
    from .autonomous import verify_worker_artifact
    # Older campaigns allowed three submissions without an explicit setting.
    unlimited=validate_engineering_limits(configuration.get('engineering_limits')) is not None
    attempts=None if unlimited else configuration.get('model_submission_attempts',3)
    repairs=None if unlimited else configuration.get('review_repair_attempts',1)
    if not unlimited and (type(attempts) is not int or not 1<=attempts<=3 or
            type(repairs) is not int or not 0<=repairs<=2):
        raise ValueError('Invalid frozen model submission limits')
    pattern=re.compile(re.escape(tag)+r'-(?:develop|review-repair-([1-9][0-9]*))-submission-([0-9]+)')
    submissions=[]; previous_completion=-1
    for event in events:
        if event['event']!='stage_completed': continue
        name=event['payload'].get('name','')
        match=pattern.fullmatch(name)
        if not match: continue
        repair=int(match[1]) if match[1] else None
        if (attempts is not None and int(match[2])>=attempts) or (repairs is not None and repair is not None and repair>repairs):
            raise ValueError('Model submission exceeds frozen retry/repair limits')
        completed=[item for item in events if item['event']=='stage_completed' and item['payload'].get('name')==name]
        started=[item for item in events if item['event']=='stage_started' and item['payload'].get('name')==name
                 and item['sequence']<event['sequence']]
        if len(completed)!=1 or len(started)!=1:
            raise ValueError('Model submission lacks unique sealed stage start/completion')
        if repair is not None:
            intents=[item for item in events if item['event']=='model_review_repair'
                     and item['payload'].get('round')==int(tag[6:]) and item['payload'].get('repair')==repair
                     and item['sequence']<started[0]['sequence']]
            if (len(intents)!=1 or not submissions or intents[0]['sequence']<=previous_completion
                    or intents[0]['payload'].get('submitted_sha256')!=sha256(submissions[-1][0])):
                raise ValueError('Review repair is not bound to its preceding model submission')
        receipt=folder/'stages'/name/'complete.json'
        if sha256(receipt)!=event['payload'].get('receipt_sha256'):
            raise ValueError('Model submission receipt differs from sealed completion')
        saved=sealed_stage_receipt(folder,name,events)
        original=verify_worker_artifact(saved['result'],'candidate.py')
        design=verify_worker_artifact(saved['result'],'design.md')
        for artifact in (original,design):
            if not artifact.is_relative_to(receipt.parent.resolve()):
                raise ValueError('Model submission points outside its sealed stage')
            relative=str(artifact.relative_to(receipt.parent.resolve()))
            if saved['files'].get(relative)!=sha256(artifact):
                raise ValueError('Model submission artifact is absent from its sealed receipt')
        submissions.append((original,design))
        previous_completion=event['sequence']
    return submissions


def verify_delivery_identity(release_path):
    from .autonomy_seal import verify_events
    from .copykat_protocol import frozen_policy
    from .copykat_multimodal import VERSION, multimodal_policy
    from .copykat_cohort import VERSION as COHORT_VERSION, cohort_policy_from_config
    path=Path(release_path).resolve(); package=path.parent; folder=package.parent
    release=read_json(path); candidate=release['candidate']; tag=candidate['id']
    if not tag.startswith('round-') or not tag[6:].isdigit(): raise ValueError('Invalid release round')
    version=release.get('policy',{}).get('version')
    is_multimodal=version in (VERSION,COHORT_VERSION)
    seal=read_json(folder/'campaign-seal.json')
    expected_policy=cohort_policy_from_config(seal['configuration']) if version==COHORT_VERSION else multimodal_policy() if is_multimodal else frozen_policy()
    if release.get('status')!='qualified' or release.get('policy')!=expected_policy:
        raise ValueError('Unqualified or changed release policy')
    for name,digest in release['files'].items():
        file=(package/name).resolve()
        if not file.is_relative_to(package) or sha256(file)!=digest:
            raise ValueError('Delivery file changed: '+name)
    if not {'candidate.py','design.md','qualification.json'}<=set(release['files']):
        raise ValueError('Missing required delivery files')
    if (Path(candidate['code_artifact']).resolve()!=package/'candidate.py'
            or sha256(package/'candidate.py')!=candidate['code_sha256']
            or candidate['code_sha256']!=release['candidate_sha256']):
        raise ValueError('Delivery candidate identity mismatch')
    if (sha256(folder/'campaign-seal.json')!=release['campaign_seal_sha256']
            or sha256(folder/'campaign-events.jsonl')!=release['events_sha256']):
        raise ValueError('Delivery campaign binding changed')
    if seal['configuration'].get('campaign_version','copykat-autonomy-1')!=expected_policy['version']:
        raise ValueError('Release policy differs from sealed campaign version')
    for source,digest in seal['files'].items():
        if sha256(source)!=digest: raise ValueError('Campaign source changed since launch')
    events=verify_events(folder)
    if (events[-1]['event']!='qualified' or events[-1]['payload']['candidate_sha256']!=candidate['code_sha256']):
        raise ValueError('Final event does not qualify this candidate')
    matches=[]
    for original,design in original_model_submissions(folder,tag,events,seal['configuration']):
        if str(original)==release['generated_artifact'] and sha256(original)==candidate['code_sha256']:
            if sha256(design)!=sha256(package/'design.md'):
                raise ValueError('Delivery design differs from original model submission')
            matches.append(original)
    if len(matches)!=1: raise ValueError('Delivery is not the unique original model submission')
    return folder,release,seal['configuration']


def verify_delivery(root,release_path,output):
    """Read-only inspection of a terminal campaign; only the audit report is new."""
    from .autonomous_release import arrays_path,compare_archives
    from .autonomy_seal import verify_events
    from .copykat_release_semantics import verify_correctness_evidence
    folder,release,config=verify_delivery_identity(release_path)
    from .copykat_multimodal import VERSION
    from .copykat_cohort import VERSION as COHORT_VERSION
    if config.get('campaign_version') in (VERSION,COHORT_VERSION):
        from .copykat_multimodal_release import verify_multimodal_delivery
        return verify_multimodal_delivery(root,folder,release,config,release_path,output)
    candidate=release['candidate']; tag=candidate['id']; output=Path(output)
    if output.exists(): raise FileExistsError('Fresh audit output required')
    package=Path(release_path).resolve().parent; qualification=read_json(package/'qualification.json')
    events=verify_events(folder)
    real_obs=sealed_real_observation(folder,events)
    limits={'memory_limit':'6g','cpu_limit':2}; image=config['candidate_image']; timeout=config['candidate_timeout_seconds']
    correctness=verify_correctness_evidence(folder,tag,candidate,image=image,limits=limits,timeout=timeout,events=events)
    recomputed=verify_final_evidence(root,folder,tag,candidate,real_obs,Path(root)/config['real_domain'],
        qualification['semantics'],output/'recomputed',image=image,limits=limits,timeout=timeout)
    if recomputed['status']!='verified': raise ValueError('Delivered algorithm does not pass recomputed gates')
    validation=sealed_stage_receipt(folder,tag+'-qualification',events)['result']
    originals=[(family,next(row for row in validation['rows'] if row['family']==family and row['scenario']=='cna'))
               for family in ('empirical_nb','empirical_resample')]
    original_real=sealed_stage_receipt(folder,tag+'-real',events)['result']
    originals.append(('real',{'observation_manifest':str(real_obs),'prediction':original_real['prediction']}))
    for name,original in originals:
        app=sealed_stage_receipt(folder,tag+'-replay-'+name,events)['result']
        check_bounded_application(app,{'candidate':candidate,'image':image,'execution_limits':limits,'timeout_seconds':timeout,
            'observation_manifest':bound_file(original['observation_manifest'])})
        compare_archives(app['prediction'],original['prediction'],
                         {'relative_cna','callable_mask'},atol=1e-6)
    result={'status':'verified','candidate_sha256':candidate['code_sha256'],'model_original_matches_delivery':True,
            'replay_cases':3,'recomputed':recomputed,'correctness':correctness,'release_sha256':sha256(release_path)}
    write_json(output/'verification.json',result)
    return result


def recompute_panel(batch,candidate,*,image,limits,timeout):
    rows=[]
    for row in batch['rows']:
        if row.get('failure') or not row.get('prediction'):
            raise ValueError('Release evidence contains an unsuccessful planned world')
        inputs={'candidate':candidate,'image':image,'execution_limits':limits,'timeout_seconds':timeout,
                'observation_manifest':bound_file(row['observation_manifest'])}
        check_bounded_application(row['application'],inputs)
        if row['application']['prediction']!=row['prediction']:
            raise ValueError('Scored prediction differs from actual Docker output')
        measured=score_simulation(row['observation_manifest'],row['truth_manifest'],row['prediction'],row['baseline'])
        for key in ('family','seed','scenario'):
            if measured[key]!=row[key]:
                raise ValueError('Scored world differs from planned release world: '+key)
        rows.append(measured)
    return rows


def verify_final_evidence(root,folder,tag,candidate,real_observation,domain,semantics,output,*,image,limits,timeout):
    from .autonomy_seal import verify_events
    folder,output=Path(folder),Path(output)
    events=verify_events(folder)
    def saved(name):
        return sealed_stage_receipt(folder,tag+'-'+name,events)['result']
    development=saved('development'); validation=saved('qualification')
    scope=verify_panel_scope(root,folder,tag,candidate,development,validation,events)
    if Path(real_observation).resolve()!=sealed_real_observation(folder,events):
        raise ValueError('Real observation differs from sealed prepared input')
    real_app=saved('real')
    check_bounded_application(real_app,{'candidate':candidate,'image':image,'execution_limits':limits,
        'timeout_seconds':timeout,'observation_manifest':bound_file(real_observation)})
    real=score_real(root,domain,real_app['prediction'],output/'real')
    dev_rows=recompute_panel(development,candidate,image=image,limits=limits,timeout=timeout)
    val_rows=recompute_panel(validation,candidate,image=image,limits=limits,timeout=timeout)
    # Recheck durable semantic receipts rather than accepting a caller's flag.
    stored_semantics=saved('semantics'); stored_ambiguity=saved('ambiguity')
    semantics_ok=(stored_semantics.get('status')=='passed' and stored_ambiguity.get('status')=='passed'
                  and semantics.get('status')=='passed')
    gates={name:(assess_development if name=='development' else assess_campaign)(rows,real,seeds=batch['seeds'],semantics_passed=semantics_ok)
           for name,rows,batch in [('development',dev_rows,development),('qualification',val_rows,validation)]}
    result={'status':'verified' if all(g['qualified'] for g in gates.values()) else 'rejected',
        'gates':gates,'real':real,'recomputed_worlds':len(dev_rows)+len(val_rows),
        'candidate_sha256':candidate['code_sha256'],'panel_scope':scope,
        'scope':'Scores recomputed from actual saved outputs; execution, source, input and fixed domains verified'}
    write_json(output/'result.json',result)
    return result
