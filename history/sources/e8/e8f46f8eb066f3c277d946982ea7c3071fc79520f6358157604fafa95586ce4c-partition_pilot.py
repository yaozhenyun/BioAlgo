"""Development-only partition diagnostics for model-owned scientific revisions."""
from collections import defaultdict

from . import wgd_task
from .real_execution import apply_candidate
from .subclone_partition import supplied_partition_feedback


def examples(wgd_panel, cna_panel):
    if (wgd_panel.get('split') != 'development' or
            wgd_panel.get('frozen_asset', {}).get('key') != 'development' or
            cna_panel.get('split') != 'development'):
        raise ValueError('Partition pilot requires development observations')
    families = defaultdict(list)
    for case in wgd_panel['cases']:
        if case['stratum'] == 'distributional' and case['reference_mode'] == 'supplied':
            families[case['family']].append(case)
    positives = []
    for cases in families.values():
        ordered = sorted(cases, key=lambda c: (c['seed'], c['id']))
        positives.extend([ordered[0], ordered[-1]] if len(ordered)>1 else ordered)
    paired = {(c['family'], c['seed'], c['scenario'], c['wgd_regime']) for c in positives}
    positives += [c for c in wgd_panel['cases']
                  if c['stratum']=='distributional' and c['reference_mode']=='inferred'
                  and (c['family'], c['seed'], c['scenario'], c['wgd_regime']) in paired]
    negatives = {}
    for case in cna_panel['cases']:
        if case['scenario'] == 'no_cna':
            negatives.setdefault(case['family'], case)
    return positives, list(negatives.values())


def measure(wgd_panel, cna_panel, candidate, out, image, limits, timeout, deadline):
    positives, negatives = examples(wgd_panel, cna_panel)
    def apply(case, path):
        seconds = deadline.execution_timeout(timeout) if deadline else timeout
        return apply_candidate(case['observation_manifest'], candidate, path, image=image,
                               execution_limits=limits, timeout=seconds)

    results = []
    for index, case in enumerate(positives):
        app = apply(case, out / f'positive-{index}')
        results.append(dict(case_id=case['id'], application=app, score=wgd_task.score_case(case, app)))
    # Truth stays with the host scorer. Only aggregate counts reach the worker.
    packet = supplied_partition_feedback({ 'panel':dict(wgd_panel,cases=positives), 'results':results}, {})
    totals = {}
    for mode in ('supplied','inferred'):
        rows = [r['score'] for r in results if r['score']['reference_mode']==mode]
        valid = [r for r in rows if r['status']=='evaluated']
        totals[mode] = dict(planned=len(rows), evaluated=len(valid),
                            truth=sum(len(r['clones']) for r in valid),
                            predicted=sum(r['predicted_clones'] for r in valid),
                            matched=sum(r['matched_clones'] for r in valid))
    called = evaluated = 0
    for index, case in enumerate(negatives):
        app = apply(case, out / f'negative-{index}')
        if app.get('status')=='completed':
            pred = wgd_task.prediction(case['observation_manifest'], app['prediction'])
            if pred.get('status')=='valid':
                evaluated += 1
                called += bool(pred['clones'])
    return dict(scope='development pilot only', candidate_sha256=candidate['code_sha256'],
                supplied=totals['supplied'], inferred=totals['inferred'],
                null=dict(planned=len(negatives),evaluated=evaluated,called=called),
                stages={k:{name:value for name,value in v.items()
                           if name in ('cases','matched','truth','predicted','assigned_tumor','pure_tumor')}
                        for k,v in packet.get('stages',{}).items()},
                reachable=packet.get('paired_diagnostics',{}).get('screen_capacity',{}).get('reachable'))


def priority(packet):
    supplied, inferred, null = (packet[k] for k in ('supplied','inferred','null'))
    if any(not x['planned'] or x['evaluated'] != x['planned'] for x in (supplied,inferred,null)):
        return None
    def f1(x):
        return 2*x['matched']/max(1,x['truth']+x['predicted'])
    specificity = 1 - null['called']/null['planned']
    return (f1(supplied)*specificity, f1(supplied), specificity, f1(inferred))


def needs_revision(packet):
    score = priority(packet)
    return score is not None and (score[1] < .70 or score[2] < 1 or score[3] < .50)

REVISION = 'Implement the alternative authorized by your experiment for the measured failure in the current candidate. The controller has evaluated these exact bytes on a small development subset, using held-out qualification nowhere. Read the aggregate below. If broad spatial-plus-molecular grouping is feasible but initial matches are low, change how full spot memberships are formed, rather than adjusting only a cutoff. If proposals recover clones and final labels lose them, target confirmation or reassignment. If null tissue produces groups, consider an independent group-level pooled genomic contrast against reference or a calibrated reference-derived null. Keep candidate labels data-driven. Document the changed computation and realistic limitations. Submit updated candidate.py and design.md.'


def revision_evidence(planning, pilot, previous=None):
    """Attach measured code identity while preserving the immutable planning evidence."""
    return {
        'scope': 'source-bound development partition pilot',
        'measurements_available': True,
        'planning_evidence': planning,
        'candidate_sha256': pilot['candidate_sha256'],
        'partition_pilot': pilot,
        'previous_trial': previous,
        'limits': 'Same development cases only. Qualification and real-tissue partition accuracy unmeasured.'
    }


def needs_second_edit(original, trial):
    """Retry one stalled membership experiment when the initial edit failed to recover a clone."""
    if not trial or priority(trial) is None:
        return False
    return (original['supplied']['matched'] == trial['supplied']['matched'] == 0
            and bool(trial.get('reachable')))


ADAPTIVE_DESIGN = """Authorize an executable fallback within the reviewed experiment. Specify which membership rule the developer may replace after a source-bound development pilot, which outputs remain fixed, and how the chosen procedure can be falsified. When a simple alternative is warranted, specify an actual candidate representation in which spatial distances and denoised segment expression both influence the partition of eligible spots. Scoring every alternative only by its fit to raw RNA can undo the spatial contribution. Author the representation, candidate partitioning, automatic choice of complexity and an independent molecular check yourself. No fixed K or tissue layout. A broad screen plus zero proposal matches calls for changing actual spot memberships before tuning the final verifier. Include the alternative for both routes in the experiment submitted for review."""

MEASURED_EDIT = """The experiment-evidence.json supplied for this edit is the controller measurement of the exact preloaded candidate. Read partition_pilot first. planning_evidence records what was known earlier. In design.md identify this measured source hash and give the matched, predicted and truth counts with their reference modes. Implement the fallback authorized in the experiment at the first failed step. If the screen is reachable yet proposed matches are zero and the comparator on that same screen recovers clones, implement a competing default-path membership proposal. Changing a missing-value check, logging, seeding or a final cutoff alone does not test that hypothesis. You may replace the entire grouping function, its scoring and its callers within the authorized fallback. Record the default CLI path from spatial and molecular input to returned group memberships and the scientific tradeoff. Retain the observation-only contract and independent engineering review. No development truths, evaluator code, case identifiers, fixed clone count or geometry may enter candidate.py."""

STALLED_EDIT = """The preceding edit still recovered zero supplied-reference clones. Preserve any independently measured inferred-reference gains. Compare the two measured records in experiment-evidence.json. Exercise the alternate executable grouping in the reviewed plan. Trace which full memberships and actual proposal criterion would change for two nearby regions with weak distinct RNA shifts. A donor mask or implementation-only patch cannot establish a different membership hypothesis. Preserve a molecularly justified zero-clone outcome on negative tissue."""
