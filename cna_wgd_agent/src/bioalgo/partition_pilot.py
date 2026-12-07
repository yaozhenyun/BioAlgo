"""Development-only partition diagnostics for model-owned scientific revisions."""
from collections import defaultdict

from . import wgd_task
from .real_execution import apply_candidate
from .subclone_partition import supplied_partition_feedback



def candidate_exception(application):
    """Extract a compact traceback tied to an isolated candidate process."""
    from pathlib import Path
    import re
    if application.get('status') != 'failed':
        return None
    job = application.get('job') or {}
    path = job.get('log_path')
    if not path or not Path(path).is_file():
        return None
    with Path(path).open('rb') as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell() - 16384))
        tail = stream.read().decode(errors='replace')
    trace = tail.rsplit('Traceback (most recent call last):',1)
    if len(trace)!=2:
        return None
    frames = re.findall(r'File "/work/candidate\.py", line (\d+), in ([A-Za-z_]\w*)',trace[-1])
    errors = re.findall(r'^(\w+(?:Error|Exception)):\s*([^\r\n]{0,220})',trace[-1],re.M)
    if not frames or not errors:
        return None
    line, function = frames[-1]
    error, message = errors[-1]
    return f'candidate.py:{line} {function}: {error}: {message}'


RUNTIME_EDIT = """The development scorer could not execute this exact candidate on all required inputs. Read candidate_exceptions in experiment-evidence.json; its keys are tracebacks from the ordinary CLI and its values are affected case counts. Locate the cited function in candidate.py, fix the reachable failure and preserve its estimator. Recheck row alignment and partial final blocks. Do not interpret missing scores as zero performance or adjust thresholds to hide an exception. The controller will measure the corrected candidate again."""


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
        if case['scenario'] in ('no_cna', 'transcriptional'):
            negatives.setdefault((case['scenario'], case['family']), case)
    return positives, list(negatives.values())


def measure(wgd_panel, cna_panel, candidate, out, image, limits, timeout, deadline, *, partition_module=None):
    positives, negatives = examples(wgd_panel, cna_panel)
    def apply(case, path):
        seconds = deadline.execution_timeout(timeout) if deadline else timeout
        return apply_candidate(case['observation_manifest'], candidate, path, image=image,
                               execution_limits=limits, timeout=seconds)

    results = []
    failures = defaultdict(int)
    for index, case in enumerate(positives):
        app = apply(case, out / f'positive-{index}')
        failure = candidate_exception(app)
        if failure:
            failures[failure] += 1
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
    controls = {name: dict(planned=0, evaluated=0, called=0)
                for name in ('no_cna', 'transcriptional')}
    for index, case in enumerate(negatives):
        counts = controls[case['scenario']]
        counts['planned'] += 1
        app = apply(case, out / f'negative-{index}')
        failure = candidate_exception(app)
        if failure:
            failures[failure] += 1
        if app.get('status') == 'completed':
            pred = wgd_task.prediction(case['observation_manifest'], app['prediction'])
            if pred.get('status') == 'valid':
                counts['evaluated'] += 1
                counts['called'] += int(bool(pred['clones']))
    comparison={}
    if partition_module:
        from .partition_specialist import compare_full_output
        comparison=compare_full_output(partition_module, positives, results)
    return dict(scope='development pilot only', module_comparison=comparison, candidate_sha256=candidate['code_sha256'],
                arguments=list(candidate.get('arguments', [])), candidate_exceptions=dict(failures),
                supplied=totals['supplied'], inferred=totals['inferred'],
                null=controls['no_cna'], transcriptional=controls['transcriptional'],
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
    transcriptional = packet.get('transcriptional')
    if transcriptional is not None:
        if not transcriptional['planned'] or transcriptional['evaluated'] != transcriptional['planned']:
            return None
        specificity = min(specificity, 1 - transcriptional['called']/transcriptional['planned'])
    return (f1(supplied)*specificity, f1(supplied), specificity, f1(inferred))


def needs_revision(packet):
    score = priority(packet)
    if score is None:
        return bool(packet.get('candidate_exceptions'))
    return (score[1] < .70 or score[2] < 1 or score[3] < .50)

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


def missing_module_control(primary, competitor=None):
    """Identify measured losses not recovered by a completed same-source CLI comparison."""
    source = primary.get('module_comparison', {}) if primary else {}
    module = source.get('module')
    if not module:
        return {}
    other = competitor.get('module_comparison', {}) if competitor else {}
    if other.get('module') != module:
        other = {}
    gaps = {}
    for mode, row in source.get('by_reference', {}).items():
        if not row['planned'] or row['compared'] != row['planned'] or row['full_candidate_matches'] >= row['module_matches']:
            continue
        alternate = other.get('by_reference', {}).get(mode, {})
        paired = (alternate.get('compared') == row['planned'] == alternate.get('planned')
                  and alternate.get('module_matches') == row['module_matches']
                  and alternate.get('truth') == row['truth'])
        if paired and alternate['full_candidate_matches'] >= row['module_matches']:
            continue
        gaps[mode] = dict(truth=row['truth'], standalone=row['module_matches'], ordinary=row['full_candidate_matches'],
                          alternative=alternate['full_candidate_matches'] if paired else None,
                          ordinary_changed_spots=row['spots_entering_or_leaving_groups'])
    return {'module': module, 'by_reference': gaps} if gaps else {}


def needs_second_edit(original, trial):
    """Retry one stalled membership experiment when the initial edit failed to recover a clone."""
    if not trial:
        return False
    if priority(trial) is None:
        return bool(trial.get('candidate_exceptions'))
    if priority(original) is None and original.get('candidate_exceptions'):
        return needs_revision(trial)
    original_gap = missing_module_control(original)
    trial_gap = missing_module_control(trial)
    if (original_gap and trial_gap and original_gap['module'] == trial_gap['module']
            and set(original_gap['by_reference']).intersection(trial_gap['by_reference'])):
        return True
    return (original['supplied']['matched'] == trial['supplied']['matched'] == 0
            and bool(trial.get('reachable')))


ADAPTIVE_DESIGN = """Authorize an executable fallback within the reviewed experiment. Specify which membership rule the developer may replace after a source-bound development pilot, which outputs remain fixed, and how the chosen procedure can be falsified. When a simple alternative is warranted, specify an actual candidate representation in which spatial distances and denoised segment expression both influence the partition of eligible spots. Scoring every alternative only by its fit to raw RNA can undo the spatial contribution. Author the representation, candidate partitioning, automatic choice of complexity and an independent molecular check yourself. No fixed K or tissue layout. A broad screen plus zero proposal matches calls for changing actual spot memberships before tuning the final verifier. Include the alternative for both routes in the experiment submitted for review."""

MEASURED_EDIT = """The experiment-evidence.json supplied for this edit is the controller measurement of the exact preloaded candidate. Read partition_pilot first. planning_evidence records what was known earlier. In design.md identify this measured source hash and give the matched, predicted and truth counts with their reference modes. Implement the fallback authorized in the experiment at the first failed step. If the screen is reachable yet proposed matches are zero and the comparator on that same screen recovers clones, implement a competing default-path membership proposal. Changing a missing-value check, logging, seeding or a final cutoff alone does not test that hypothesis. You may replace the entire grouping function, its scoring and its callers within the authorized fallback. Record the default CLI path from spatial and molecular input to returned group memberships and the scientific tradeoff. Retain the observation-only contract and independent engineering review. No development truths, evaluator code, case identifiers, fixed clone count or geometry may enter candidate.py."""

STALLED_EDIT = """The preceding edit still recovered zero supplied-reference clones. Preserve any independently measured inferred-reference gains. Compare the two measured records in experiment-evidence.json. Exercise the alternate executable grouping in the reviewed plan. Trace which full memberships and actual proposal criterion would change for two nearby regions with weak distinct RNA shifts. A donor mask or implementation-only patch cannot establish a different membership hypothesis. Preserve a molecularly justified zero-clone outcome on negative tissue."""


ALTERNATIVE_FLAG = '--partition-alternative'
CONTROL_FLAG = '--partition-control'
CONTROL_ROUTING = (
    'First deliver the measured registered module through the regular CLI without optional switches. '
    'Run it on the same raw observations and retain its returned memberships and normal mask through export. '
    'You can keep a different estimator and improve it. To replace the registered default, demonstrate '
    'that the new default preserves or improves matched recovery and precision-adjusted recovery in each '
    'reference mode, with no additional no-CNA or transcriptional false positives. Report all tradeoffs. '
    'If the registered branch already works under a switch, edit the CLI dispatch to reach it by default '
    'before rewriting any grouping code. Grouping and model order remain your own design.'
)

EXECUTABLE_ARMS = """Implement two complete and independently motivated membership estimators in your own candidate source. The regular CLI uses your primary estimator. The optional --partition-alternative switch runs the other estimator through the same input, reference calibration and ordinary output contract, including final reassignment. Plan and implement both now. Each must choose its own number of groups from observations and allow no tumor. In at least one of them, let distances between spots and denoised contiguous genomic expression both directly determine the grouping of all eligible spots. Explain how scales are made comparable and how an independent molecular check rejects transcriptional or normal spatial domains. Consider alternative scoring of full memberships; the most regular-looking spatial tessellation is not itself CNA evidence. Choose mathematical methods yourself. A renamed estimator, a fixed K, a trace-only change, coordinate shuffle or a switched-off component is not a competing estimator. The controller measures both ordinary CLI outputs on the same development examples and reports their source hash, arguments and both kinds of negative control. Qualification is separate."""

def declares_alternative(path):
    return declares_flag(path, ALTERNATIVE_FLAG)


def declares_flag(path, flag):
    import ast
    tree = ast.parse(path.read_bytes())
    return any(isinstance(node, ast.Constant) and node.value == flag
               for node in ast.walk(tree))


def attach_competitor(evidence, competitor):
    evidence = dict(evidence)
    gap = missing_module_control(evidence.get('partition_pilot'), competitor)
    if gap:
        evidence['missing_module_control'] = gap
    evidence['alternative_execution'] = {
        'arguments': [ALTERNATIVE_FLAG],
        'status': 'unavailable' if competitor is None else 'measured' if priority(competitor) is not None else 'incomplete',
        'results': competitor
    }
    return evidence


def strong_parent_evidence(code_hash):
    from pathlib import Path
    import json
    path = Path(__file__).resolve().parents[1] / 'evidence' / 'strong-parent.json'
    package = json.loads(path.read_text())
    if package['source_sha256'] == code_hash:
        return path.read_text()
    return None

TRIAL_AGREEMENT = """Keep the currently measured estimator available as a baseline. Authorize a development-only third membership hypothesis if both initial estimators miss recoverable clones. You may write a different full-population grouping rule and automatic choice of complexity, including a simple joint geometric and genomic representation. A trial may run before it demonstrates improvement. Promotion requires its measured agreement, precision and negative-control results, followed by ordinary scientific evaluation. Make this distinction explicit in the approved plan and its fallback. Maintain all input, review and output contracts."""

def authorize_trial(packet):
    measured = packet['partition_pilot']
    return {**packet, 'development_trial': {
        'scope': 'unpromoted membership experiment',
        'source_sha256': measured['candidate_sha256'],
        'permission': TRIAL_AGREEMENT,
        'submission': 'Submit executable changes that test the hypothesis. Document a real blocker if no valid change is possible. Retain the already measured source as the deployment comparator.'
    }}

TRIAL_AGREEMENT += '\nAs a permitted comparison, the developer can integrate a same-lane model-authored membership module after its development-only measurements. Compare its full memberships and shared RNA reference to your design. Evaluate its final ordinary CLI on all scientific tasks. The planner may retain or improve it under this explicitly authorized fallback.'

MEASURED_EDIT += '\nBefore committing to a cut, check that an additional group can win under your objective at the observed scale. Compare the total one-group fitting error with the per-group cost in the same units, and bound the largest possible improvement. A per-group cost greater than the entire baseline loss forces one group regardless of the memberships tried. Preserve a justified no-clone outcome on null tissue; an additional group must earn its place using observed evidence. If a measured stand-alone grouping finds clones and the full CLI loses them, use the paired membership comparison to locate the change in reference, confirmation or final output.'


def faithful_control(packet, source_sha256):
    """Check an executed full CLI on paired development spots, up to clone ID renaming."""
    if not packet or packet.get('candidate_exceptions'):
        return False
    comparison = packet.get('module_comparison', {})
    if comparison.get('module') != source_sha256:
        return False
    for mode in ('supplied', 'inferred'):
        row = comparison.get('by_reference', {}).get(mode, {})
        planned = packet.get(mode, {}).get('planned', 0)
        if (not planned or planned != row.get('planned') or planned != row.get('compared')
                or planned != row.get('identical_partitions') or row.get('reference_masks_changed') != 0
                or row.get('module_matches') != row.get('full_candidate_matches')):
            return False
    return True


def should_promote_control(ordinary, control):
    """Select the faithful arm as default only for a measured, unambiguous development gain."""
    if not control or priority(control) is None:
        return False
    if not ordinary or ordinary.get('candidate_exceptions') or priority(ordinary) is None:
        return True
    modes = ('supplied', 'inferred')
    def quality(row):
        return 2 * row['matched'] / max(1, row['truth'] + row['predicted'])
    if any(control[m]['matched'] < ordinary[m]['matched'] or
           quality(control[m]) < quality(ordinary[m]) for m in modes):
        return False
    if any(control[m]['called'] > ordinary[m]['called'] for m in ('null','transcriptional')):
        return False
    return any(quality(control[m]) > quality(ordinary[m]) for m in modes)


def registered_route_evidence(ordinary, switched, source_hash):
    if not ordinary or not switched or switched.get('candidate_sha256') != ordinary.get('candidate_sha256'):
        return {}
    if not faithful_control(switched, source_hash):
        return {}
    return {'source_sha256': source_hash, 'candidate_sha256': switched['candidate_sha256'],
            'arguments': switched['arguments'], 'reproduced_all_memberships_and_reference_masks': True,
            'ordinary': {key: ordinary[key] for key in ('supplied', 'inferred', 'null', 'transcriptional')},
            'switched': {key: switched[key] for key in ('supplied', 'inferred', 'null', 'transcriptional')},
            'repair': CONTROL_ROUTING}


def validated_default(ordinary, control, source_hash):
    if faithful_control(ordinary, source_hash):
        return True
    if (not ordinary or ordinary.get('candidate_exceptions') or not control
            or ordinary.get('candidate_sha256') != control.get('candidate_sha256')
            or not faithful_control(control, source_hash)):
        return False
    if any(ordinary.get(key, {}).get('planned') != control.get(key, {}).get('planned')
           for key in ('supplied', 'inferred', 'null', 'transcriptional')):
        return False
    if any(ordinary[mode]['truth'] != control[mode]['truth'] for mode in ('supplied', 'inferred')):
        return False
    if should_promote_control(control, ordinary):
        return True
    if priority(ordinary) is None or priority(control) is None:
        return False
    # At equal positive recovery, strictly fewer negative calls also justifies a new default.
    def no_positive_regression(mode):
        new, baseline = ordinary[mode], control[mode]
        return (new['matched'] >= baseline['matched'] and
                new['matched'] * (baseline['truth'] + baseline['predicted'])
                >= baseline['matched'] * (new['truth'] + new['predicted']))
    differences = [ordinary[key]['called'] - control[key]['called'] for key in ('null', 'transcriptional')]
    return all(no_positive_regression(mode) for mode in ('supplied', 'inferred')) and max(differences) <= 0 and min(differences) < 0


def measurement_identity(candidate):
    # verify_worker_artifact and the caller hash the actual submitted bytes.
    # Identical code in a later worker directory has the same measurement inputs.
    return {key: value for key, value in candidate.items() if key != 'code_artifact'}
