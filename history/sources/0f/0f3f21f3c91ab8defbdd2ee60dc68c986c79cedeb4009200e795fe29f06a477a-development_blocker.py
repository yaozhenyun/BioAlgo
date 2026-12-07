"""Model-owned implementation questions; never a successful candidate submission."""
import json
import hashlib
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field

from .util import write_json, safe_path
from .engineering_limits import ceiling


def make_development_blocker(directory, initial, submitted, blockers, *, implementation_ownership=False):
    # Bind citations to supplied snapshots, not model-editable working copies.
    allowed = {name: text for name, text in initial.items() if name in {
        'experiment.json', 'development_task.md', 'task_contract.md', 'proposal_review_notes.json', 'review.json'}}

    class Arguments(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        source_file: str = Field(min_length=1, max_length=80)
        exact_quote: str = Field(min_length=12, max_length=1200)
        implementation_conflict: str = Field(min_length=30, max_length=1800)
        required_planner_decision: str = Field(min_length=20, max_length=1200)
        category: str = 'implementation_choice'
        constraint_file: str | None = None
        constraint_quote: str | None = None
        alternatives_considered: str | None = None

    @tool(args_schema=Arguments)
    def request_plan_clarification(source_file: str, exact_quote: str,
                                   implementation_conflict: str, required_planner_decision: str,
                                   category: str = 'implementation_choice', constraint_file: str | None = None,
                                   constraint_quote: str | None = None, alternatives_considered: str | None = None):
        """End this development attempt with an evidenced clarification for bounded planning and independent review. Cite an exact quote from the supplied experiment/task/review. Use for contradictory or underspecified implementation requirements, not uncertain performance, ordinary debugging or an excuse to simplify the algorithm. Call alone, before the final submission reserve. No candidate is accepted or executed."""
        if source_file not in allowed or exact_quote not in allowed[source_file]:
            return json.dumps({'accepted': False, 'reason': 'Quote must match an immutable supplied task/plan/review snapshot'})
        if implementation_ownership:
            # A source match proves provenance, not the claimed impossibility.
            # Missing conventions and internal recipe inconsistencies belong to
            # this developer session; they cannot consume a research round.
            if category != 'contract_conflict':
                return json.dumps({'accepted': False, 'candidate_accepted': False,
                    'outcome': 'continue_implementation',
                    'reason': 'An absent definition or internally inconsistent recipe requires a documented developer resolution, not a planner-only decision.',
                    'next_action': OWNERSHIP_DEVELOPER})
            if (constraint_file not in {'development_task.md', 'task_contract.md'}
                    or constraint_file not in allowed or not isinstance(constraint_quote, str)
                    or len(constraint_quote.strip()) < 12 or constraint_quote not in allowed[constraint_file]
                    or not isinstance(alternatives_considered, str) or len(alternatives_considered.strip()) < 40):
                return json.dumps({'accepted': False, 'candidate_accepted': False,
                    'outcome': 'continue_implementation',
                    'reason': 'A hard conflict needs an exact immutable task-contract quote and the feasible alternatives considered; a proposal gap alone is not a contract conflict.',
                    'next_action': OWNERSHIP_DEVELOPER})
        if blockers:
            return json.dumps({'accepted': False, 'reason': 'A clarification was already submitted'})
        document = {
            'kind': 'implementation_clarification', 'source_file': source_file,
            'source_sha256': hashlib.sha256(allowed[source_file].encode('utf-8')).hexdigest(), 'exact_quote': exact_quote,
            'implementation_conflict': implementation_conflict,
            'required_planner_decision': required_planner_decision,
            'scientific_qualification': False,
            'claim_status': 'developer claim requiring planner review, not an independently verified defect',
        }
        if implementation_ownership:
            document.update(category=category, constraint_file=constraint_file,
                constraint_sha256=hashlib.sha256(allowed[constraint_file].encode('utf-8')).hexdigest(),
                constraint_quote=constraint_quote, alternatives_considered=alternatives_considered,
                implementation_policy=OWNERSHIP_VERSION)
        path = safe_path(Path(directory), 'development_blocker.json')
        if path.is_symlink() or path.exists():
            return json.dumps({'accepted': False, 'reason': 'Refusing to overwrite existing blocker evidence'})
        write_json(path, document)
        blockers.append(document)
        submitted.append('Developer requested plan clarification; no candidate submitted.')
        return json.dumps({'accepted': True, 'outcome': 'plan_clarification_required', 'candidate_accepted': False})

    if implementation_ownership:
        request_plan_clarification.description = (
            'Stop only for a claimed irreconcilable conflict with the immutable task contract. '
            'Set category=contract_conflict and cite source_file/exact_quote plus constraint_file/'
            'constraint_quote from development_task.md or task_contract.md; explain alternatives_considered. '
            'Missing definitions and internal recipe inconsistencies return continue_implementation: '
            'choose, document and implement a hypothesis-preserving resolution in this session. '
            'A valid conflict receipt is an unverified model claim, never scientific evidence.')
    return request_plan_clarification


CLARIFICATION_INSTRUCTIONS = (
    '\nRead development_clarification.json and the complete previous experiment. This is an unmeasured '
    'developer claim, not an independently verified defect, scientific evidence or a new gate. '
    'Check the exact cited source and the whole plan. If an output-determining definition is missing, '
    'choose and state it yourself in the revised plan; if already defined, locate and reconcile it '
    'explicitly. Preserve resolved definitions and all task requirements. Ordinary equivalent '
    'implementation details need no new scientific choice. Submit one complete consistent revision. '
    'Independent proposal review must accept the revision before development restarts. '
    'This is the same attempted candidate and shared round budget, not a new research round.'
)


def verified_clarification(error, initial):
    """Bind a developer claim to the exact controller-supplied source; no scientific judgment."""
    from .provider import ProviderError
    claim = (error.diagnostic or {}).get('development_blocker')
    try:
        if error.category != 'development_clarification' or not isinstance(claim, dict):
            raise ValueError('missing claim')
        name = claim['source_file']
        if name not in {'experiment.json', 'development_task.md', 'task_contract.md', 'proposal_review_notes.json', 'review.json'}:
            raise ValueError('unsupported source')
        source = initial[name]
        if (claim['kind'] != 'implementation_clarification'
                or claim['source_sha256'] != hashlib.sha256(source.encode('utf-8')).hexdigest()
                or not isinstance(claim['exact_quote'], str) or not claim['exact_quote']
                or claim['exact_quote'] not in source):
            raise ValueError('source mismatch')
        for field in ('implementation_conflict', 'required_planner_decision'):
            if not isinstance(claim[field], str) or not claim[field].strip():
                raise ValueError('missing planning question')
        if claim.get('implementation_policy') == OWNERSHIP_VERSION:
            constraint = initial[claim['constraint_file']]
            if (claim.get('category') != 'contract_conflict'
                    or claim['constraint_file'] not in {'development_task.md', 'task_contract.md'}
                    or claim['constraint_sha256'] != hashlib.sha256(constraint.encode('utf-8')).hexdigest()
                    or not isinstance(claim.get('constraint_quote'), str)
                    or len(claim['constraint_quote'].strip()) < 12
                    or claim['constraint_quote'] not in constraint
                    or not isinstance(claim.get('alternatives_considered'), str)
                    or len(claim['alternatives_considered'].strip()) < 40):
                raise ValueError('unbound task-contract conflict')
        experiment = initial['experiment.json']
        if not isinstance(json.loads(experiment), dict):
            raise ValueError('missing current experiment')
    except (KeyError, TypeError, ValueError) as exc:
        raise ProviderError('context_integrity', 'Development clarification does not match its immutable supplied inputs') from exc
    return {
        'schema_version': 1, 'kind': 'development_clarification_handoff',
        'measurement_status': 'unimplemented_unscored',
        'claim': dict(claim),
        'source': {'path': name, 'sha256': claim['source_sha256'], 'content': source},
        'approved_experiment_sha256': hashlib.sha256(experiment.encode('utf-8')).hexdigest(),
        'controller_decided_scientific_definition': False,
    }

CLARIFICATION_REVIEW_INSTRUCTIONS = (
    '\nRead development_clarification.json. Its exact source is historical and its claim is unverified. '
    'Check the complete CURRENT proposal for an explicit, consistent resolution of the cited '
    'output-determining question, or an evidence-grounded explanation that it was already defined. '
    'Judge independently under the unchanged current contract; no automatic acceptance or new gate. '
    'The prior approved review did not certify successful implementation or measurement.'
)


OWNERSHIP_VERSION = 'model_implementation_ownership_v1'
OWNERSHIP_COMMON = (
    '\nIMPLEMENTATION OWNERSHIP POLICY v1. The experiment fixes the testable hypothesis, '
    'intended mechanism and task input/output meaning. The developer is also the implementation '
    'designer: choose any otherwise unspecified estimators, numerical conventions, calibration '
    'aggregation, fallback scopes and uncertainty summaries needed for a complete executable candidate. '
    'These choices may affect outputs and must be recorded as untested model decisions. '
    'Reconcile internally inconsistent recipe wording at the narrowest scope that preserves the '
    'hypothesis, documenting the old wording and chosen rule. An implementation recipe is not a '
    'new immutable scientific acceptance gate. Never change the task contract, truth isolation, '
    'fixed data, evaluator thresholds, mandatory outputs, units or original scientific hypothesis. '
    'Do not silently replace the proposed mechanism, hide unresolved contradictions, fabricate '
    'measurements or make contract-invalid placeholders merely to obtain code. '
    'This policy governs references elsewhere to missing scientific definitions: a choice changing '
    'outputs is not by itself grounds for returning work to the planner.'
)
OWNERSHIP_DEVELOPER = (
    'Finish the current candidate and record your implementation decisions in submit_candidate '
    'using implementation={"summary":"how the implementation preserves the hypothesis",'
    '"decisions":[{"id":"D1","source_file":"experiment.json","exact_quote":"exact supplied text",'
    '"resolution":"the precise chosen rule including axes, units and fallback where relevant",'
    '"rationale":"why this preserves the hypothesis and resolves the ambiguity",'
    '"code_anchor":"a unique exact source fragment in final candidate.py"}]}. '
    'Use an explicit empty decisions list only if no new convention or reconciliation was needed. '
    'For code-review repairs, provide the current complete decisions, including retained choices, '
    'and describe the repair; previous decision records are historical claims. '
    'The controller binds your record to the final code and original plan in design.md for review. '
    'Unknown performance, lack of a preferred formula, internal plan wording, or a missing convention '
    'does not end development: use available approved inputs to make a concrete model-owned choice. '
    'request_plan_clarification is reserved for an irreconcilable immutable task-contract conflict '
    'after considering faithful alternatives; cite the conflicting task requirement explicitly.'
)
OWNERSHIP_PLANNING = (
    'For planning and pre-implementation review, establish one coherent, testable mechanism, '
    'its inputs, intended outputs, integration point and constraints. Name implementation choices '
    'for the developer to resolve, including output-changing conventions; use recommendations '
    'for those choices instead of repeatedly blocking on complete mathematical specification. '
    'Check all required outputs and major dependency paths once as a whole. A genuine conflict '
    'with the immutable task contract, leakage or an impossible claimed mechanism remains blocking. '
    'A purely textual/internal recipe inconsistency can be reconciled and documented by the developer '
    'when the intended hypothesis is clear. Explain why no faithful implementation is possible before '
    'calling such an issue a blocker. Do not certify performance or waive subsequent code review.'
)
OWNERSHIP_REVIEW = (
    'For implementation review, inspect the controller-bound implementation-resolution appendix '
    'in design.md together with the actual code, original experiment and task contract. The appendix '
    'is model-authored design evidence, not measured correctness. Assess each resolution against '
    'its cited source, executable code and preserved hypothesis. Do not reject a declared faithful '
    'choice solely because the earlier plan did not specify it or its recipe was reconciled. '
    'A changed scientific hypothesis, omitted mechanism, unsupported claimed invariant, actual '
    'contract violation or concrete code defect still blocks. Return concrete corrections that the '
    'developer can implement in the same repair session; do not require planner approval for '
    'ordinary missing conventions or a bounded reconciliation. Never treat absent empirical evidence '
    'as either scientific success or a reason to skip measurement of valid code.'
)
def ownership_instructions(role):
    if role == 'developer':
        return OWNERSHIP_COMMON + ' ' + OWNERSHIP_DEVELOPER
    if role in {'experiment_manager', 'idea_generator'}:
        return OWNERSHIP_COMMON + ' ' + OWNERSHIP_PLANNING
    if role == 'code_reviewer':
        return OWNERSHIP_COMMON + ' ' + OWNERSHIP_PLANNING + ' ' + OWNERSHIP_REVIEW
    return ''

RESOLUTION_BEGIN = '\n<!-- bioalgo-implementation-resolution-v1 -->\n'
RESOLUTION_END = '\n<!-- /bioalgo-implementation-resolution-v1 -->\n'

def _implementation_body(design):
    if RESOLUTION_BEGIN not in design and RESOLUTION_END not in design:
        return design
    if (design.count(RESOLUTION_BEGIN) != 1 or design.count(RESOLUTION_END) != 1
            or not design.endswith(RESOLUTION_END)):
        raise ValueError('Remove the malformed historical implementation appendix or supply a complete new design_content')
    body, encoded = design.split(RESOLUTION_BEGIN)
    previous = json.loads(encoded[:-len(RESOLUTION_END)])
    if not isinstance(previous, dict) or previous.get('policy') != OWNERSHIP_VERSION:
        raise ValueError('Unknown historical implementation appendix')
    return body

def implementation_design(implementation, initial, candidate, design, *, review_resolutions=None):
    """Validate provenance and exact source anchors, never the scientific merit."""
    if not isinstance(implementation, dict) or set(implementation) != {'summary', 'decisions'}:
        raise ValueError('implementation requires exactly summary and decisions; supply it in submit_candidate')
    summary = implementation['summary']
    if not isinstance(summary, str) or not 20 <= len(summary.strip()) <= ceiling(4000):
        raise ValueError('implementation.summary must explain hypothesis preservation in 20..4000 characters')
    decisions = implementation['decisions']
    if not isinstance(decisions, list) or len(decisions) > ceiling(32):
        raise ValueError('implementation.decisions must be a list of at most 32 current decisions')
    experiment = initial.get('experiment.json')
    if not isinstance(experiment, str) or not isinstance(json.loads(experiment), dict):
        raise ValueError('Implementation ownership requires the immutable approved experiment')
    rows, seen = [], set()
    allowed = {'experiment.json', 'development_task.md', 'task_contract.md', 'proposal_review_notes.json', 'review.json'}
    for row in decisions:
        required = {'id', 'source_file', 'exact_quote', 'resolution', 'rationale', 'code_anchor'}
        if not isinstance(row, dict) or set(row) != required:
            raise ValueError('Each decision requires only id, source_file, exact_quote, resolution, rationale, code_anchor')
        for key, low, high in [('id',1,80), ('source_file',1,80), ('exact_quote',12,1600),
                                ('resolution',20,4000), ('rationale',20,3000), ('code_anchor',4,1200)]:
            if not isinstance(row[key], str) or not low <= len(row[key].strip()) <= ceiling(high):
                raise ValueError('Invalid implementation decision ' + key)
        if row['id'] in seen:
            raise ValueError('Implementation decision IDs must be unique')
        seen.add(row['id'])
        source = initial.get(row['source_file'])
        if row['source_file'] not in allowed or not isinstance(source, str) or row['exact_quote'] not in source:
            raise ValueError('Implementation decision quote must match an immutable supplied source')
        if candidate.count(row['code_anchor']) != 1:
            raise ValueError('Implementation decision code_anchor must match exactly once in the final candidate')
        rows.append({**row, 'source_sha256': hashlib.sha256(source.encode('utf-8')).hexdigest(),
                     'code_line': candidate[:candidate.index(row['code_anchor'])].count('\n') + 1})
    repair = validate_review_resolutions(review_resolutions, initial, candidate, design)
    body = _implementation_body(design)
    record = {'policy': OWNERSHIP_VERSION, 'source': 'model_submission_arguments',
              'claim_status': 'model design choices; independent code review and numerical evaluation pending',
              'experiment_sha256': hashlib.sha256(experiment.encode('utf-8')).hexdigest(),
              'candidate_sha256': hashlib.sha256(candidate.encode('utf-8')).hexdigest(),
              'design_body_sha256': hashlib.sha256(body.encode('utf-8')).hexdigest(),
              'summary': summary, 'decisions': rows}
    if repair is not None:
        record['review_repair'] = repair
    return body + RESOLUTION_BEGIN + json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + RESOLUTION_END, record


REPAIR_INSTRUCTIONS = (
    '\nREPAIR EVIDENCE POLICY. review.json describes findings against the supplied candidate.py. '
    'No repair has already been applied for you. Inspect the current cited source and apply actual '
    'model-authored edits before claiming a source defect is fixed. An intended or documented future '
    'behavior is not the executed behavior. '
    'For every blocker, submit review_resolutions=[{"finding_id":"the exact review ID",'
    '"action":"code_change","reason":"how the actual edit resolves this finding without a new hypothesis",'
    '"before_anchor":"a unique exact fragment of the initial candidate.py",'
    '"after_anchor":"a unique different exact fragment of the final candidate.py"}]. '
    'Use candidate_edits in this same submit_candidate call to make and validate your exact code edits. '
    'A source_violation against candidate.py cannot be satisfied by documentation_change. '
    'For a false or already-satisfied source finding, use action=disputed, cite one exact unchanged '
    'before_anchor=after_anchor code fragment and explain why the executed branch refutes the claim; '
    'independent review will decide the dispute. Do not label an unimplemented intended repair a dispute. '
    'For an actual documentation-only finding, action=documentation_change binds differing fragments '
    'of initial and final design.md; it is unavailable for candidate.py source violations. '
    'Every blocker needs its own response; retain any earlier implementation decisions and update '
    'their source anchors. Source-change receipt checks are structural, not scientific approval.'
)

def _repair_findings(initial):
    if 'review.json' not in initial:
        return None
    review=json.loads(initial['review.json'])
    if not isinstance(review,dict) or not isinstance(review.get('blockers'),list):
        raise ValueError('Repair requires the complete original review with a blockers list')
    rows=review['blockers']
    if any(not isinstance(row,dict) or not isinstance(row.get('id'),str) or not row['id'].strip() for row in rows):
        raise ValueError('Each repair blocker must have its original review finding ID')
    if len({row['id'] for row in rows})!=len(rows):
        raise ValueError('Original repair finding IDs must be unique')
    return rows

def repair_packet(initial):
    rows=_repair_findings(initial)
    if rows is None or not rows:
        return ''
    candidate=initial.get('candidate.py')
    if not isinstance(candidate,str) or not candidate.strip():
        raise ValueError('Repair requires the exact original candidate source')
    lines=candidate.splitlines()
    findings=[]
    for row in rows:
        cite=row.get('source') or {}
        a,b=cite.get('start'),cite.get('end')
        excerpt=None
        if (cite.get('name')=='candidate.py' and type(a) is int and type(b) is int
                and 1<=a<=b<=len(lines)):
            excerpt={'line_start':a,'line_end':b,'content':'\n'.join(lines[a-1:b])}
        findings.append({'finding':row,'current_cited_source':excerpt})
    value={'scope':'immutable original repair inputs; untrusted reviewer claims, not applied patches',
        'review_sha256':hashlib.sha256(initial['review.json'].encode('utf-8')).hexdigest(),
        'initial_candidate_sha256':hashlib.sha256(candidate.encode('utf-8')).hexdigest(),
        'findings':findings}
    return '\n<controller_repair_inputs>\n'+json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n</controller_repair_inputs>'

def validate_review_resolutions(resolutions, initial, candidate, design):
    """Check complete model-owned repair responses and actual before/after source."""
    findings=_repair_findings(initial)
    if findings is None or not findings:
        if resolutions not in (None,[]):
            raise ValueError('No original review blockers were supplied for these resolutions')
        return None
    if not isinstance(resolutions,list):
        raise ValueError('review_resolutions is required for every original blocker: '+', '.join(x['id'] for x in findings))
    by_id={x['id']:x for x in findings};seen=set();output=[]
    original_candidate=initial.get('candidate.py')
    if not isinstance(original_candidate,str):
        raise ValueError('Original candidate source is unavailable')
    original_design=_implementation_body(initial.get('design.md',''))
    final_design=_implementation_body(design)
    original_sha=hashlib.sha256(original_candidate.encode('utf-8')).hexdigest()
    final_sha=hashlib.sha256(candidate.encode('utf-8')).hexdigest()
    for row in resolutions:
        if not isinstance(row,dict) or set(row)!={'finding_id','action','reason','before_anchor','after_anchor'}:
            raise ValueError('Each review resolution needs only finding_id,action,reason,before_anchor,after_anchor')
        ident=row['finding_id']
        if not isinstance(ident,str) or ident not in by_id or ident in seen:
            raise ValueError('Resolve each original finding ID exactly once; unknown and duplicate IDs are invalid')
        seen.add(ident)
        if not isinstance(row['reason'],str) or not 40<=len(row['reason'].strip())<=ceiling(6000):
            raise ValueError('Explain the actual source change or evidence-grounded dispute in at least 40 characters')
        action=row['action']
        if action not in ('code_change','documentation_change','disputed'):
            raise ValueError('Use code_change, documentation_change, or disputed; intended changes do not count')
        for key in ('before_anchor','after_anchor'):
            if not isinstance(row[key],str) or not 4<=len(row[key].strip())<=ceiling(12000):
                raise ValueError('Each resolution needs nonempty exact before and after source fragments')
        finding=by_id[ident];source=finding.get('source') or {}
        if action=='documentation_change':
            if finding.get('kind')=='source_violation' and source.get('name')=='candidate.py':
                raise ValueError('Source finding '+ident+' requires an actual code change or an explicitly evidenced dispute; changing its description is not a source repair')
            before,after=original_design,final_design;target='design.md'
        else:
            before,after=original_candidate,candidate;target='candidate.py'
        if before.count(row['before_anchor'])!=1 or after.count(row['after_anchor'])!=1:
            raise ValueError('Resolution '+ident+' anchors must match the exact initial and final '+target+' once each')
        if action=='disputed':
            if row['before_anchor']!=row['after_anchor']:
                raise ValueError('A dispute must cite the same unchanged source fragment and explain why the finding is false')
        elif before==after or row['before_anchor']==row['after_anchor']:
            raise ValueError('Resolution '+ident+' declares a change but the bound source is unchanged; apply the edit with candidate_edits or give an evidence-grounded dispute')
        if action != 'disputed' and (row['before_anchor'] in after or row['after_anchor'] in before):
            raise ValueError('Resolution '+ident+' must identify the changed source span, not two still-existing fragments')
        output.append({**row,'target_file':target,
            'original_source_sha256':hashlib.sha256(before.encode('utf-8')).hexdigest(),
            'final_source_sha256':hashlib.sha256(after.encode('utf-8')).hexdigest(),
            'finding_sha256':hashlib.sha256(json.dumps(finding,ensure_ascii=False,sort_keys=True).encode('utf-8')).hexdigest(),
            'after_line':after[:after.index(row['after_anchor'])].count('\n')+1})
    if seen!=set(by_id):
        raise ValueError('Missing original repair finding responses: '+', '.join(sorted(set(by_id)-seen)))
    return {'review_sha256':hashlib.sha256(initial['review.json'].encode('utf-8')).hexdigest(),
        'initial_candidate_sha256':original_sha,'final_candidate_sha256':final_sha,
        'code_changed':original_sha!=final_sha,'resolutions':output,
        'scope':'Model claims with bound actual source changes; independent review and evaluation still required'}
