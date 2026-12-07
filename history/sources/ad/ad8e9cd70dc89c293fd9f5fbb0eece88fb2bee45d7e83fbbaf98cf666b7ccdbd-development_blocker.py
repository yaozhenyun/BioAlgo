"""Model-owned implementation questions; never a successful candidate submission."""
import json
import hashlib
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field

from .util import write_json, safe_path


def make_development_blocker(directory, initial, submitted, blockers):
    # Bind citations to supplied snapshots, not model-editable working copies.
    allowed = {name: text for name, text in initial.items() if name in {
        'experiment.json', 'development_task.md', 'proposal_review_notes.json', 'review.json'}}

    class Arguments(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        source_file: str = Field(min_length=1, max_length=80)
        exact_quote: str = Field(min_length=12, max_length=1200)
        implementation_conflict: str = Field(min_length=30, max_length=1800)
        required_planner_decision: str = Field(min_length=20, max_length=1200)

    @tool(args_schema=Arguments)
    def request_plan_clarification(source_file: str, exact_quote: str,
                                   implementation_conflict: str, required_planner_decision: str):
        """End this development attempt with an evidenced clarification for bounded planning and independent review. Cite an exact quote from the supplied experiment/task/review. Use for contradictory or underspecified implementation requirements, not uncertain performance, ordinary debugging or an excuse to simplify the algorithm. Call alone, before the final submission reserve. No candidate is accepted or executed."""
        if source_file not in allowed or exact_quote not in allowed[source_file]:
            return json.dumps({'accepted': False, 'reason': 'Quote must match an immutable supplied task/plan/review snapshot'})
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
        path = safe_path(Path(directory), 'development_blocker.json')
        if path.is_symlink() or path.exists():
            return json.dumps({'accepted': False, 'reason': 'Refusing to overwrite existing blocker evidence'})
        write_json(path, document)
        blockers.append(document)
        submitted.append('Developer requested plan clarification; no candidate submitted.')
        return json.dumps({'accepted': True, 'outcome': 'plan_clarification_required', 'candidate_accepted': False})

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
        if name not in {'experiment.json', 'development_task.md', 'proposal_review_notes.json', 'review.json'}:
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
