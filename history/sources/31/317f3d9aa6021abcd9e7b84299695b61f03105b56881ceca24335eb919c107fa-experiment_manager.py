"""Validated experiment decisions and immutable candidate ancestry.

The model proposes the experiment; this layer restricts the proposal to recorded
parents and actions. Selection never rewrites candidate code or acceptance rules.
"""
from .engineering_limits import ceiling, maximum, exceeds, unrestricted, text_scope, text_limits
from pathlib import Path
import hashlib
import json
import re
from typing import Literal

from .util import sha256, write_json

PROPOSAL_KEYS={'action','parent_id','hypothesis','change','expected_observation','failure_risk'}
ACTIONS={'explore','refine','repair'}
STRICT_SUBMISSION_CORRECTION=(
    'Your experiment has not been saved. Call submit_experiment exactly once now with six top-level '
    'arguments: action, parent_id, hypothesis, change, expected_observation, failure_risk. '
    'Do not wrap them in content or experiment, add extra fields, call read tools, or return final prose. '
    'For JSON-action mode use the following structure, choosing the action from explore/refine/repair '
    'under the archive correctness constraints: {"tool":"submit_experiment","arguments":{'
    '"action":"explore","parent_id":"an existing archive ID",'
    '"hypothesis":"the complete hypothesis","change":"the concrete change",'
    '"expected_observation":"the falsifiable outcome","failure_risk":"the stated risk"}}.')
MANAGER_PROMPT=(
    'You are the experiment manager, not the developer or evaluator. Inspect the '
    'frozen research brief and immutable candidate archive. Propose exactly one '
    'experiment.json with action (explore/refine/repair), parent_id, hypothesis, '
    'change, expected_observation, failure_risk. Choose only an existing parent. '
    'repair requires that parent to have correctness=failed; refine requires '
    'correctness=passed. A statistical shortfall alone is not a correctness failure. '
    'Separate correctness repair from statistical improvement. An unevaluated or '
    'worse candidate does not replace the incumbent. Prefer a tested incumbent for '
    'refinement; use another recorded branch when justified by a concrete hypothesis. '
    'Repeated failures of the same mechanism are evidence for exploration, not '
    'another identical revision. Read actual aggregate feedback; do not invent '
    'metrics. Never modify baseline, data, evaluator, acceptance criteria or candidate '
    'files. No patient expression or locus-level DNA labels are available. Specify '
    'a falsifiable expected observation, including how a negative outcome would '
    'change your hypothesis. Identify the parent/case/metric supporting each measured claim. '
    'Controller paired measurements take precedence over analyst_interpretation, which is an unverified hypothesis. '
    'For a conditional mechanism, predict which observations will actually enter its branch and what scalar diagnostic '
    'would establish intervention coverage. A branch touching very few observations is a weak test of its wider idea. '
    'A failed execution or an unmeasured proposal provides no evidence of statistical inferiority. '
    'Choose one testable statistical mechanism or correctness repair, with a memory cost appropriate to the real input, '
    'and preserve successful negative controls. One mechanism may replace a complete estimator stage with several '
    'necessary code edits; it need not be another scalar or threshold adjustment. '
    'Evaluate the previous proposal against its named target cases and predicted observations, not merely the '
    'number of metric cells that improved. Explicitly name regressions and lost acceptance checks. '
    'If the target prediction failed despite adequate intervention, explain what distinguishable new evidence '
    'justifies another refinement, or choose a distinct mechanism. Do not equate a better search merit with '
    'confirmation of the causal hypothesis or qualification. '
    'State whether each targeted case uses supplied-reference or reference-free inference. '
    'Use paired evidence from that same scope; equal supplied-reference scores cannot show '
    'that a reference-free revision was ineffective. Read the selected parent source before '
    'describing its normalization, reference estimator or H&E branch; names in an older '
    'proposal are not proof of the current implementation. Missing pairs or diagnostics '
    'remain unknown and must not be reported as zero change. '
    'The developer will implement your proposal separately.')


def exploration_required(archive,incumbent):
    """Three valid refinements without replacing the incumbent trigger exploration."""
    measured=[r for r in archive if r.get('proposal')]
    recent=measured[-3:]
    return (len(recent)==3 and all(r['id']!=incumbent and r.get('correctness')=='passed'
            and r['proposal'].get('action')=='refine' for r in recent))


def validate_proposal(document, archive, *, require_exploration=False):
    if not isinstance(document,dict) or set(document)!=PROPOSAL_KEYS:
        raise ValueError('Experiment proposal fields differ from the contract')
    if document['action'] not in ACTIONS: raise ValueError('Unknown experiment action')
    if require_exploration and document['action']!='explore':
        raise ValueError('Three valid refinements failed to improve the incumbent; propose exploration')
    parents={row['id']:row for row in archive}
    if len(parents)!=len(archive): raise ValueError('Duplicate archive IDs')
    parent=parents.get(document['parent_id'])
    if parent is None: raise ValueError('Experiment parent is not in the frozen archive')
    for key in PROPOSAL_KEYS-{'parent_id','action'}:
        if not isinstance(document[key],str) or not 12<=len(document[key].strip())<=ceiling(6000):
            raise ValueError('Missing or oversized experiment rationale: '+key)
    if document['action']=='repair' and parent.get('correctness')!='failed':
        raise ValueError('Repair requires an observed correctness failure')
    if document['action']=='refine' and parent.get('correctness')!='passed':
        raise ValueError('Refinement requires an evaluated valid parent')
    return dict(document)


def experiment_submission_schema(*, with_evidence=False):
    """Expose the actual six-field contract to the model, without a JSON string."""
    from pydantic import BaseModel, ConfigDict, Field

    class ExperimentSubmission(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        action: Literal['explore', 'refine', 'repair']
        parent_id: str = Field(min_length=1, max_length=80, description='An existing candidate ID in archive.json')
        hypothesis: str = Field(min_length=12, max_length=maximum(6000))
        change: str = Field(min_length=12, max_length=maximum(6000))
        expected_observation: str = Field(min_length=12, max_length=maximum(6000))
        failure_risk: str = Field(min_length=12, max_length=maximum(6000))

    if not with_evidence:
        return ExperimentSubmission

    class EvidenceReference(BaseModel):
        model_config = ConfigDict(extra='forbid', strict=True)
        scope: Literal['selected_parent', 'historical'] = Field(description='selected_parent when candidate_id equals parent_id; historical otherwise')
        candidate_id: str = Field(min_length=1, max_length=80, description='Exact evidence_catalog.json candidate_id; keep the cited candidate identity')
        code_sha256: str = Field(pattern=r'^[0-9a-f]{64}$', description='Exact code_sha256 of this candidate from evidence_catalog.json')
        pointer: str = Field(min_length=1, max_length=maximum(240), description='JSON pointer relative to evidence/<candidate_id>.json, NOT feedback.json or evidence_catalog.json. For example /checks/real_Macro_AUC or /real/metrics/Macro_AUC/candidate. Copy catalog reference_examples.')
        claimed_value: bool | int | float | str | None = Field(description='Exact scalar value and JSON type at that pointer; copy reference_examples or the candidate facts')

    class EvidenceExperimentSubmission(ExperimentSubmission):
        evidence_refs: list[EvidenceReference] = Field(min_length=1, max_length=maximum(12), description='Structured citations; include selected-parent evidence. Catalog reference_examples are complete five-field objects.')
        target_checks: list[EvidenceReference] = Field(max_length=maximum(8), description='Selected-parent checks whose canonical value is false or null, from failed_or_unknown_targets/reference_examples.failed_check. Required for an unqualified parent; passed checks cannot be targets.')

    return EvidenceExperimentSubmission


def strict_submission_correction(with_evidence=False):
    if not with_evidence:
        return STRICT_SUBMISSION_CORRECTION
    return ('Your experiment has not been saved. Call submit_experiment alone with the six rationale fields '
            'and evidence_refs,target_checks, following the supplied tool schema. Keep this session and use '
            'evidence already read. References require scope,candidate_id,code_sha256,pointer,claimed_value; '
            'copy code_sha256 exactly from evidence_catalog.json: all 64 lowercase hexadecimal characters, '
            'with no abbreviation, ellipsis, label or whitespace. Use nested error locations to identify '
            'the particular reference and field that failed. Copy exact scalar values/types from the cited '
            'controller facts. Targets must be selected-parent '
            'failed/unknown acceptance checks. No content wrapper, extra fields, read calls or final prose now.')


def _diagnostic_field(name):
    return name if isinstance(name, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,63}', name) else '<nonstandard_field_name>'


def experiment_argument_shape(arguments, *, with_evidence=False):
    """Retain field names/types and a digest, never rationale content in audit."""
    fields = list(arguments) if isinstance(arguments, dict) else []
    names = [_diagnostic_field(name) for name in fields[:32]]
    expected = PROPOSAL_KEYS | ({'evidence_refs', 'target_checks'} if with_evidence else set())
    return {
        'expected_fields': sorted(expected),
        'provided_fields': names, 'field_count': len(fields),
        'provided_fields_complete': len(fields) <= 32,
        'missing_fields': sorted(expected - set(fields)),
        'extra_fields': [_diagnostic_field(name) for name in fields[:32] if name not in expected],
        'field_types': {_diagnostic_field(name): type(arguments[name]).__name__ for name in fields[:32]},
        'arguments_sha256': hashlib.sha256(json.dumps(arguments, sort_keys=True, ensure_ascii=True).encode('utf-8')).hexdigest(),
    }


def make_experiment_submission(directory, archive, submitted, audit, *, require_exploration=False, evidence_registry=None):
    """Reject invalid proposals in-session; only a validated proposal is saved."""
    from langchain_core.tools import tool
    from .execution import safe_path
    if type(require_exploration) is not bool:
        raise ValueError('require_exploration must be an explicit controller boolean')
    expected = PROPOSAL_KEYS | ({'evidence_refs', 'target_checks'} if evidence_registry is not None else set())

    def reject(category, **details):
        diagnostic = {'accepted': False, 'category': category, **details}
        if audit:
            audit[-1].setdefault('experiment_submission_validation', []).append(diagnostic)
        return json.dumps({**diagnostic, 'expected_fields': sorted(expected),
                           'next_action': 'Correct only the rejected submission using evidence already read, then call '
                                          'submit_experiment with the required top-level arguments. Do not restart research.'})

    def schema_error(error):
        errors = error.errors(include_input=False, include_url=False)
        missing = [_diagnostic_field(item['loc'][0]) for item in errors if item['type'] == 'missing' and item['loc']]
        extra = [_diagnostic_field(item['loc'][0]) for item in errors if item['type'] == 'extra_forbidden' and item['loc']]
        invalid = [{'field': _diagnostic_field(item['loc'][0]) if item['loc'] else '<root>', 'error': item['type']}
                   for item in errors if item['type'] not in {'missing', 'extra_forbidden'}]
        from .submission_diagnostics import schema_error_diagnostic
        nested = schema_error_diagnostic(error, experiment_submission_schema(
            with_evidence=evidence_registry is not None).model_json_schema())
        return reject('submission_schema', missing_fields=missing[:32], extra_fields=extra[:32],
                      invalid_fields=invalid[:32], error_count=len(errors),
                      errors=nested['errors'], errors_truncated=nested['errors_truncated'])

    @tool(args_schema=experiment_submission_schema(with_evidence=evidence_registry is not None))
    def submit_experiment(action: str, parent_id: str, hypothesis: str, change: str,
                          expected_observation: str, failure_risk: str,
                          evidence_refs: list[dict] | None = None, target_checks: list[dict] | None = None) -> str:
        """Submit one experiment using exactly these six top-level arguments.

        action is explore/refine/repair; parent_id must exist in archive.json.
        repair requires a correctness failure; refine requires correctness passed.
        Do not JSON-encode or wrap arguments in content. A validation rejection
        keeps this session and all previously read evidence available for repair.
        A valid submission saves experiment.json and finishes immediately.
        """
        document = {'action': action, 'parent_id': parent_id, 'hypothesis': hypothesis,
                    'change': change, 'expected_observation': expected_observation, 'failure_risk': failure_risk}
        try:
            validated = validate_proposal(document, archive, require_exploration=require_exploration)
            sidecar = None
            if evidence_registry is not None:
                from .planning_evidence import render_experiment_evidence
                sidecar = render_experiment_evidence(validated, evidence_refs, target_checks, evidence_registry)
        except (ValueError, KeyError, TypeError) as exc:
            # validate_proposal messages describe contract rules and field names;
            # they never interpolate model rationale or arbitrary input values.
            return reject('proposal_contract', reason=str(exc), **({'controller_correction': exc.correction}
                          if hasattr(exc, 'correction') else {}))
        serialized = json.dumps(validated, ensure_ascii=False, indent=2, allow_nan=False)
        if sidecar is not None:
            with safe_path(Path(directory), 'experiment-evidence.json').open('x', encoding='utf-8') as stream:
                json.dump(sidecar, stream, ensure_ascii=False, indent=2, allow_nan=False)
        with safe_path(Path(directory), 'experiment.json').open('x', encoding='utf-8') as stream:
            stream.write(serialized)
        if audit:
            audit[-1].setdefault('experiment_submission_validation', []).append({'accepted': True})
        submitted.append('Experiment proposal validated and recorded; no algorithm or acceptance policy was modified.')
        return submitted[-1]

    submit_experiment.handle_validation_error = schema_error
    if evidence_registry is not None:
        submit_experiment.description = (
            'Submit the six experiment rationale fields plus evidence_refs and target_checks. '
            'Copy exact scalar claims from evidence_catalog.json and its complete facts files; '
            'use selected_parent or explicitly historical identity. Target an actual failed/unknown '
            'selected-parent acceptance/execution check. Invalid submissions remain editable in this '
            'session; success writes experiment.json and controller-rendered experiment-evidence.json.')
    return submit_experiment


class CandidateArchive:
    """Append-only manifests; code and evidence are checked again on every load."""
    def __init__(self,folder):
        self.folder=Path(folder).resolve()
        self.folder.mkdir(parents=True,exist_ok=True)

    def records(self):
        rows=[]
        for file in sorted(self.folder.glob('*.json')):
            row=json.loads(file.read_text())
            for item in [row['code'],*row['evidence']]:
                path=Path(item['path'])
                if not path.is_file() or sha256(path)!=item['sha256']:
                    raise ValueError('Archive artifact changed: '+str(path))
            rows.append(row)
        return sorted(rows,key=lambda row:row.get('sequence',0))

    def append(self, candidate_id, code, *, parent_id, correctness, proposal=None, evidence=(), summary=None):
        if not re.fullmatch('[a-zA-Z0-9_-]{1,80}',candidate_id): raise ValueError('Unsafe candidate ID')
        if correctness not in ('unmeasured','passed','failed'): raise ValueError('Unknown correctness state')
        rows=self.records()
        if parent_id is not None and parent_id not in {r['id'] for r in rows}: raise ValueError('Missing parent')
        path=self.folder/(candidate_id+'.json')
        if path.exists(): raise FileExistsError(path)
        if proposal is not None:
            validate_proposal(proposal,rows)
            if proposal['parent_id']!=parent_id: raise ValueError('Proposal ancestry mismatch')
        def bind(p):
            p=Path(p).resolve()
            return {'path':str(p),'sha256':sha256(p)}
        row={'id':candidate_id,'sequence':len(rows),'parent_id':parent_id,'code':bind(code),'correctness':correctness,
             'proposal':proposal,'evidence':[bind(p) for p in evidence],'summary':summary or {}}
        # Exclusive creation prevents silently changing an earlier experiment.
        with path.open('x',encoding='utf-8') as stream:
            json.dump(row,stream,ensure_ascii=False,indent=2,allow_nan=False)
        return row
