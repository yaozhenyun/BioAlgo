"""Fresh, model-owned initial design without prior candidate or feedback inputs."""
from .engineering_limits import rounds, text_limits, current
from pathlib import Path
import json
import hashlib

from .autonomous import verify_worker_artifact
from .provider import ProviderError
from .util import read_json


LITERATURE_PROMPT = """Evaluate the supplied frozen primary literature for a NEW relative RNA-CNA algorithm.
First read sources/reading-packet.md for the full cross-paper overview, then sources/index.json and the primary-source cards it indexes as needed. Submit literature-review.json through
submit_literature. When its actual tool schema exposes document, supply the complete JSON object as document,
not a quoted JSON string; supply no content argument. A legacy/native content-only schema instead requires
the same JSON encoded as a content string. Never wrap the review under its filename. Schema: {"sources":[{"source_id":"exact catalog id",
"algorithm":"name", "procedure":["ordered estimation steps"], "assumptions":["..."],
"reported_evidence":["reported dataset, task and result; mark unavailable evidence"],
"limitations":["..."], "venue_context":"journal/venue as metadata, never proof of superiority"}],
"synthesis":"comparative evidence, uncertainty and transfer limits"}.
Cover at least three distinct sources and different algorithm families where available. Clearly separate
what a paper reports from your proposed adaptation; an abstract cannot establish unreported procedures,
reproducibility or benchmark superiority. Do not invent impact factors or treat venue prestige as accuracy.
Discuss publication venue and peer-review/preprint status only when the supplied metadata establishes it; otherwise mark status unknown. No previous candidate, feedback, patient truth or benchmark predictions are available in this role.
Keep the complete submission within 24000 characters; target 12000. No implementation in this stage.
"""

IDEA_PROMPT = """Design a fresh initial algorithm from the task contract and frozen primary literature.
This launch has NO parent algorithm and no previous campaign outcomes. Read task_contract.md,
literature-review.json and sources/index.json. Propose at least three materially distinct alternatives,
choose one with explicit rationale, and specify it precisely enough for an independent developer.
Submit design-proposal.json using submit_ideas. When the actual tool schema exposes document,
supply the complete JSON object as document, not a quoted JSON string; supply no content argument.
A legacy/native content-only schema instead requires the same JSON encoded as a content string.
Never wrap the design under its filename. The design schema is:
{"alternatives":[{"id":"...", "source_ids":["exact catalog ids"], "method":"...",
"benefits":"hypotheses, not observed gains", "risks":"..."}], "selected_id":"...",
"specification":{"objective":"mathematical target with units and axes",
"algorithm_steps":["ordered executable estimator steps with parameters and edge cases"],
"reference_free":"normal reference inference and confounding limitations",
"image_dataflow":"actual H&E/coordinates -> features -> specified estimator operation; missing-image fallback",
"uncertainty":"defined output and abstention criteria",
"resources":"peak memory and CPU complexity, vectorization/chunking consistent with budget"},
"expected_observations":["falsifiable prediction, exact denominator, comparator and inequalities"],
"limitations":["biological identifiability and evidence limits"]}.
Specify early aggregation through the host-owned gene_to_bin map, bin-level inference state, (spots,bins) outputs and bounded gene-normalization memory. This applies from the first de novo design, not only final serialization.
Before submission, trace the selected estimator through assayed zero counts, a positive-total-count sparse row whose median observed count is zero, wholly unassayed bins, a zero-total-count row, empty, singleton or contaminated references, unavailable coordinates, and partially available image masks. For every mask-dependent statistic or neighbor operation, define eligible observations, degenerate cases and resulting outputs; the number of assayed entries is not total count depth.
Trace the actual declared formulas rather than an assumed implementation. Distinguish reference-scarcity abstention permitted by input semantics from the separate scientific coverage requirements. For neighborhood rules, state whether each fallback acts on one edge, the eligible neighbor set or the whole row, and its trigger and normalization; these choices must be internally consistent without silently inventing a different estimator. Trace every emitted output back through its defining symbols, reductions, weights, normalizations and axes. Define all output-determining operations and degenerate cases on valid inputs; distinguish optional fields from outputs you promise to emit. Choose these scientific definitions yourself.
Use one consistent definition of each operation across algorithm_steps, image_dataflow, uncertainty and resources. State whether neighbor selection is exact or approximate and how it selects from its declared eligible set; resource-saving shortcuts must not silently change that definition. Check that claimed score ranges and uncertainty interpretations follow from their equations, and state which optional outputs are actually emitted.
Before submission, do a numerical consistency pass: evaluate each bounded transform at both domain endpoints and at zero, and reconcile the resulting range with every prose claim and downstream use. For every fraction, define the numerator event, eligible denominator and zero-denominator behavior, including an image-eligible spot with zero callable bins and a cluster with no eligible spots. Do not count undefined fractions as observations. When revising, recheck the complete design and all dependent formulas after each change; preserve resolved definitions and choose any new scientific conventions explicitly yourself.
Resource estimates must use jointly reachable S,G,B under the exact primary or supplemental configuration in task_contract.md, including its dense-entry ceiling and bin mapping. Include all operand dimensions, resident inputs, masks, outputs and simultaneous temporaries; label fit/runtime claims unmeasured. In expected_observations, distinguish primary patients from supplemental patients and simulations, preserving each contract's own cohorts, domains and denominators rather than combining them.
No held-out truth or fixed comparator predictions may enter candidate inference. Journal prestige is metadata.
CopyKAT native scores must not be relabeled log2. Define an implementable RNA log2-relative output;
do not silently change scientific units or the fixed acceptance rules. A syntactic H&E branch alone is no
measured benefit. Keep the complete JSON <=24000 characters; target 14000. Choose the method yourself.
"""


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Missing nonempty text: ' + label)


def _texts(value, label, minimum=1):
    if not isinstance(value, list) or len(value) < minimum:
        raise ValueError('Missing list: ' + label)
    for item in value:
        _text(item, label)


def validate_literature(document, source_ids):
    if not isinstance(document, dict) or not isinstance(document.get('sources'), list) or len(document['sources']) < 3:
        raise ValueError('Literature review requires at least three inspected primary sources')
    seen = set()
    for row in document['sources']:
        if not isinstance(row, dict) or row.get('source_id') not in source_ids or row['source_id'] in seen:
            raise ValueError('Unknown or duplicate literature source identity')
        seen.add(row['source_id'])
        for key in ('algorithm', 'venue_context'):
            _text(row.get(key), key)
        for key in ('procedure', 'assumptions', 'reported_evidence', 'limitations'):
            _texts(row.get(key), key)
    _text(document.get('synthesis'), 'synthesis')
    return document


def validate_design(document, source_ids):
    if not isinstance(document, dict) or not isinstance(document.get('alternatives'), list) or len(document['alternatives']) < 3:
        raise ValueError('Fresh design requires at least three alternatives')
    seen = set()
    for row in document['alternatives']:
        if not isinstance(row, dict):
            raise ValueError('Invalid design alternative')
        for key in ('id', 'method', 'benefits', 'risks'):
            _text(row.get(key), key)
        if row['id'] in seen:
            raise ValueError('Duplicate alternative identity')
        seen.add(row['id'])
        _texts(row.get('source_ids'), 'source_ids')
        if set(row['source_ids']) - source_ids:
            raise ValueError('Design cites an unfrozen source')
    if document.get('selected_id') not in seen:
        raise ValueError('Design must select one of its alternatives')
    specification = document.get('specification')
    if not isinstance(specification, dict):
        raise ValueError('Missing algorithm specification')
    for key in ('objective', 'reference_free', 'image_dataflow', 'uncertainty', 'resources'):
        _text(specification.get(key), key)
    _texts(specification.get('algorithm_steps'), 'algorithm_steps', minimum=3)
    _texts(document.get('expected_observations'), 'expected_observations')
    _texts(document.get('limitations'), 'limitations')
    return document


class FreshDesignRejected(ProviderError):
    """A completed, rejected review can use a remaining research round."""
    def __init__(self, state):
        super().__init__('proposal_review',
            'Fresh initial design retained blockers; no implementation was accepted')
        self.state = state


def _bound_text(binding):
    try:
        raw = Path(binding['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != binding['sha256']:
            raise ValueError('changed digest')
        return raw.decode('utf-8')
    except (OSError, KeyError, TypeError, ValueError, UnicodeError) as error:
        raise ProviderError('context_integrity', 'Fresh design continuation artifact changed or is unavailable') from error


def _revision_inputs(files, history, contract):
    from .design_revision_context import revision_task
    from .design_review import resolve_design_review_citations
    # Verify the originals, not just the in-memory copies, before any new model call.
    design_text = _bound_text(history['sources']['previous_review_proposal.json'])
    review_text = _bound_text(history['sources']['previous_review.json'])
    if (history['files']['previous_review_proposal.json'] != design_text
            or history['files']['previous_review.json'] != review_text
            or history['identity']['contract_sha256'] != hashlib.sha256(contract.encode()).hexdigest()):
        raise ProviderError('context_integrity', 'Fresh design continuation belongs to changed inputs')
    citation_context = resolve_design_review_citations(json.loads(review_text),
        {'experiment.json': design_text, 'task_contract.md': contract})
    files = {**files, 'previous_design.json': design_text, 'design_review.json': review_text,
             'design_review_citations.json': json.dumps(citation_context, ensure_ascii=False,
                                                        separators=(',', ':'), allow_nan=False)}
    prompt = revision_task(IDEA_PROMPT +
        '\nCorrect the concrete blockers in design_review.json. This is an unimplemented, unscored design '
        'from this same launch, not a measured parent. Preserve resolved definitions, check for regressions '
        'and resolve contradictions throughout the complete proposal. Do not invent evidence or change gates.', files)
    return files, prompt


def fresh_initial_design(model_stage, *, contract, context, source_files, source_ids, brief,
                         validate_review, review_attempts, attempted_candidate_id='round-001', previous_state=None, consolidated=False,
                         membership_study_available=False):
    """Fresh within this launch; rejected designs may continue within the total round bound."""
    from .review_history import attach_review_history, snapshot_review
    from .autonomous_release import bound_file
    prefix = 'denovo' if attempted_candidate_id == 'round-001' else attempted_candidate_id + '-denovo'
    from .research_workflow import COMBINED_INSTRUCTION, validate_combined, extract_literature
    if consolidated and previous_state is None:
        literature_binding = None
        previous_review_history = None
    elif previous_state is None:
        literature = model_stage(prefix + '-literature', 'literature_researcher', LITERATURE_PROMPT,
            ['literature-review.json'], initial=source_files, context=context,
            validator=lambda result: validate_literature(read_json(verify_worker_artifact(result, 'literature-review.json')), source_ids))
        literature_path = verify_worker_artifact(literature, 'literature-review.json')
        literature_binding = bound_file(literature_path)
        previous_review_history = None
    else:
        literature_binding = previous_state['literature']
        literature_path = Path(literature_binding['path'])
        validate_literature(json.loads(_bound_text(literature_binding)), source_ids)
        previous_review_history = previous_state['review_history']
    files = {**source_files, 'task_contract.md': contract}
    if literature_binding is not None:
        files['literature-review.json'] = _bound_text(literature_binding)
    prompt = text_limits(IDEA_PROMPT)
    if previous_review_history is not None:
        files, prompt = _revision_inputs(files, previous_review_history, contract)
    from .development_blocker import CLARIFICATION_REVIEW_INSTRUCTIONS
    base_prefix=prefix; clarification_files={}
    clarification_limit=1 if (current() or {}).get('efficient_rounds') else 0
    for development_attempt in range(clarification_limit+1):
        prefix=base_prefix+(f'-clarification-{development_attempt}' if development_attempt else '')
        for revision in rounds(review_attempts, initial=True):
            if consolidated:
                prompt = prompt.replace('literature-review.json and sources/index.json', 'sources/reading-packet.md and sources/index.json')
                prompt += '\n' + text_limits(COMBINED_INSTRUCTION)
            ideas = model_stage(prefix + '-ideas-' + str(revision), 'idea_generator', prompt,
                ['design-proposal.json'], initial=files, context=context,
                validator=lambda result: (validate_combined if consolidated else validate_design)(read_json(verify_worker_artifact(result, 'design-proposal.json')), source_ids))
            design_path = verify_worker_artifact(ideas, 'design-proposal.json')
            proposal = read_json(design_path)
            if consolidated:
                literature_path = extract_literature(design_path, source_ids)
                literature_binding = bound_file(literature_path)
                files['literature-review.json'] = _bound_text(literature_binding)
            review_initial, history_contract = attach_review_history(
                {**clarification_files, 'experiment.json': design_path.read_text(), 'task_contract.md': contract,
                 'literature-review.json': _bound_text(literature_binding)}, previous_review_history, contract=contract,
                current_identity={'attempted_candidate_id': attempted_candidate_id, 'revision': revision, 'parent_identity': None})
            review = model_stage(prefix + '-design-review-' + str(revision), 'code_reviewer',
                'Review this fresh initial algorithm before implementation. There is no selected parent, source code or measured '
                'performance. Inspect experiment.json and task_contract.md for mathematical completeness, units, axes, '
                'reference-free/H&E dataflow, memory and inference leakage. Check the whole design, not only previous fixes. '
                'Evaluate stated transform ranges against their formulas and check eligible denominators and zero-callable cases. '
                'Cite a concrete contradiction or missing scientific definition for each blocker; '
                'do not assert predicted superiority as fact. Submit review.json.'+(CLARIFICATION_REVIEW_INSTRUCTIONS if clarification_files else ''),
                ['review.json'], initial=review_initial, validator=validate_review, review_scope='fresh_design',
                **({'review_history_contract': history_contract} if history_contract is not None else {}))
            review_path = verify_worker_artifact(review, 'review.json')
            review_document = read_json(review_path)
            if not review_document['blockers']:
                if membership_study_available:
                    provenance = ('The approved design used literature only. The developer also receives an independent '
                                  'membership program authored and measured on this same fresh lane. Keep its '
                                  'development evidence separate from the design rationale. There is no parent implementation. ')
                else:
                    provenance = 'There is no parent implementation or measured feedback. '
                try:
                    generated = model_stage(attempted_candidate_id + (f'-clarification-{development_attempt}' if development_attempt else '') + '-develop', 'developer', contract +
                        '\nImplement the selected fresh design in experiment.json from an empty candidate.py. ' + provenance +
                        'All scientific choices come from the accepted model design. '
                        'Read proposal_review_notes.json. Preserve actual multimodal dataflow and reference-free behavior. '
                        'Submit candidate.py and design.md; separate hypotheses from measured facts.',
                        ['candidate.py', 'design.md'], initial={**clarification_files, 'candidate.py': '', 'experiment.json': design_path.read_text(),
                            'proposal_review_notes.json': review_path.read_text(), 'literature-review.json': _bound_text(literature_binding)}, context=brief)
                except ProviderError as exc:
                    if exc.category != 'development_clarification' or development_attempt >= clarification_limit:
                        raise
                    packet = (exc.diagnostic or {}).get('verified_development_clarification')
                    if not isinstance(packet, dict):
                        raise ProviderError('context_integrity', 'Fresh development clarification lacks its verified source packet')
                    clarification_files = {'development_clarification.json': json.dumps(packet, ensure_ascii=False)}
                    previous_review_history = snapshot_review(bound_file(design_path), bound_file(review_path),
                        route='fresh_design', attempted_candidate_id=attempted_candidate_id, revision=revision,
                        parent_identity=None, contract=contract)
                    files, prompt = _revision_inputs(files, previous_review_history, contract)
                    files.update(clarification_files)
                    from .development_blocker import CLARIFICATION_INSTRUCTIONS
                    prompt += CLARIFICATION_INSTRUCTIONS
                    break
                return {'generated': generated, 'proposal': {**proposal, 'parent_id': None, 'action': 'denovo'},
                    'proposal_path': design_path, 'review': review, 'literature_path': literature_path}
            previous_review_history = snapshot_review(bound_file(design_path), bound_file(review_path),
                route='fresh_design', attempted_candidate_id=attempted_candidate_id, revision=revision,
                parent_identity=None, contract=contract)
            # A final rejection is a complete artifact pair, not an operational retry.
            if revision == review_attempts:
                raise FreshDesignRejected({'literature': literature_binding, 'review_history': previous_review_history})
            files, prompt = _revision_inputs(files, previous_review_history, contract)
