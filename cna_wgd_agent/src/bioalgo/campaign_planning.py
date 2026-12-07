"""Verified parent source views and model-owned pre-implementation plan review.

These helpers expose source and instructions, not scientific judgments. Source
files are copied as text without importing them or opening candidate data files.
The controller still validates proposals and owns the frozen acceptance policy.
"""
from .engineering_limits import ceiling, maximum, exceeds, unrestricted, text_scope, text_limits
import ast
import hashlib
import json
from pathlib import Path
import re


SOURCE_FILE_LIMIT = 256000

# Shared by planning, development, review and analysis. These are evidence
# requirements, not a prescribed estimator or a new scientific acceptance gate.
MECHANISM_EVIDENCE_RULES = (
    'MECHANISM EVIDENCE: Give concise source-grounded reasoning for the proposed intervention. '
    'Trace every claimed depth/noise/coverage statistic back to its source arrays and operations: '
    'raw observed counts, masks, per-row normalization, or a shared reference profile. '
    'State units, aggregation axes, numerator/denominator direction, and which quantities vary by row '
    'versus being shared. A depth-like name or matching units alone does not establish observation-depth sensitivity. '
    'Before submission, check a concrete implementation recipe in the change field: exact edit site and source lines; '
    'old operation -> new operation; each operand\'s meaning, shape, units and definition site; included mask and '
    'aggregation axis; finite/empty-denominator fallback; which adjacent operations are retained. '
    'For a reused variable, grep all its assignments and name the particular version available BEFORE the edit site. '
    'A value computed later cannot be reused earlier without explicitly moving or recomputing its dependencies. '
    'Counts, log-relative values and standardized scores are different units; never subtract them without a defined conversion. '
    'Do not invent a helper or stage from prose: locate the actual function or inline block. '
    'Keep this recipe concise; distinguish a tested fact from a proposed causal hypothesis. '
    'Use a static or hand-worked counterfactual: hold masks and the shared reference profile fixed, '
    'scale the observed counts of one non-reference row, and trace whether the proposed statistic and branch change. '
    'Separately use a second hand-worked counterfactual: uniformly dilute all observed counts, including reference '
    'rows, with masks fixed; trace changes in both the derived shared reference and the statistic. '
    'A global low-depth input and one low-depth non-reference row are distinct interventions; explain sensitivity '
    'or invariance to each instead of conflating them. Also consider equal masks across rows. '
    'Within-input ranks or quantiles retain a fixed selected fraction apart from ties and guards; a rank-only '
    'rule cannot claim absolute-depth specificity or different low-depth versus normal-depth coverage without '
    'an additional source-grounded mechanism. Account for normalization or ratios that cancel the intended signal. '
    'Derive normalized expressions before claiming they change: obs/depth can cancel count scaling. '
    'Trace any global scale estimated from all rows, reference selection, and fixed pseudocounts. '
    'State invariance conditional on fixed derived quantities when upstream selection can change; '
    'do not promote a local conditional argument into a proof about the whole pipeline. '
    'If the statistic is invariant, do not claim that it detects '
    'that depth change; explain the limitation or propose a genuinely responsive mechanism. '
    'Use source reasoning or, only when explicitly available, probe_source for a small synthetic counterexample. '
    'No generic execution, patient arrays or benchmark runs are available. Finite probes are not universal proofs '
    'or measured performance; missing evidence remains unknown. '
    'For any blend, write the actual coefficients and identify which term each coefficient multiplies: '
    'for output = w*own + (1-w)*target, increasing w increases own-value retention, not target pull. '
    'Check the derivative/direction and any floor, cap, protection mask or later stage before interpreting a diagnostic. '
    'Trace branch reachability from the entry point through early returns, reference-cardinality guards and '
    'cleaning retention bounds; distinguish zero references from a nonempty set with masked entries. '
    'Do not assert an empty-reference crash when the relevant path already abstains or retains references. '
    'Cite controller candidate/parent/baseline identities and exact metric fields when using measurements; '
    'recheck numbers in approved evidence rather than copying reviewer or analyst prose as fact. '
    'Historical peak process RSS is not automatically the container memory accounting or a deterministic next-run peak; '
    'distinguish proven allocation requirements, uncertain peak overlap, and observed OOM/exit evidence. '
    'Keep the existing execution limits and scientific acceptance policy unchanged. '
    'If measured feedback with adequate intervention coverage has contradicted the stated scalar-tuning hypothesis, '
    'do not repeat another slope/cap/threshold adjustment as a new mechanism; propose a distinct statistical mechanism '
    'within the allowed archive/action constraints. Under-coverage is inconclusive, not disproof of an entire method class. '
    'The model owns the mechanism choice and implementation; these checks do not prescribe an algorithm or certify benefit.'
)


def parent_source_files(records, view):
    """Return read-only worker inputs for exactly the IDs in archive_context.

    ``records`` must come from the verified immutable archive; ``view`` is the
    manager's archive_context list. Recheck selected source bytes and view hashes
    before exposing them. The index describes only canonical identity and Python
    syntax locations. An invalid source remains available for correctness repair,
    with an explicit syntax error instead of a fabricated symbol index.

    Every returned UTF-8 file, including parent_sources.json, is at most 256000
    bytes. Never truncate source to meet that boundary.
    """
    if not isinstance(records, list) or not isinstance(view, list):
        raise ValueError('Parent records and archive view must be lists')
    by_id = {}
    for row in records:
        candidate_id = row.get('id') if isinstance(row, dict) else None
        if not isinstance(candidate_id, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', candidate_id):
            raise ValueError('Unsafe archive candidate ID')
        if candidate_id in by_id:
            raise ValueError('Duplicate archive candidate ID')
        by_id[candidate_id] = row

    files, parents, selected = {}, [], set()
    for entry in view:
        candidate_id = entry.get('id') if isinstance(entry, dict) else None
        if not isinstance(candidate_id, str) or candidate_id not in by_id:
            raise ValueError('Parent source view contains an unknown candidate ID')
        if candidate_id in selected:
            raise ValueError('Duplicate parent source view candidate ID')
        selected.add(candidate_id)
        code = by_id[candidate_id].get('code', {})
        digest = code.get('sha256') if isinstance(code, dict) else None
        if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError('Archive parent source SHA256 is invalid')
        if entry.get('code_sha256') != digest:
            raise ValueError('Parent source view SHA256 disagrees with archive')
        path = code.get('path')
        if not isinstance(path, (str, Path)):
            raise ValueError('Archive parent source path is invalid')
        # Bounded read avoids loading an oversized file even before validation.
        with Path(path).open('rb') as stream:
            raw = stream.read(SOURCE_FILE_LIMIT + 1)
        if len(raw) > ceiling(SOURCE_FILE_LIMIT):
            raise ValueError('Parent source exceeds the 256000-byte worker file limit')
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Archive parent source changed')
        try:
            source = raw.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise ValueError('Parent source is not UTF-8') from exc
        relative = f'parents/{candidate_id}.py'
        item = {'id': candidate_id, 'code_sha256': digest, 'path': relative,
                'syntax_status': 'valid', 'top_level_definitions': []}
        try:
            tree = ast.parse(source, filename=relative)
        except SyntaxError as exc:
            item['syntax_status'] = 'invalid'
            item['syntax_error'] = {'line': exc.lineno, 'column': exc.offset,
                                    'message': exc.msg}
        else:
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    kind = ('class' if isinstance(node, ast.ClassDef) else
                            'async_function' if isinstance(node, ast.AsyncFunctionDef) else 'function')
                    item['top_level_definitions'].append({
                        'kind': kind, 'name': node.name,
                        'line_start': node.lineno, 'line_end': node.end_lineno})
        files[relative] = source
        parents.append(item)
    index = json.dumps({'schema_version': 1, 'source': 'controller_archive', 'parents': parents},
                       ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    if len(index.encode('utf-8')) > ceiling(SOURCE_FILE_LIMIT):
        raise ValueError('Parent source index exceeds the 256000-byte worker file limit')
    files['parent_sources.json'] = index
    return files


def proposal_review_prompt(contract):
    """Ask the reviewer for concrete plan defects before any code is generated."""
    return (
        'Review the proposed experiment before implementation. Read experiment.json, parent.py, '
        'parent_identity.json and feedback_summary.json. parent.py is the controller-selected, archive-bound '
        'source; parent_identity.json supplies its canonical id, code_sha256 and correctness. '
        'Check experiment.parent_id against that identity before reviewing the proposed change. '
        'Historical round labels in comments are not new experiments. All required files are supplied under '
        'these exact names; do not search for an archive or other parent directories. '
        'The following existing candidate contract and scientific acceptance policy remain unchanged:\n'
        + contract + '\n' + MECHANISM_EVIDENCE_RULES + '\n'
        'Check that each claimed existing step really exists in the selected parent, citing its file and lines. '
        'A genuinely new mechanism is allowed when the proposal explicitly says it is new and gives an integration point; '
        'do not block exploration merely because the mechanism is absent. '
        'Check internal consistency of units, aggregation axes, estimator semantics, quantiles, ratios, '
        'branch selection, expected coverage, and falsifiable observations. Distinguish absolute thresholds '
        'from ranks within the current input, and consider ties or other edge cases. '
        'Trace shared upstream/downstream statistics before accepting a claim that other observations remain unchanged. '
        'Check implementability, array shapes, asymptotic memory/time costs, calibration dependencies, '
        'and compatibility with the existing execution and output contract. '
        'Research-portfolio prose is not verified evidence. For a borrowed estimator, check that all indices, '
        'objectives, fitting rules and output conversions are defined, the likelihood supports the actual '
        'observations, and tie handling respects the existing permutation contract. Check actual file loaders '
        'before accepting memory-mapping assumptions. Identify unresolved implementation choices explicitly; '
        'do not fill them in silently or certify an entire method from an overview card. '
        'Return review.json using the existing blockers and recommendations lists. '
        'Only concrete contradictions that change implementation or the scientific contract, absent claimed mechanisms, '
        'unspecified changes that prevent faithful implementation, or contract/correctness violations are blockers. '
        'For each blocker give the exact proposal claim, source file/lines or approved metric pointer, '
        'a reachable input regime and entry-to-failure condition chain, and the specific implementation or '
        'contract requirement that is violated. For an underspecified change, identify the materially different '
        'implementations left unresolved; do not invent a failing input. Check existing guards before alleging a crash. '
        'A wrong prose number, line citation, or copied hash is a recommendation for correction when the canonical '
        'parent binding and intended implementation remain unambiguous; it becomes blocking only if it changes '
        'the implemented rule, source selection, or scientific contract. Do not treat a numerical typo as evidence '
        'of a different mounted parent. Small historical RSS differences, uncertain allocator overlap, and '
        'unproven resource or benefit predictions do not by themselves block a faithfully implementable experiment. '
        'A demonstrated execution-contract violation remains blocking; fixed runtime limits still apply. '
        'Uncertain scientific benefit, alternative ideas, and unsupported causal interpretations are recommendations, '
        'not grounds to predict performance or impose new scientific gates. '
        'Missing measurements are unknown; never infer success or failure from an untested proposal. '
        'Do not edit the proposal, source, data, baseline, evaluator or acceptance thresholds. '
        'Use submit_review to finish the review; do not spend the entire budget searching after enough evidence is available.'
    )


def proposal_revision_prompt(base_prompt, review):
    """Ask the manager to revise its proposal, leaving scientific choices with it."""
    if (not isinstance(review, dict) or not isinstance(review.get('blockers'), list)
            or not isinstance(review.get('recommendations'), list)):
        raise ValueError('Proposal review needs blockers and recommendations lists')
    overview = (f"The review contains {len(review['blockers'])} blocker(s) and "
                f"{len(review['recommendations'])} recommendation(s). ")
    mechanism_rules = '' if MECHANISM_EVIDENCE_RULES in base_prompt else '\n' + MECHANISM_EVIDENCE_RULES
    return (
        base_prompt + mechanism_rules + '\nPre-implementation review requires a revised experiment, not candidate code. '
        + overview +
        'Read the complete read-only proposal_review.json and previous_experiment.json. '
        'Use read_json to inspect every blocker; follow pagination and incomplete-value pointers until complete. '
        'Resolve each concrete blocker using the selected parent source and archive evidence. '
        'A review is model-authored evidence, not an infallible instruction: verify its source claims, '
        'numbers, blend direction and alleged reachable paths before adopting a fix. If a blocker rests on an '
        'unreachable path or a misquoted measurement, cite the exact counterevidence and explain why it is resolved '
        'without changing the estimator. Otherwise state the minimal model-chosen change that resolves it. '
        'Include a concise per-blocker resolution in the existing change/hypothesis text; do not add top-level '
        'submission fields. For each blocker, state the old claim, the corrected rule, and the exact source dependency '
        'that justifies it. Then check the COMPLETE revised formula, not just the changed phrase: operand units, '
        'variable definition order, masks, axes, preserved adjacent operations, and empty/zero cases must agree. '
        'Remove obsolete contradictory descriptions instead of appending another incompatible interpretation. '
        'Recheck all revised mechanism dependencies and the static counts-scaling counterfactual. '
        'Preserve the frozen scientific acceptance gates, data and baseline; do not lower thresholds to resolve a review. '
        'You may select a different recorded parent from archive.json when justified, while obeying its action/correctness constraints. '
        'State the actual mechanism, integration point, units, aggregation axes, estimator semantics, branch rule, '
        'expected observation and resource cost consistently in the six-field experiment proposal. '
        'Preserve aggregation axes and estimator semantics when claiming to implement an existing proposed operation. '
        'If an operation must change, explicitly revise the proposal and its hypothesis instead of silently substituting '
        'a different estimator and claiming exact implementation. '
        'Explicitly distinguish a per-dataset rule from a per-row rule, and list any new required function '
        'argument or body change; a call-site-only edit cannot silently become a different estimator. '
        'Recommendations are advisory, and neither the review nor a design claim is a measured result. '
        'Return the complete corrected experiment through submit_experiment; do not edit candidate files. '
        'The full review remains in proposal_review.json; this prompt gives only counts, not a truncated substitute.'
    )
