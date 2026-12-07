"""Bounded planning instructions protect semantics without running a candidate."""
import json

from bioalgo.campaign_planning import (
    MECHANISM_EVIDENCE_RULES, proposal_review_prompt, proposal_revision_prompt,
)


def test_shared_rules_require_source_dependency_and_static_counterfactual_evidence():
    rules = MECHANISM_EVIDENCE_RULES
    for requirement in (
        'raw observed counts, masks, per-row normalization, or a shared reference profile',
        'units, aggregation axes, numerator/denominator direction',
        'hold masks and the shared reference profile fixed',
        'scale the observed counts of one non-reference row',
        'uniformly dilute all observed counts, including reference rows, with masks fixed',
        'both the derived shared reference and the statistic',
        'distinct interventions',
        'equal masks across rows',
        'Within-input ranks or quantiles retain a fixed selected fraction',
        'a rank-only rule cannot claim absolute-depth specificity',
        'normalization or ratios that cancel',
        'invariant, do not claim that it detects',
        'Use source reasoning or, only when explicitly available, probe_source for a small synthetic counterexample',
        'No generic execution, patient arrays or benchmark runs are available',
        'Finite probes are not universal proofs or measured performance',
        'missing evidence remains unknown',
    ):
        assert requirement in rules


def test_shared_rules_check_blend_sign_reachability_and_refuted_scalar_tuning():
    rules = MECHANISM_EVIDENCE_RULES
    for requirement in (
        'output = w*own + (1-w)*target',
        'increasing w increases own-value retention, not target pull',
        'floor, cap, protection mask or later stage',
        'entry point through early returns, reference-cardinality guards',
        'cleaning retention bounds',
        'adequate intervention coverage',
        'do not repeat another slope/cap/threshold adjustment',
        'distinct statistical mechanism',
        'Under-coverage is inconclusive',
        'within the allowed archive/action constraints',
    ):
        assert requirement in rules


def test_review_requires_material_reachable_blockers_and_preserves_contract_verbatim():
    contract = 'FROZEN_POLICY_SENTINEL\ncoverage >= 0.95; metric_delta >= 0.005; memory = 6 GiB'
    prompt = proposal_review_prompt(contract)
    assert prompt.count(contract) == 1
    assert prompt.count(MECHANISM_EVIDENCE_RULES) == 1
    for requirement in (
        'exact proposal claim', 'source file/lines or approved metric pointer',
        'a reachable input regime and entry-to-failure condition chain',
        'contract requirement that is violated',
        'identify the materially different implementations left unresolved',
        'A wrong prose number, line citation, or copied hash is a recommendation',
        'canonical parent binding and intended implementation remain unambiguous',
        'Small historical RSS differences',
        'do not by themselves block a faithfully implementable experiment',
        'A demonstrated execution-contract violation remains blocking',
        'not grounds to predict performance or impose new scientific gates',
        'new mechanism is allowed',
    ):
        assert requirement in prompt
    # Generic rules do not prescribe this run's estimator, experiment or numeric gate.
    for forbidden in ('den_all', 'DEPTH_STEEP', 'SMOOTH_HALF', 'round-003', 'CopyKAT'):
        assert forbidden not in prompt


def test_revision_retains_original_task_without_blindly_adopting_review_claims():
    base = 'ORIGINAL_TASK: preserve all current choices and constraints.'
    review = {'blockers': [{'id': 'B1', 'claim': 'DO_NOT_EMBED_REVIEW_CONTENT'}], 'recommendations': []}
    unchanged = json.dumps(review, sort_keys=True)
    prompt = proposal_revision_prompt(base, review)
    assert prompt.startswith(base)
    assert json.dumps(review, sort_keys=True) == unchanged
    assert 'DO_NOT_EMBED_REVIEW_CONTENT' not in prompt
    assert prompt.count(MECHANISM_EVIDENCE_RULES) == 1
    for requirement in (
        'proposal_review.json and previous_experiment.json',
        'follow pagination and incomplete-value pointers until complete',
        'not an infallible instruction',
        'unreachable path or a misquoted measurement',
        'cite the exact counterevidence',
        'minimal model-chosen change',
        'existing change/hypothesis text; do not add top-level submission fields',
        'per-dataset rule from a per-row rule',
        'new required function argument or body change',
        'Preserve the frozen scientific acceptance gates',
        'submit_experiment; do not edit candidate files',
    ):
        assert requirement in prompt


def test_revision_deduplicates_shared_rules_and_keeps_large_review_out_of_prompt():
    base = 'Base manager task.\n' + MECHANISM_EVIDENCE_RULES + '\n' + 'x' * 18000
    review = {'blockers': ['review_only_marker_' * 3000], 'recommendations': []}
    assert len(json.dumps(review).encode('utf-8')) < 64000
    prompt = proposal_revision_prompt(base, review)
    assert prompt.startswith(base)
    assert prompt.count(MECHANISM_EVIDENCE_RULES) == 1
    assert 'review_only_marker_' not in prompt
    assert len(prompt) < 40000
    # Source-bound finite probes and variable-definition checks add explicit protections.
    # Keep a finite instruction budget while the assembled task remains below 40000.
    assert len(MECHANISM_EVIDENCE_RULES) < 6000
