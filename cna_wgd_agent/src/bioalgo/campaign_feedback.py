"""Bound decision previews through evidence references; never truncate numeric facts."""
from copy import deepcopy
import json

from .util import stable_hash, redact


def parent_decision_summary(summary):
    """Small routing preview; complete parent evidence remains independently readable."""
    from .feedback_preview import bounded_evidence_preview
    return bounded_evidence_preview(summary, summary, 'parent_summary.json')


def decision_summary(feedback):
    """Bound prompt cost independently of the number of measured cases."""
    from .feedback_preview import bounded_evidence_preview
    keys=('measurement_identity','measurement_scope','comparison_summary','gates','input_semantics',
          'real_public_selection','model_generation_failure','code_review','syntax_or_revision_failure',
          'delivery_replay_failure','release_evidence_rejected','consumed_validation','historical_failures',
          'supplemental_real_development','supplemental_complete','supplemental_release_evidence_rejected')
    selected={key:feedback[key] for key in keys if key in feedback}
    return bounded_evidence_preview(selected, feedback, 'feedback.json')


def encode_feedback(feedback, max_chars=20000):
    def encode(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))

    def fits(text):
        # Worker initial files have a byte ceiling as well as prompt character
        # budgets. Unicode analyst prose must not bypass the file ceiling.
        return len(text) <= max_chars and len(text.encode('utf-8')) <= 256000

    raw = encode(feedback)
    if fits(raw):
        return raw

    def bound(value, limit):
        if isinstance(value, str) and len(value) > limit:
            marker = ' [...diagnostic excerpt...] '
            available = max(2, limit - len(marker))
            head = max(1, available // 4)
            return value[:head] + marker + value[-(available-head):]
        if isinstance(value, dict):
            return {k: bound(v, limit) for k, v in value.items()}
        if isinstance(value, list):
            return [bound(v, limit) for v in value]
        return value

    for limit in (1000, 300, 120, 60):
        compact = bound(feedback, limit)
        compact['feedback_summary'] = {
            'full_feedback_sha256': stable_hash(feedback),
            'diagnostics_are_excerpts': True,
            'all_numeric_values_checks_and_list_entries_retained': True,
        }
        text = encode(compact)
        if fits(text):
            return text
    raise ValueError('Campaign feedback exceeds context budget without dropping measured evidence')


def with_generation_failure(feedback, error):
    """Keep the last scientific evidence; repeated API failures do not nest it."""
    updated = deepcopy(feedback)
    previous = updated.get('model_generation_failure', {})
    updated['model_generation_failure'] = {
        'category': error.category,
        'reason': redact(error),
        'consecutive_failures': previous.get('consecutive_failures', 0) + 1,
    }
    if error.category == 'development_clarification':
        updated['model_generation_failure']['development_blocker'] = deepcopy(
            (error.diagnostic or {}).get('development_blocker'))
        updated['model_generation_failure']['next_action'] = (
            'Review the developer claim against the cited plan and original contract. '
            'Resolve the implementation question explicitly in the next experiment, or explain '
            'why it is not a blocker. Do not lower acceptance gates or treat this as measured performance.')
    return updated


def validate_submission(result, artifacts, verify_artifact, validator=None):
    """Only model artifact contract errors become retryable model failures.

    Source sealing and evaluator errors are deliberately outside this boundary.
    """
    from .provider import ProviderError
    try:
        for item in artifacts:
            verify_artifact(result, item)
        if validator:
            validator(result)
    except (ValueError, KeyError, TypeError) as exc:
        raise ProviderError('model_output', 'Invalid model submission: ' + redact(exc)) from exc
    return result
