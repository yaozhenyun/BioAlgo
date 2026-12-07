"""Exact machine contracts and structured, denominator-preserving feedback."""
from copy import deepcopy
import json

from .execution import validate_execution_limits
from .autonomous_gates import validate_policy
from .util import stable_hash


def revision_instruction(feedback):
    """Route work by observed failure stage, without prescribing an algorithm."""
    engineering_keys = {'syntax_or_revision_failure', 'code_review', 'review_contract_error',
                        'model_generation_failure', 'real_execution_failure'}
    checks = feedback.get('input_semantics', {})
    semantics_failed = isinstance(checks, dict) and any(
        isinstance(value, dict) and value.get('status') == 'failed' for value in checks.values())
    batches_failed = any(isinstance(row, dict) and
        (row.get('failure') or row.get('failures') or row.get('failed', 0))
        for key in ('development', 'previous_validation_now_consumed_as_development')
        for row in feedback.get(key, []))
    gate_execution_failed = feedback.get('gates', {}).get('checks', {}).get('no_execution_failures') is False
    if engineering_keys & set(feedback) or semantics_failed or batches_failed or gate_execution_failed:
        return ('CURRENT TASK: minimal correctness repair. Fix the reported syntax, review blockers, '
                'input semantics or execution failure first. Preserve the existing statistical mechanism '
                'and parameters unless a change is necessary to resolve that concrete defect. Defer '
                'optional mechanism changes and unrelated refactors until the corrected candidate is '
                'measured. You must write the complete repaired candidate yourself.')
    if any(key in feedback for key in ('gates', 'real_public_selection', 'previous_validation_now_consumed_as_development')):
        return ('CURRENT TASK: measured performance improvement. Use the supplied metric failures and '
                'analysis to choose a testable revision of the statistical mechanism or parameters. '
                'Preserve established input correctness and all fixed evaluation gates. Write the '
                'complete revised candidate yourself.')
    return ('CURRENT TASK: propose an evidence-grounded improvement over the supplied predecessor. '
            'Preserve its valid input semantics and use the frozen qualification requirements. '
            'Write the complete candidate yourself; no later manual changes will be made.')


def machine_contract(config, protocol):
    from .binning_contract import campaign_resolution
    from .binning import binning_policy
    resolution = campaign_resolution(config)
    return {
        **resolution, 'binning_policy': binning_policy(resolution['genes_per_bin']),
        'execution_limits': validate_execution_limits(protocol.get('execution_limits', config.get('execution_limits'))),
        'execution_limit_scope': 'execution_limits applies to development, qualification and full real-data runs. The separate semantics limits apply only to small semantic probes bounded by maximum_entries; do not apply the semantics memory cap to the full real-data dimensions',
        'simulation_timeout_seconds': config.get('candidate_timeout_seconds', 180),
        'real_timeout_seconds': protocol['timeout_seconds'],
        'semantics': {'timeout_seconds': config.get('candidate_timeout_seconds', 180),
                      'memory_limit': '1g', 'cpu_limit': 1, 'maximum_entries': 1_000_000},
        'inputs': {
            'counts': 'Nonnegative integer counts, shape (spots, genes); observed zero is valid data',
            'count_mask': 'Boolean same shape as counts; True=observed/assayed, False=missing. Fixed polarity; never infer or reverse it',
            'reference_mask': 'Boolean shape (spots,); supplied calibration references may be contaminated; not independent tumor truth',
            'limited_references': 'The mask may contain zero or one reference. State the supported regimes in design.md; return valid predictions if supported or explicitly abstain with a valid all-False callable_mask. Reference-free inference is permitted when justified by declared assumptions. Input-handling checks do not validate its accuracy or create normal-reference labels',
            'starts_ends': 'Integer 0-based half-open gene intervals; nonnegative starts and ends greater than starts',
            'genomic_order': 'Normal gene views are ordered within chromosome; semantic probes permute matching counts, masks, genomic axes and gene_to_bin together. Output uses the fixed canonical bin axis',
            'coordinate_ties': 'Genomic coordinates may tie: genes can share a start or the complete start/end interval while their opaque gene_ids differ. Reordering gene columns together with every gene axis and gene_to_bin must leave predictions and the complete callable_mask unchanged on the canonical bin axis, including tied coordinates. Gene IDs identify columns; they are not biological labels or encoded genomic positions',
            'ids': 'Opaque aligned spot/gene/section IDs; supplied spot_ids and gene_ids are present and unique within their axes, validated before execution. No truth or scenario meaning may be inferred. Handling absent or duplicate IDs is outside the valid-input contract',
            'bins': 'Host-owned gene_to_bin, bin_ids, bin_chromosomes, bin_starts, bin_ends and bin_gene_counts; all input genes assigned exactly once; no chromosome-crossing or expression-selected domains',
            'unavailable': 'No spatial coordinates, images, alleles, DNA or private truth are provided'},
        'outputs': 'relative_cna floating log2_relative_expression and boolean callable_mask, both (spots, bins); called values finite. Wholly unassayed bins and zero-depth spots are uncallable. Optional clone_profiles use (clones, bins). Aggregate to bins early; do not first allocate gene-resolution CNA predictions and compress at save time',
        'scoring': {
            'simulation_cna_threshold': 0.25,
            'gain_rule': 'relative_cna > 0.25',
            'loss_rule': 'relative_cna < -0.25',
            'units': 'log2_relative_expression',
            'threshold_policy': 'Fixed evaluator threshold; do not replace gain/loss thresholds or rescale outputs to bypass it. Oracle threshold sweeps are diagnostics, not qualification evidence',
            'coverage_policy': 'Preserve all entries called by the frozen baseline. Low-depth or uncertain entries cannot be dropped to improve metrics when the baseline calls them. Full-domain coverage and all planned/defined denominators remain enforced',
            'qualification_policy': validate_policy(config.get('qualification'))},
        'review_policy': 'Contract guarantees are authoritative. Missing extra capabilities or automatic mask-polarity detection are not blockers. Reproducible bugs violating this contract remain blockers',
    }


def feedback_for_model(feedback, *, max_chars=16000):
    """Keep complete JSON, every check, and all method/scenario denominators.

    Duplicate gate scenario tables are omitted only when the detailed batch
    table is already present. Verbose diagnostics are summarized with counts,
    hashes and explicit omitted-item counts; numerical checks are never changed.
    """
    original = deepcopy(feedback)
    batch_keys = ('development', 'previous_validation_now_consumed_as_development')
    priority = ('gates', 'input_semantics', 'real_public_selection', 'analysis',
                'syntax_or_revision_failure', 'code_review', 'model_generation_failure')

    def serialize(data):
        ordered = {key: data[key] for key in priority if key in data}
        ordered.update({key: value for key, value in data.items() if key not in ordered})
        return json.dumps(ordered, ensure_ascii=False, separators=(',', ':'))

    complete = serialize(original)
    if len(complete) <= max_chars:
        return complete

    def bounded(value, limit):
        if isinstance(value, str):
            if len(value) <= limit:
                return value
            marker = ' [...] '
            # Exception tracebacks end with the root cause. Preserve both ends,
            # reserving most of a small excerpt for that final diagnostic.
            available = max(2, limit - len(marker))
            head = max(1, available // 4)
            return value[:head] + marker + value[-(available - head):]
        if isinstance(value, dict):
            return {key: bounded(item, limit) for key, item in value.items()}
        if isinstance(value, list):
            return [bounded(item, limit) for item in value]
        return value

    for text_limit, analysis_limit, diagnostic_samples in ((240, 4000, 3), (120, 2000, 1), (60, 500, 0)):
        data = bounded(original, text_limit)
        if 'analysis' in original:
            data['analysis'] = bounded(original['analysis'], analysis_limit)
        gate = data.get('gates')
        raw_gate = original.get('gates')
        if isinstance(gate, dict):
            if any(key in original for key in batch_keys) and 'scenarios' in gate:
                gate.pop('scenarios')
                gate['scenario_details'] = 'All method/scenario rows retained in batch feedback'
            for key in ('errors', 'missing', 'unexpected', 'duplicates'):
                values = raw_gate.get(key)
                if isinstance(values, list) and len(values) > diagnostic_samples:
                    gate[key] = {'count': len(values), 'samples': bounded(values[:diagnostic_samples], text_limit),
                                 'omitted': len(values) - diagnostic_samples, 'full_sha256': stable_hash(values)}
        for key in batch_keys:
            if key not in original:
                continue
            rows = []
            for raw in original[key]:
                row = deepcopy(raw)
                failures = row.pop('failures', [])
                row['failed'] = len(failures)
                row['failure_examples'] = bounded(failures[:diagnostic_samples], text_limit)
                row['failure_examples_omitted'] = max(0, len(failures) - diagnostic_samples)
                if failures:
                    row['failures_sha256'] = stable_hash(failures)
                # Preserve every planned/defined denominator and numeric value.
                rows.append(row)
            data[key] = rows
        if isinstance(data.get('code_review'), dict):
            review = data['code_review']
            for key in ('blockers', 'recommendations'):
                values = original['code_review'].get(key)
                if isinstance(values, list) and len(values) > 8:
                    review[key] = {'count': len(values), 'samples': bounded(values[:8], text_limit),
                                   'omitted': len(values) - 8, 'full_sha256': stable_hash(values)}
        data['feedback_summary'] = {'complete_json': True, 'full_feedback_sha256': stable_hash(original),
            'all_method_scenario_rows_and_metric_denominators_retained': True,
            'diagnostics_are_excerpts': data != original}
        encoded = serialize(data)
        if len(encoded) <= max_chars:
            return encoded
    raise ValueError('Feedback cannot fit without omitting required checks or denominators')
