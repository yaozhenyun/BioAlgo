"""Compact controller facts and source locations for autonomous decisions.

No scores are recomputed here, and no candidate is imported or executed. These
views make existing measurements easier to read without promoting model prose,
diagnostic field names or equal aggregate scores to scientific evidence.
"""
import ast
import hashlib
import json
import math

from .copykat_protocol import FAMILIES, SCENARIOS


METRICS = ('PCC', 'Gain_AUC', 'Loss_AUC', 'Macro_AUC')


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _difference(a, b):
    return a - b if a is not None and b is not None else None


def _metric(row, method, name):
    cell = row.get('metrics', {}).get(method, {}).get(name, {})
    return {'value': _number(cell.get('mean')),
            'defined': _number(cell.get('defined')), 'planned': _number(cell.get('planned'))}


def _checks(gate):
    return {key: value for key, value in gate.get('checks', {}).items()
            if isinstance(key, str) and len(key) <= 80 and type(value) is bool}


def _supplemental_facts(summary):
    """Measured scalar development scores only; host truth/provenance stay private."""
    scalar=lambda value: value if (value is None or type(value) in (bool,int)
        or type(value) is float and math.isfinite(value)
        or isinstance(value,str) and len(value)<=160) else None
    top=('status','prepared_sha256','candidate_sha256','independent_patient_count','planned_regions',
         'qualification_policy_changed','held_out_validation')
    result={key:scalar(summary[key]) for key in top if key in summary}
    result['regions']=[]
    for region in summary.get('regions',[]):
        keys=('dataset_id','patient_id','section_id','partition','status','scoring_status',
              'full_input_call_fraction','common_bins','truth_bins','common_truth_coverage',
              'resource_measurement_available')
        row={key:scalar(region[key]) for key in keys if key in region}
        row['metrics']=[{key:scalar(value) for key,value in metric.items() if key in
            ('Method','Metric','Type','Value','Score','metric','value','PCC','SCC',
             'Gain_AUC','Loss_AUC','Macro_AUC','F1','F1_max')} for metric in region.get('metrics',[])]
        for key,fields in (
                ('callability',('n_callable','n_entries','performance_comparison_eligible')),
                ('profile_coverage',('spots_eligible','genes_total','genes_retained','minimum_call_fraction')),
                ('execution_summary',('status','exit_code','signal','elapsed_seconds','max_rss_kib','oom_confirmed','resource_provenance')),
                ('spatial_coordinate_audit',('status','planned_probes','passed_probes'))):
            row[key]={name:scalar(region.get(key,{}).get(name)) for name in fields}
        result['regions'].append(row)
    return result


def decision_facts(feedback, comparison=None):
    """Allowlisted scalar view, with explicit metric roles and unchanged gates.

    A supplied paired comparison must refer to this measured candidate and SHA.
    The caller already verifies archive bindings; this guards accidental use of
    another branch's table. Undefined and missing values remain null.
    """
    identity = feedback.get('measurement_identity', {})
    current_id, current_sha = identity.get('candidate_id'), identity.get('code_sha256')
    comparison = comparison or {}
    compared_identity = comparison.get('identity', {})
    has_comparison = bool(comparison.get('cases') or comparison.get('reference_free', {}).get('cases'))
    if has_comparison and (
            compared_identity.get('current_id') != current_id
            or compared_identity.get('current_code_sha256') != current_sha
            or compared_identity.get('parent_id') != identity.get('parent_id')):
        raise ValueError('Decision facts comparison identity does not match measured feedback')
    indexed = {}
    for case in comparison.get('cases', []):
        name = case.get('case_id')
        if name in indexed:
            raise ValueError('Duplicate comparison case in decision facts')
        indexed[name] = case

    gate = feedback.get('gates', {})
    facts = {
        'schema_version': 1, 'source': 'controller_measured_feedback',
        'identity': {key: identity.get(key) for key in ('candidate_id', 'parent_id', 'code_sha256')},
        'qualified': gate.get('qualified') if type(gate.get('qualified')) is bool else None,
        'checks': _checks(gate), 'scope': 'supplied_reference', 'per_seed': {}, 'cases': [],
        'interpretation_limits': [
            'Per-seed gate checks below are the acceptance facts; a majority of improved metric cells is not qualification.',
            'Equal aggregate scores do not establish identical prediction arrays or zero branch activations.',
            'Root cases and paired counts describe supplied-reference simulations only. Reference-free facts have a separate scope; legacy missing bindings remain unknown.',
            'Diagnostic scalars are candidate self-reports. A field name does not verify units or actual-parent attribution; inspect its emitted expression.',
            'The parent is the comparison identity, never baseline.py or an old label in a comment.',
            'max_rss_kib is a GNU-time report, not a container OOM measurement; small differences cannot prove a contract violation.',
        ],
    }
    if 'supplemental_real_development' in feedback:
        facts['supplemental_real_development']=_supplemental_facts(feedback['supplemental_real_development'])
        value=feedback.get('supplemental_complete')
        facts['supplemental_complete']=value if type(value) is bool else None
        facts['interpretation_limits'].append(
            'Supplemental completion is a separate execution/scoring requirement, not a new accuracy gate; '
            'qualified and checks retain the original primary policy. Supplemental scores are public development evidence.')
    for seed, seed_gate in gate.get('per_seed', {}).items():
        if not str(seed).isdigit():
            raise ValueError('Invalid decision-facts seed')
        policy = seed_gate.get('policy', gate.get('policy', {}))
        improvements = {}
        for family in FAMILIES:
            for metric, policy_key in (('PCC', 'simulation_pcc_improvement'),
                                       ('Macro_AUC', 'simulation_macro_auc_improvement')):
                key = family + '_' + metric
                value = _number(seed_gate.get('simulation_improvements', {}).get(key))
                required = _number(policy.get(policy_key))
                improvements[key] = {'delta_to_CopyKAT': value, 'required_delta': required,
                    'margin_to_required_delta': _difference(value, required),
                    'passed': _checks(seed_gate).get(key)}
        facts['per_seed'][str(seed)] = {'checks': _checks(seed_gate), 'simulation': improvements}

    seen = set()
    paired_counts = {'improved': 0, 'degraded': 0, 'equal': 0, 'unpaired_or_undefined': 0}
    for seed, rows in feedback.get('development_by_seed', {}).items():
        if not str(seed).isdigit():
            raise ValueError('Invalid decision-facts seed')
        for row in rows:
            family, scenario = row.get('family'), row.get('scenario')
            if family not in FAMILIES or scenario not in SCENARIOS:
                raise ValueError('Unexpected decision-facts case')
            case_id = f'{seed}/{family}/{scenario}'
            if case_id in seen:
                raise ValueError('Duplicate decision-facts case')
            seen.add(case_id)
            paired = indexed.get(case_id, {})
            failures = row.get('failures')
            case = {'case_id': case_id, 'metrics': {},
                    'failed_worlds': len(failures) if isinstance(failures, list) else None,
                    'negative_controls': {key: [_number(x) for x in row.get(key, [])]
                        for key in ('coverage', 'negative_rmse', 'negative_altered_fraction')}}
            for metric in METRICS:
                current, baseline = _metric(row, 'candidate', metric), _metric(row, 'CopyKAT', metric)
                pair = paired.get('metrics', {}).get(metric, {}).get('candidate', {})
                parent = _number(pair.get('parent', {}).get('value'))
                delta = None
                if pair.get('status') == 'paired':
                    if _number(pair.get('current', {}).get('value')) != current['value']:
                        raise ValueError('Paired metric disagrees with measured decision fact')
                    delta = _difference(current['value'], parent)
                    if _number(pair.get('delta')) != delta:
                        raise ValueError('Paired delta disagrees with measured decision fact')
                case['metrics'][metric] = {'candidate': current, 'CopyKAT': baseline,
                    'delta_to_CopyKAT': _difference(current['value'], baseline['value']),
                    'parent': parent, 'delta_to_parent': delta}
                if metric in ('PCC', 'Macro_AUC'):
                    kind = 'unpaired_or_undefined' if delta is None else (
                        'improved' if delta > 0 else 'degraded' if delta < 0 else 'equal')
                    paired_counts[kind] += 1
            facts['cases'].append(case)
    facts['paired_PCC_Macro_AUC_counts'] = paired_counts
    facts['worst_PCC_gaps_to_CopyKAT'] = sorted([
        {'case_id': c['case_id'], 'delta': c['metrics']['PCC']['delta_to_CopyKAT']}
        for c in facts['cases'] if c['metrics']['PCC']['delta_to_CopyKAT'] is not None
    ], key=lambda item: item['delta'])[:8]
    facts['largest_PCC_regressions_from_parent'] = sorted([
        {'case_id': c['case_id'], 'delta': c['metrics']['PCC']['delta_to_parent']}
        for c in facts['cases'] if c['metrics']['PCC']['delta_to_parent'] is not None
        and c['metrics']['PCC']['delta_to_parent'] < 0
    ], key=lambda item: item['delta'])[:8]
    real = feedback.get('real_public_selection', {})
    facts['real'] = {'status': real.get('status') if real.get('status') in
                     ('completed', 'failed', 'not_measured') else 'unknown', 'metrics': {}}
    for metric in METRICS:
        current = _number(real.get('candidate', {}).get(metric))
        baseline = _number(real.get('CopyKAT', {}).get(metric))
        pair = comparison.get('real', {}).get('metrics', {}).get(metric, {}) if has_comparison else {}
        parent = _number(pair.get('parent', {}).get('value'))
        delta = None
        if pair.get('status') == 'paired':
            if _number(pair.get('current', {}).get('value')) != current:
                raise ValueError('Paired real metric disagrees with measured decision fact')
            delta = _difference(current, parent)
            if _number(pair.get('delta')) != delta:
                raise ValueError('Paired real delta disagrees with measured decision fact')
        facts['real']['metrics'][metric] = {'candidate': current, 'CopyKAT': baseline,
            'delta_to_CopyKAT': _difference(current, baseline), 'parent': parent,
            'delta_to_parent': delta}
    facts['real']['resource_report'] = {key: _number(real.get('execution_summary', {}).get(key))
        for key in ('exit_code', 'signal', 'elapsed_seconds', 'max_rss_kib')}
    if 'patients' in real:
        patients = {}
        from .copykat_cohort import VERSION as COHORT_VERSION, PATIENTS as COHORT_PATIENTS
        allowed_patients = COHORT_PATIENTS if gate.get('policy', {}).get('version') == COHORT_VERSION else ('P2', 'P6')
        for patient, item in real['patients'].items():
            if patient not in allowed_patients:
                raise ValueError('Unexpected real patient in controller facts')
            paired = comparison.get('real', {}).get('patients', {}).get(patient, {})
            metrics = {}
            for metric in METRICS:
                current = _number(item.get('candidate', {}).get(metric))
                baseline = _number(item.get('CopyKAT', {}).get(metric))
                pair = paired.get('metrics', {}).get(metric, {})
                parent = _number(pair.get('parent', {}).get('value'))
                delta = None
                if pair.get('status') == 'paired':
                    if _number(pair.get('current', {}).get('value')) != current:
                        raise ValueError('Paired patient metric disagrees with measured decision fact')
                    delta = _difference(current, parent)
                    if _number(pair.get('delta')) != delta:
                        raise ValueError('Paired patient delta disagrees with measured decision fact')
                metrics[metric] = {'candidate': current, 'CopyKAT': baseline,
                    'delta_to_CopyKAT': _difference(current, baseline), 'parent': parent,
                    'delta_to_parent': delta}
            patients[patient] = {'status': item.get('status', 'not_measured'), 'metrics': metrics,
                'full_coverage': _number(item.get('full_coverage')),
                'domain_coverage': _number(item.get('domain_coverage'))}
        facts['real']['patients'] = patients

        facts['real']['image_ablation'] = real.get('image_ablation', {})
        if gate.get('policy', {}).get('version') == COHORT_VERSION:
            facts['real']['cohort'] = {
                'weighting': 'One equal weight per patient after section-profile aggregation',
                'mean_metrics': {key: _number(value) for key, value in gate.get('real_equal_patient_metrics', {}).items()},
                'mean_deltas_to_CopyKAT': {key: _number(value) for key, value in gate.get('real_equal_patient_improvements', {}).items()},
                'joint_improved_patients': _number(gate.get('real_joint_improved_patient_count')),
                'he_mean_deltas': {key: _number(value) for key, value in gate.get('he_equal_patient_improvements', {}).items()},
                'he_improved_patients': _number(gate.get('he_improved_patient_count')),
            }
    from .reference_free_evidence import compact_reference_facts
    facts['real']['reference_capability'] = compact_reference_facts(
        real.get('reference_capability', {}), comparison.get('reference_free'), compared_identity)
    # This is the complete logical scalar view, not one transport file. The
    # controller packages it through lossless decision/evidence pages before
    # worker delivery; scientific values and canonical citation paths stay intact.
    json.dumps(facts, ensure_ascii=False, allow_nan=False)
    return facts


def diagnostic_source_index(source):
    """Point at emitted scalar expressions and matching dictionary definitions.

    Exact source excerpts, not an inferred dependency graph. Aliases, dynamic
    formatting and repeated keys are unresolved, never guessed to be units.
    """
    result = {'schema_version': 1, 'source_sha256': hashlib.sha256(source.encode('utf-8')).hexdigest(),
              'status': 'partial_static_index', 'semantics_verified': False, 'emissions': [], 'definitions': [],
              'limitations': 'Potential literal-marker call sites only, not a complete diagnostic directory, runtime coverage or verified variable meanings. Dynamic formatting and emitters may be absent. Read whole functions and guards; duplicate dictionary keys here may belong to different scopes.'}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        result['status'] = 'invalid_syntax'
        return result
    keys = set()
    nodes = list(ast.walk(tree))
    markers = ('[bioalgo-diagnostic]', '[candidate] LOO null calibration:',
               '[candidate] depth shrinkage:', '[candidate] smoothing:')
    def excerpt(node):
        text = ast.get_source_segment(source, node) or ''
        return {'line_start': node.lineno, 'line_end': node.end_lineno,
                'source': text if len(text) <= 6000 else text[:6000],
                'complete': len(text) <= 6000}
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        # Potential print/log calls, including recognized legacy f-string formats.
        # No inference that any of these calls actually ran is permitted.
        if not any(isinstance(child, ast.Constant) and isinstance(child.value, str)
                   and (any(marker in child.value for marker in markers)
                        or ('[candidate]' in child.value and 'low-depth branch' in child.value))
                   for child in ast.walk(node)):
            continue
        result['emissions'].append(excerpt(node))
        for child in ast.walk(node):
            if isinstance(child, ast.Subscript) and isinstance(child.slice, ast.Constant) and isinstance(child.slice.value, str):
                keys.add(child.slice.value)
    for node in nodes:
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value in keys:
                    result['definitions'].append({'key': key.value, **excerpt(value)})
    if len(json.dumps(result, ensure_ascii=False).encode('utf-8')) > 240000:
        raise ValueError('Diagnostic source index exceeds worker-file budget')
    return result
