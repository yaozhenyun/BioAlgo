"""Read-only presentation of existing supplemental measurements and frozen baselines."""
from pathlib import Path
import math

from .util import read_json, sha256


def _bound_json(binding):
    path = Path(binding['path'])
    if sha256(path) != binding['sha256']:
        raise ValueError('Supplemental presentation source binding changed')
    return read_json(path)


_COMMON_METRICS = ('PCC', 'Gain_AUC', 'Loss_AUC', 'Macro_AUC')


def _defined_common_metrics(row):
    return all(type(row.get(method, {}).get(key)) in (int, float)
               and math.isfinite(row[method][key])
               for method in ('candidate', 'CopyKAT') for key in _COMMON_METRICS)


def _verified_common_domain(score):
    return (score.get('status') == 'completed' and score.get('fixed_domain_verified') is True
            and score.get('domain_coverage') == 1.0)


def _common_status(score):
    if not score:
        return 'not_measured'
    if score.get('status') != 'completed':
        return score.get('status', 'not_measured')
    return 'completed' if _verified_common_domain(score) and _defined_common_metrics(score) else 'incomplete'


def supplemental_report_cases(prepared, measured=None, comparison=None, baseline=None, *, candidate_sha256=None):
    """No scoring, candidate execution, or new scientific artifacts are performed."""
    if not prepared:
        return []
    measured, comparison, baseline = measured or {}, comparison or {}, baseline or {}
    if measured and (measured.get('prepared_sha256') != prepared.get('prepared_sha256') or
            candidate_sha256 and measured.get('candidate', {}).get('code_sha256') != candidate_sha256):
        raise ValueError('Supplemental presentation measurement identity differs')
    if comparison and (comparison.get('candidate_sha256') != candidate_sha256 or
            comparison.get('prepared_sha256') != prepared.get('prepared_sha256')):
        raise ValueError('Supplemental presentation comparison identity differs')
    if comparison and (not baseline.get('manifest') or not baseline.get('baseline_digest')
            or comparison.get('baseline_digest') != baseline['baseline_digest']
            or comparison.get('baseline_manifest') != baseline['manifest']):
        raise ValueError('Supplemental presentation comparison and display baseline bindings differ')
    frozen = {}
    if baseline.get('manifest'):
        manifest = _bound_json(baseline['manifest'])
        if manifest.get('baseline_digest') != baseline.get('baseline_digest'):
            raise ValueError('Supplemental presentation baseline identity differs')
        for binding in manifest.get('regions', []):
            region = _bound_json(binding)
            frozen[region['dataset_id']] = region
    rows = {row['dataset_id']: row for row in measured.get('rows', [])}
    scores = {row['dataset_id']: row for row in comparison.get('regions', [])}
    result = []
    for case in prepared.get('cases', []):
        name = case['id']; row = rows.get(name, {}); summary = row.get('summary', {})
        fixed = frozen.get(name, {}); score = scores.get(name, {})
        application = _bound_json(row['application']) if row.get('application') else {}
        if application and candidate_sha256 and application.get('candidate_sha256') != candidate_sha256:
            raise ValueError('Supplemental presentation application belongs to another candidate')
        general = {item['Metric']: item.get('Value') for item in summary.get('metrics', [])
                   if item.get('Method') == 'Candidate'}
        if all(isinstance(general.get(key), (int, float)) for key in ('Gain_AUC', 'Loss_AUC')):
            general['Macro_AUC'] = (general['Gain_AUC'] + general['Loss_AUC']) / 2
        # Keep the common-domain table empty when its region comparison is absent;
        # the independent candidate/DNA values remain available as profile_metrics.
        metrics = dict(score) if score else {
            'candidate': {} if comparison else general, 'CopyKAT': {},
            'full_coverage': summary.get('full_input_call_fraction')}
        if comparison:
            measurement_status = _common_status(score)
            metric_domain = ('Frozen common CopyKAT/DNA domain; candidate and CopyKAT use identical bins.'
                if _verified_common_domain(score) else
                'Frozen common CopyKAT/DNA comparison ' + measurement_status +
                '; identical-bin comparison is not verified for this region. Independent candidate/DNA profile metrics remain separate.')
        else:
            measurement_status = summary.get('scoring_status', summary.get('status', 'not_measured'))
            metric_domain = 'Supplemental candidate/DNA scoring domain; no common-domain CopyKAT comparison is available.'
        metrics['callability'] = summary.get('callability', {})
        metrics['profile_coverage'] = summary.get('profile_coverage', {})
        aligned = None
        if row.get('score'):
            _bound_json(row['score'])
            possible = Path(row['score']['path']).parent / 'aligned_cn.tsv'
            if possible.is_file():
                aligned = str(possible)
        result.append({
            'id': 'supplemental-' + name, 'patient_id': case['patient_id'], 'region_id': name,
            'data_group': 'supplemental_real', 'observation_manifest': case['observation'],
            'prediction': application.get('prediction') if application.get('status') == 'completed' else None,
            'baseline_raw': fixed.get('official_raw'), 'aligned_cn_tsv': aligned,
            'aligned_cn_binding': {'path': aligned, 'sha256': sha256(aligned)} if aligned else None,
            'status': measurement_status, 'metrics': metrics,
            'metric_domain_description': metric_domain,
            'dna_axis_label': 'Chromosome (100-kb candidate/DNA scoring bins; bounded display sampling)',
            'dna_domain_description': ('Existing candidate/DNA scored profile on its own intersection; differs from the '
                'frozen common CopyKAT comparison domain. It contains no current common-domain CopyKAT profile.'),
            'profile_metrics': general,
            'description': ('Same-region adjacent bulk DNA model estimates; no per-spot DNA or WGD truth. '
                'Repeated regions are grouped by patient. Native CopyKAT heatmap uses official gene-ID scores '
                'mapped to source observation IDs; raw genomic coordinates are not used. ' + str(summary.get('scope', ''))),
        })
    for patient in comparison.get('patient_metrics', []):
        expected_regions = {case['id'] for case in prepared.get('cases', []) if case['patient_id'] == patient['patient_id']}
        recorded_regions = patient.get('regions', [])
        complete = (bool(expected_regions) and len(recorded_regions) == len(expected_regions)
            and set(recorded_regions) == expected_regions and _defined_common_metrics(patient)
            and all(_common_status(scores.get(name, {})) == 'completed' for name in expected_regions))
        result.append({'id': 'supplemental-' + patient['patient_id'] + '-patient',
            'patient_id': patient['patient_id'], 'data_group': 'supplemental_real',
            'patient_aggregate': True, 'metrics_only': True,
            'metrics': {'candidate': patient.get('candidate', {}), 'CopyKAT': patient.get('CopyKAT', {})},
            'status': 'completed' if complete else 'incomplete',
            'metric_domain_description': ('Equal-region mean of frozen common-domain metrics.' if complete else
                'Incomplete patient comparison: at least one expected region comparison or metric is missing, failed, or undefined. Recorded values are not imputed.'),
            'description': 'Patient-level metric summary only. Each region has separate matched bulk DNA; no synthetic aggregate genomic or spot truth.'})
    return result
