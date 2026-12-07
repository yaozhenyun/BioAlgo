"""Sequential, bound real-patient executions and image ablations for v2.

Prepared views are controller-owned; candidates never receive domains, DNA,
CopyKAT outputs or patient annotation tables. All real sections are evaluated.
"""
from pathlib import Path

from .autonomous_inputs import prepare_dense_protocol
from .autonomous_runtime import Journal
from .copykat_capabilities import prepare_capability_view, verify_image_pair
from .copykat_real_suite import load_real_suite, score_partial_real_suite
from .real_execution import apply_candidate
from .util import read_json, write_json, sha256, redact


def prepare_multimodal_inputs(root, suite_path, output, *, limits, maximum_entries=80_000_000):
    root, output = Path(root).resolve(), Path(output).resolve()
    suite = load_real_suite(root, suite_path)
    dense = prepare_dense_protocol(root, suite['protocol'], output / 'dense',
                                   execution_limits=limits, maximum_entries=maximum_entries)
    protocol = read_json(dense['protocol'])
    datasets = {case['section_id']: case for case in protocol['datasets']}
    if len(datasets) != len(protocol['datasets']) or set(datasets) != {s['id'] for s in suite['sections']}:
        raise ValueError('Dense protocol does not cover exactly the frozen real suite')
    sections = {}
    for section in suite['sections']:
        sid = section['id']
        case = datasets[sid]
        observation = Path(case['observation'])
        source = read_json(observation).get('source_files', {}).get('autonomous_dense_source_manifest', {})
        if (case['patient_id'] != section['patient_id'] or read_json(observation)['id'] != section['dataset_id']
                or source.get('sha256') != section['observation_sha256']):
            raise ValueError('Prepared RNA does not correspond to frozen patient/section: ' + sid)
        # Two independent immutable views have identical references/RNA. A
        # supplied mode may naturally contain no references (all P2 sections).
        without_he = prepare_capability_view(observation, output / 'views' / sid / 'rna')
        with_he = prepare_capability_view(observation, output / 'views' / sid / 'he', with_image=True)
        pair = verify_image_pair(with_he, without_he)
        sections[sid] = {**section, 'dense_observation': str(observation),
                         'with_he': with_he, 'without_he': without_he, 'pair': pair}
    result = {'kind': 'prepared_multimodal_real_suite_v2', 'suite_manifest': suite['manifest'],
              'suite_sha256': sha256(suite['manifest']), 'protocol': dense['protocol'],
              'sections': sections, 'execution_limits': limits}
    write_json(output / 'prepared.json', result)
    return result


def validate_prepared_suite(root, suite_path, prepared):
    suite = load_real_suite(root, suite_path)
    if (prepared.get('kind') != 'prepared_multimodal_real_suite_v2'
            or prepared.get('suite_sha256') != sha256(suite['manifest'])
            or Path(prepared.get('suite_manifest', '')).resolve() != Path(suite['manifest'])):
        raise ValueError('Prepared suite binding differs from configured frozen suite')
    sections = prepared.get('sections', {})
    if set(sections) != {s['id'] for s in suite['sections']}:
        raise ValueError('Prepared real suite omits or adds sections')
    for section in suite['sections']:
        actual = sections[section['id']]
        for key in ('id', 'dataset_id', 'patient_id', 'observation', 'domain', 'observation_sha256', 'domain_sha256'):
            if actual.get(key) != section[key]:
                raise ValueError('Prepared section identity changed: ' + key)
        from .observations import ObservationReader, local_file
        import numpy as np
        dense = Path(actual['dense_observation']).resolve()
        dense_meta = read_json(dense)
        source = dense_meta.get('source_files', {}).get('autonomous_dense_source_manifest', {})
        if (source.get('sha256') != section['observation_sha256']
                or Path(source.get('name', '')).resolve() != Path(section['observation']).resolve()):
            raise ValueError('Dense source differs from frozen section observation')
        dense_arrays = local_file(dense.parent, dense_meta['arrays_file'])
        dense_digest = sha256(dense_arrays)
        for mode in ('with_he', 'without_he'):
            view = Path(actual[mode]).resolve()
            meta = read_json(view)
            parent = meta.get('source_files', {}).get('capability_source', {})
            if (Path(parent.get('name', '')).resolve() != dense or parent.get('sha256') != sha256(dense)
                    or sha256(local_file(view.parent, meta['arrays_file'])) != dense_digest):
                raise ValueError('Capability RNA view differs from exact dense section source')
        # The source can be sparse while the view is NPZ. Compare bounded row
        # blocks rather than retaining two dense copies of the real patient.
        with ObservationReader(section['observation']) as original, ObservationReader(dense) as converted:
            if original.shape != converted.shape:
                raise ValueError('Dense section dimensions changed')
            for key in ('spot_ids', 'section_ids', 'gene_ids', 'chromosomes', 'starts', 'ends', 'reference_mask', 'coordinates'):
                if not np.array_equal(original.axes[key], converted.axes[key]):
                    raise ValueError('Dense section axes changed: ' + key)
            for start, stop, block in original.blocks(64):
                if (not np.array_equal(block.toarray(), converted.axes['counts'][start:stop])
                        or not np.array_equal(original.read_mask(start, stop), converted.read_mask(start, stop))):
                    raise ValueError('Dense section RNA or assayed mask changed')
        pair = verify_image_pair(actual['with_he'], actual['without_he'])
        if pair != actual.get('pair'):
            raise ValueError('Prepared H&E pair changed')
    return suite


def application_mechanism_diagnostics(prepared, applications):
    """Collect candidate-reported scalars for every prepared section and arm."""
    from .campaign_evidence import mechanism_diagnostics
    return {sid: {mode: mechanism_diagnostics(applications.get(sid, {}).get(mode, {}))
                  for mode in ('with_he', 'without_he')}
            for sid in prepared['sections']}


def _score(root, suite_path, prepared, applications, output):
    output = Path(output)
    scores = {}
    for mode in ('with_he', 'without_he'):
        try:
            scores[mode] = score_partial_real_suite(root, suite_path,
                {sid: item[mode]['prediction'] for sid, item in applications.items()
                 if item.get(mode, {}).get('status') == 'completed'}, output / mode)
        except (ValueError, KeyError) as exc:
            scores[mode] = {'status': 'rejected_output', 'patients': {}, 'reason': redact(exc)}
    result = dict(scores['with_he'])
    if any(item.get('status') != 'completed' for item in scores.values()):
        result['status'] = 'partial'
    pair_patients = {}
    for patient in dict.fromkeys(row['patient_id'] for row in prepared['sections'].values()):
        sections = [sid for sid, row in prepared['sections'].items() if row['patient_id'] == patient]
        with_he = scores['with_he'].get('patients', {}).get(patient, {})
        without_he = scores['without_he'].get('patients', {}).get(patient, {})
        passed = (bool(sections) and with_he.get('status') == without_he.get('status') == 'completed'
                  and all(prepared['sections'][sid]['pair']['paired_inputs_verified'] is True for sid in sections))
        pair_patients[patient] = {'status': 'completed' if passed else 'failed',
            'paired_inputs_verified': passed, 'morphology_kind': 'actual_he',
            'with_he': with_he.get('candidate', {}), 'without_he': without_he.get('candidate', {}),
            'sections': sections, 'scope': 'Same RNA, reference flags, rows and genomic bins; only aligned H&E availability differs'}
    from .paired_image_predictions import paired_prediction_changes
    result['paired_prediction_changes'] = paired_prediction_changes(prepared, applications)
    result.update(section_mechanism_diagnostics=application_mechanism_diagnostics(prepared, applications),
        applications=applications, paired_scores=scores,
        image_ablation={'status': 'completed' if all(p['status'] == 'completed' for p in pair_patients.values()) else 'failed',
                        'patients': pair_patients}, suite_sha256=prepared['suite_sha256'])
    write_json(output / 'result.json', result)
    return result


def evaluate_multimodal_real(root, suite_path, prepared, candidate, output, *, image, limits, timeout, deadline=None, max_workers=1):
    from .parallel_cases import bounded_map
    validate_prepared_suite(root, suite_path, prepared)
    output = Path(output)
    journal = Journal(output / 'applications')
    cases = [(sid, mode, section[mode]) for sid, section in prepared['sections'].items()
             for mode in ('with_he', 'without_he')]
    def run_case(case):
        sid, mode, observation = case
        case_timeout = deadline.execution_timeout(timeout) if deadline else timeout
        appspec = {'candidate': candidate, 'observation': observation,
            'observation_sha256': sha256(observation), 'image': image, 'limits': limits, 'timeout': case_timeout}
        app = journal.stage(sid + '-' + mode, appspec, lambda out:
            apply_candidate(observation, candidate, out / 'application', image=image,
                            timeout=case_timeout, execution_limits=limits))
        return sid, mode, app
    applications = {sid: {} for sid in prepared['sections']}
    def progress(partial):
        write_json(output / 'partial.json', {'status':'partial', 'planned_cases':len(cases),
            'completed_cases':len(partial), 'applications':[
                {'section_id':sid, 'mode':mode, 'application':app} for sid, mode, app in partial]})
    for sid, mode, app in bounded_map(cases, run_case, max_workers=max_workers, deadline=deadline, progress=progress):
        applications[sid][mode] = app
    return _score(root, suite_path, prepared, applications, output / 'scores')


def recompute_multimodal_real(root, suite_path, prepared, saved, candidate, output, *, image, limits, timeout):
    """Re-score persisted bound Docker outputs; never trust saved metric flags."""
    from .autonomous_release import bound_file
    from .copykat_release import check_bounded_application
    validate_prepared_suite(root, suite_path, prepared)
    applications = saved.get('applications', {})
    if set(applications) != set(prepared['sections']):
        raise ValueError('Saved real executions do not match every prepared section')
    for sid, section in prepared['sections'].items():
        if set(applications[sid]) != {'with_he', 'without_he'}:
            raise ValueError('Saved real executions omit an H&E ablation')
        for mode, app in applications[sid].items():
            check_bounded_application(app, {'candidate': candidate, 'image': image, 'execution_limits': limits,
                'timeout_seconds': timeout, 'observation_manifest': bound_file(section[mode])})
    return _score(root, suite_path, prepared, applications, output)


def real_report_cases(real, prepared):
    result = []
    suite_path = Path(prepared.get('suite_manifest', ''))
    patient_scopes = {patient['id']: patient for patient in
        (read_json(suite_path).get('patients', []) if suite_path.is_file() else [])}
    def scope_description(patient_id, score):
        patient = {**patient_scopes.get(patient_id, {}), **score}
        parts = [patient.get('scientific_status'), patient.get('scope')]
        if patient.get('formal_ground_truth_accepted') is False:
            parts.append('Not accepted as formal ground truth.')
        return ' '.join(str(part) for part in parts if part)
    for sid, section in prepared['sections'].items():
        from .copykat_real import checked_domain
        _, domain = checked_domain(section['domain'])
        for mode in ('with_he', 'without_he'):
            score = real.get('paired_scores', {}).get(mode, {}).get('sections', {}).get(sid, {})
            app = real.get('applications', {}).get(sid, {}).get(mode, {})
            result.append({'id': sid + '-' + mode, 'patient_id': section['patient_id'],
                'region_id': sid, 'data_group': 'main_real', 'paired_mode': mode, 'pair_id': sid,
                'pairing_domain_id': score.get('domain_sha256') if score.get('fixed_domain_verified') is True and score.get('status') == 'completed' else None,
                'paired_inputs_verified': section.get('pair', {}).get('paired_inputs_verified') is True and section.get('pair', {}).get('morphology_kind') == 'actual_he',
                'metric_domain_description': 'Frozen section-level common CopyKAT/DNA genomic domain.',
                'observation_manifest': section[mode], 'prediction': app.get('prediction'),
                'histology_observation_manifest': section['with_he'],
                'baseline': domain['baseline_manifest'],
                'aligned_cn_tsv': score.get('aligned_cn_tsv') or str(Path(section['domain']).parent / 'baseline_bins.tsv'),
                'domain': section['domain'], 'metrics': score, 'status': app.get('status', 'not_measured'),
                'description': ('Aligned H&E supplied to candidate.' if mode == 'with_he' else
                    'RNA-only arm: H&E withheld from candidate; image shown in report for anatomical context only.')
                    + ' ' + scope_description(section['patient_id'], {})})
    for mode, scored in real.get('paired_scores', {}).items():
        for patient, score in scored.get('patients', {}).items():
            result.append({'id': patient + '-' + mode + '-patient', 'patient_id': patient,
                'data_group': 'main_real', 'paired_mode': mode, 'pair_id': patient + '-patient',
                'pairing_domain_id': score.get('frozen_manifest_sha256') if score.get('fixed_domain_verified') is True and score.get('status') == 'completed' else None,
                'paired_inputs_verified': real.get('image_ablation', {}).get('patients', {}).get(patient, {}).get('paired_inputs_verified') is True and real.get('image_ablation', {}).get('patients', {}).get(patient, {}).get('morphology_kind') == 'actual_he',
                'metric_domain_description': 'Frozen patient common CopyKAT/DNA domain; equal-section aggregation.',
                'patient_aggregate': True, 'aligned_cn_tsv': score.get('aligned_cn_tsv'),
                'metrics': score, 'status': score.get('status', 'not_measured'),
                'description': 'Patient aggregate on frozen common genomic bins; sections equally weighted. '
                    + ('H&E supplied.' if mode == 'with_he' else 'H&E withheld.')
                    + ' ' + scope_description(patient, score)})
    return result


def partial_measurement(folder, tag, candidate, prepared, captured=None, *, phase='development'):
    """Recover only this candidate's already-written outputs for a failure report.

    These are explicitly partial presentation artifacts, never qualification
    evidence. No job is restarted and no missing result is replaced with zero.
    """
    from .autonomous_release import check_stage_receipt
    folder = Path(folder)
    captured = captured or {}
    batch = captured.get('batch') or {'rows': []}
    real = captured.get('real') or {'status':'partial', 'applications':{}}
    def attempts(name):
        return sorted((folder / 'stages' / name).glob('attempt-*'), reverse=True)
    if not batch['rows']:
        for attempt in attempts(tag + ('-qualification' if phase=='qualification' else '-development')):
            path = attempt / 'rows.json'
            if path.is_file():
                rows = read_json(path)
                batch = {'rows':[row for row in rows if row.get('application', {}).get('candidate_sha256') == candidate['code_sha256']]}
                break
    reference = real.get('reference_capability', {'status':'partial', 'rows':[]})
    if not reference.get('rows'):
        for attempt in attempts(tag + ('-qualification-reference-free' if phase=='qualification' else '-reference-free')):
            path = attempt / 'audit' / 'rows.json'
            if path.is_file():
                reference = {'status':'partial','rows':[row for row in read_json(path)
                    if row.get('application', {}).get('candidate_sha256') == candidate['code_sha256']]}
                break
    if not real.get('applications'):
        applications = {}
        for attempt in attempts(tag + '-real'):
            for sid in prepared['sections']:
                for mode in ('with_he', 'without_he'):
                    receipt = attempt / 'real' / 'applications' / (sid + '-' + mode) / 'complete.json'
                    if receipt.is_file():
                        app = check_stage_receipt(receipt)['result']
                        if app.get('candidate_sha256') == candidate['code_sha256']:
                            applications.setdefault(sid, {})[mode] = app
            if applications:
                break
        real = {**real, 'applications':applications}
    return batch, {**real,'reference_capability':reference}
