"""Recompute v2 release evidence across all patients, modalities and references."""
from pathlib import Path
from functools import partial

from .autonomy_seal import verify_events
from .copykat_capabilities import recompute_reference_free
from .copykat_multimodal import assess_multimodal_campaign, assess_multimodal_development
from .copykat_cohort import VERSION as COHORT_VERSION, cohort_policy_from_config, assess_cohort_campaign, assess_cohort_development
from .copykat_multimodal_runtime import recompute_multimodal_real
from .copykat_panel import checked_panel
from .copykat_release_scope import sealed_stage_receipt, verify_panel_scope
from .util import read_json, write_json, sha256


def delivery_cases(validation, real, prepared, reference_validation):
    """Representative simulation replays plus EVERY real section/image arm."""
    selected = [(family, next(r for r in validation['rows'] if r['family'] == family and r['scenario'] == 'cna'))
                for family in ('empirical_nb', 'empirical_resample')]
    for family in ('empirical_nb', 'empirical_resample'):
        row = next(r for r in reference_validation['rows'] if r['family'] == family and r['scenario'] == 'cna')
        selected.append((family + '-inferred', {**row, 'observation_manifest': row['reference_free_observation']}))
    if set(real['applications']) != set(prepared['sections']):
        raise ValueError('Delivery real replay inventory differs from prepared suite')
    for sid, section in prepared['sections'].items():
        if set(real['applications'][sid]) != {'with_he', 'without_he'}:
            raise ValueError('Delivery replay is missing an image arm')
        for mode in ('with_he', 'without_he'):
            selected.append(('real-' + sid + '-' + mode, {
                'observation_manifest': section[mode], 'prediction': real['applications'][sid][mode]['prediction']}))
    return selected


def sealed_prepared_suite(folder, events):
    receipt = sealed_stage_receipt(folder, 'real-inputs', events)
    prepared = receipt['result']
    if prepared.get('kind') != 'prepared_multimodal_real_suite_v2':
        raise ValueError('Release lacks a prepared multimodal suite')
    stage = (Path(folder) / 'stages' / 'real-inputs').resolve()
    for section in prepared['sections'].values():
        for key in ('dense_observation', 'with_he', 'without_he'):
            path = Path(section[key]).resolve()
            if not path.is_relative_to(stage) or receipt['files'].get(str(path.relative_to(stage))) != sha256(path):
                raise ValueError('Prepared real view is outside its sealed stage')
    return prepared


def verify_multimodal_final_evidence(root, folder, tag, candidate, output, *, image, limits, timeout):
    from .copykat_release import recompute_panel
    from .copykat_release_semantics import verify_correctness_evidence
    root, folder, output = Path(root).resolve(), Path(folder).resolve(), Path(output).resolve()
    events = verify_events(folder)
    config = read_json(folder / 'campaign-seal.json')['configuration']
    from .fixed_evaluation import fixed_origin
    fixed_folder,fixed_tag,fixed_candidate=fixed_origin(folder,tag,candidate,root=root)
    fixed_events=verify_events(fixed_folder)
    fresh_names={'qualification','qualification-panel','qualification-reference-free'}
    def saved(name):
        if name in fresh_names or name.startswith('replay-') or name=='supplemental-final-evidence':
            return sealed_stage_receipt(folder,tag+'-'+name,events)['result']
        return sealed_stage_receipt(fixed_folder,fixed_tag+'-'+name,fixed_events)['result']
    development, validation = saved('development'), saved('qualification')
    scope = verify_panel_scope(root, folder, tag, candidate, development, validation, events)
    panels = [checked_panel(root / path) for path in [config['development_panel'], *config.get('regression_panels', [])]]
    development_panel = {'cases': [case for panel in panels for case in panel['cases']]}
    validation_panel = saved('qualification-panel')
    prepared = sealed_prepared_suite(fixed_folder, fixed_events)
    suite = root / config['real_suite']
    seal = read_json(folder / 'campaign-seal.json')
    if seal['files'].get(str(suite.resolve())) != sha256(suite):
        raise ValueError('Real suite differs from launch seal')
    real = recompute_multimodal_real(root, suite, prepared, saved('real'), fixed_candidate, output / 'real',
                                    image=image, limits=limits, timeout=timeout)
    correctness = verify_correctness_evidence(fixed_folder, fixed_tag, fixed_candidate, image=image, limits=limits, timeout=timeout, events=fixed_events)
    dev_rows = recompute_panel(development, fixed_candidate, image=image, limits=limits, timeout=timeout)
    val_rows = recompute_panel(validation, candidate, image=image, limits=limits, timeout=timeout)
    references = {}
    for name, panel, saved_name in [('development', development_panel, 'reference-free'),
                                     ('qualification', validation_panel, 'qualification-reference-free')]:
        references[name] = recompute_reference_free(root, panel, saved(saved_name), output / (name + '-reference'),
            candidate=fixed_candidate if name=='development' else candidate, image=image, limits=limits, timeout=timeout)
    gates = {}
    cohort = config.get('campaign_version') == COHORT_VERSION
    development_assessor = assess_cohort_development if cohort else assess_multimodal_development
    qualification_assessor = assess_cohort_campaign if cohort else assess_multimodal_campaign
    if cohort and config.get('real_data_acceptance') is not None:
        policy = cohort_policy_from_config(config)
        development_assessor = partial(development_assessor, policy=policy)
        qualification_assessor = partial(qualification_assessor, policy=policy)
    for name, rows, batch, assessor in [('development', dev_rows, development, development_assessor),
                                        ('qualification', val_rows, validation, qualification_assessor)]:
        gates[name] = assessor(rows, {**real, 'reference_capability': references[name]},
                               seeds=batch['seeds'], semantics_passed=correctness['status'] == 'verified')
    result = {'status': 'verified' if all(gate['qualified'] for gate in gates.values()) else 'rejected',
        'gates': gates, 'real': real, 'reference_capability': references, 'correctness': correctness,
        'recomputed_worlds': len(dev_rows) + len(val_rows), 'candidate_sha256': candidate['code_sha256'],
        'panel_scope': scope, 'scope': 'All fixed patient sections and image arms, original and withheld-reference worlds, '
            'and semantic receipts rechecked. Real patients are repeatedly used public development data.'}
    write_json(output / 'result.json', result)
    return result


def verify_multimodal_delivery(root, folder, release, config, release_path, output):
    """Audit a terminal v2 delivery without executing any candidate again."""
    from .execution import validate_execution_limits
    from .copykat_release import check_bounded_application
    from .autonomous_release import arrays_path, bound_file, compare_archives
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Fresh audit output required')
    candidate = release['candidate']; tag = candidate['id']
    limits = validate_execution_limits(config.get('candidate_execution_limits', {'memory_limit':'6g','cpu_limit':2}))
    image, timeout = config['candidate_image'], config['candidate_timeout_seconds']
    recomputed = verify_multimodal_final_evidence(root, folder, tag, candidate, output / 'recomputed',
                                                  image=image, limits=limits, timeout=timeout)
    if recomputed['status'] != 'verified':
        raise ValueError('Delivered multimodal algorithm does not pass recomputed gates')
    events = verify_events(folder)
    from .fixed_evaluation import fixed_origin
    fixed_folder,fixed_tag,fixed_candidate=fixed_origin(folder,tag,candidate,root=root)
    fixed_events=verify_events(fixed_folder)
    fresh_names={'qualification','qualification-panel','qualification-reference-free'}
    def saved(name):
        if name in fresh_names or name.startswith('replay-') or name=='supplemental-final-evidence':
            return sealed_stage_receipt(folder,tag+'-'+name,events)['result']
        return sealed_stage_receipt(fixed_folder,fixed_tag+'-'+name,fixed_events)['result']
    supplemental = None
    if config.get('supplemental_real') is not None:
        from .copykat_campaign import verify_supplemental_campaign_evidence
        frozen_supplemental = saved('supplemental-final-evidence')
        qualification = read_json(Path(release_path).resolve().parent / 'qualification.json')
        if qualification.get('supplemental_recomputed_evidence') != frozen_supplemental:
            raise ValueError('Delivered supplemental evidence differs from its sealed final verification')
        # Saved supplemental jobs bind the original generated source path. Its
        # bytes have already been checked against this exact delivered file by
        # verify_delivery_identity, not replaced by another implementation.
        original_candidate = dict(candidate, code_artifact=release['generated_artifact'])
        supplemental = verify_supplemental_campaign_evidence(root, folder, tag, original_candidate,
                                                             output / 'supplemental-recomputed')
        if (supplemental['status'] != 'verified' or frozen_supplemental.get('status') != 'verified'
                or supplemental['summary'] != frozen_supplemental.get('summary')):
            raise ValueError('Delivered supplemental evidence failed independent recomputation')
    originals = delivery_cases(saved('qualification'), saved('real'), sealed_prepared_suite(fixed_folder, fixed_events),
                               saved('qualification-reference-free'))
    for name, original in originals:
        app = saved('replay-' + name)
        check_bounded_application(app, {'candidate':candidate, 'image':image, 'execution_limits':limits,
            'timeout_seconds':timeout, 'observation_manifest':bound_file(original['observation_manifest'])})
        compare_archives(app['prediction'], original['prediction'],
                         {'relative_cna','callable_mask'}, atol=1e-6)
    result = {'status':'verified', 'candidate_sha256':candidate['code_sha256'],
        'model_original_matches_delivery':True, 'replay_cases':len(originals), 'recomputed':recomputed,
        'release_sha256':sha256(release_path), 'scope':'All configured patients and image arms, and both simulation reference modes',
        **({'supplemental_recomputed':supplemental} if supplemental is not None else {})}
    write_json(output / 'verification.json', result)
    return result
