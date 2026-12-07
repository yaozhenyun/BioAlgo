from .engineering_limits import ceiling
"""Controller-bound scalar citations and acceptance targets; no model judgments."""
import hashlib
import json
import math
import re

from .campaign_decision_facts import decision_facts
from .feedback_paging import feedback_initial_files, restore_feedback


_FACT_DETAILS = (('real', 'reference_capability', 'by_seed'),
                 ('real', 'reference_capability', 'metrics'), ('cases',),
                 ('supplemental_real_development', 'regions'))
_ACCEPTANCE_DETAILS = (('reference_capability', 'by_seed'),
                       ('reference_capability', 'metrics'),
                       ('supplemental_real_development', 'regions'))


def decision_evidence_files(feedback, comparison=None, *, include_acceptance=False):
    """Keep complete logical facts and acceptance state under existing file limits."""
    facts = decision_facts(feedback, comparison)
    files = feedback_initial_files(facts, 'decision_facts.json', page_paths=_FACT_DETAILS)
    if include_acceptance:
        files.update(feedback_initial_files(acceptance_state(facts), 'acceptance_state.json',
                                            page_paths=_ACCEPTANCE_DETAILS))
    return files


class PlanningEvidenceError(ValueError):
    """Only controller-derived scalar correction data may accompany a rejection."""
    def __init__(self, message, correction):
        super().__init__(message)
        self.correction = correction


def canonical_sha(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def acceptance_state(facts):
    """Prioritize actual acceptance/execution checks, not worst-case rankings."""
    checks = {'/checks/' + key: value for key, value in facts.get('checks', {}).items()
              if key != 'all_development_seeds'}
    for seed, gate in facts.get('per_seed', {}).items():
        for key, value in gate.get('checks', {}).items():
            if key.startswith(('empirical_nb_', 'empirical_resample_')):
                checks[f'/per_seed/{seed}/checks/{key}'] = value
    if 'archive_correctness_passed' in facts:
        checks['/archive_correctness_passed'] = facts['archive_correctness_passed']
    if 'supplemental_complete' in facts:
        checks['/supplemental_complete'] = facts['supplemental_complete']
    return {'identity': facts['identity'], 'qualified': facts.get('qualified'),
            'failed_or_unknown_targets': [{'pointer': key, 'value': value}
                                          for key, value in checks.items() if value is not True],
            'passed_checks': [key for key, value in checks.items() if value is True],
            'per_seed_gate_margins': {key: value.get('simulation', {}) for key, value in facts.get('per_seed', {}).items()},
            'real_metrics': facts.get('real', {}).get('metrics', {}),
            'real_patients': facts.get('real', {}).get('patients', {}),
            'real_cohort': facts.get('real', {}).get('cohort', {}),
            'reference_capability': facts.get('real', {}).get('reference_capability', {}),
            'image_ablation': facts.get('real', {}).get('image_ablation', {}),
            **({'supplemental_real_development': facts['supplemental_real_development']}
               if 'supplemental_real_development' in facts else {})}


def reference_examples(facts, *, scope='selected_parent'):
    """Ready-to-copy citations use pointers rooted in this candidate's facts."""
    identity = facts['identity']
    def ref(pointer, value):
        return {'scope': scope, 'candidate_id': identity['candidate_id'],
                'code_sha256': identity['code_sha256'], 'pointer': pointer, 'claimed_value': value}
    targets = acceptance_state(facts)['failed_or_unknown_targets']
    failed = ref(targets[0]['pointer'], targets[0]['value']) if targets else None
    metric = None
    for name in ('Macro_AUC', 'PCC', 'Gain_AUC', 'Loss_AUC'):
        value = facts.get('real', {}).get('metrics', {}).get(name, {}).get('candidate')
        if type(value) in (int, float) and math.isfinite(value):
            metric = ref('/real/metrics/' + name + '/candidate', value)
            break
    if metric is None:
        for patient, result in facts.get('real', {}).get('patients', {}).items():
            for name in ('Macro_AUC', 'PCC', 'Gain_AUC', 'Loss_AUC'):
                value = result.get('metrics', {}).get(name, {}).get('candidate')
                if type(value) in (int, float) and math.isfinite(value):
                    metric = ref('/real/patients/' + patient + '/metrics/' + name + '/candidate', value)
                    break
            if metric is not None:
                break
    if metric is None:
        for seed, gate in facts.get('per_seed', {}).items():
            for name, cell in gate.get('simulation', {}).items():
                value = cell.get('delta_to_CopyKAT')
                if type(value) in (int, float) and math.isfinite(value):
                    metric = ref(f'/per_seed/{seed}/simulation/{name}/delta_to_CopyKAT', value)
                    break
            if metric is not None:
                break
    return {'failed_check': failed, 'metric': metric}


_DETAIL_POINTERS = {'reference_capability': '/real/reference_capability'}


def _catalog_acceptance(facts):
    """Keep gate results and margins here; case tables stay in the bound facts."""
    state = acceptance_state(facts)
    reference = state['reference_capability']
    if isinstance(reference, dict):
        state['reference_capability'] = {key: reference[key] for key in ('status', 'checks', 'summary')
                                         if key in reference}
    return state


def planning_evidence_files(records, feedback_loader):
    """Expose complete measured scalar facts for every selectable archive parent."""
    files, entries = {}, []
    for record in records:
        identifier = record['id']
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', identifier):
            raise ValueError('Invalid planning evidence candidate ID')
        facts = decision_facts(feedback_loader(record))
        if facts['identity']['candidate_id'] != identifier or facts['identity']['code_sha256'] != record['code']['sha256']:
            raise ValueError('Planning evidence identity disagrees with archive')
        facts['archive_correctness_passed'] = {'passed': True, 'failed': False, 'unmeasured': None}[record['correctness']]
        profile = record.get('summary', {}).get('development_profile')
        if profile is not None:
            if profile.get('candidate_id') != identifier or profile.get('code_sha256') != record['code']['sha256']:
                raise ValueError('Continuous development evidence disagrees with archive identity')
            facts['development_profile'] = profile
        name = 'evidence/' + identifier + '.json'
        files.update(feedback_initial_files(facts, name, page_paths=_FACT_DETAILS))
        entries.append({'candidate_id': identifier, 'code_sha256': record['code']['sha256'], 'file': name,
                        'facts_sha256': canonical_sha(facts), 'acceptance': _catalog_acceptance(facts),
                        'detail_pointers': dict(_DETAIL_POINTERS),
                        'reference_examples': reference_examples(facts)})
    catalog = {'schema_version': 2, 'source': 'controller_measured_feedback', 'candidates': entries,
               'instructions': 'Choose an existing parent, first inspect its failed_or_unknown_targets and gate margins. '
               'The catalog reference_capability contains status, checks and summary only. Use read_json on the entry file '
               'at detail_pointers for complete reference-capability metrics and per-seed cases; no facts are removed. '
               'When a _bioalgo_evidence_page wrapper appears, follow its hash-bound file and local pointer. '
               'For evidence_refs keep the original logical facts-file pointer: concatenate original_pointer '
               'with the selected page-local path, accounting for range_in_split in list parts. '
               'Page filenames are transport locations, not new candidate identities or scalar citation bases. '
               'Copy reference_examples for the selected parent. Each pointer is relative to evidence/<candidate_id>.json, '
               'not feedback.json or this catalog. For another candidate change scope to historical and keep its own identity; '
               'case deficits are not the same as failed acceptance checks.'}
    files.update(feedback_initial_files(catalog, 'evidence_catalog.json'))
    return files


def load_evidence_registry(files, archive):
    """Snapshot trusted worker inputs; subsequent filesystem writes cannot alter it."""
    catalog = restore_feedback(files, 'evidence_catalog.json')
    version = catalog.get('schema_version')
    if type(version) is not int or version not in (1, 2):
        raise ValueError('Unsupported planning evidence catalog schema')
    records = {row['id']: row for row in archive}
    registry = {}
    for entry in catalog['candidates']:
        identifier = entry['candidate_id']
        record = records.get(identifier)
        if identifier in registry or record is None or entry['file'] != 'evidence/' + identifier + '.json':
            raise ValueError('Planning evidence catalog candidate or file invalid')
        facts = restore_feedback(files, entry['file'])
        expected_acceptance = acceptance_state(facts) if version == 1 else _catalog_acceptance(facts)
        if (entry['code_sha256'] != record['code_sha256']
                or facts['identity']['candidate_id'] != identifier
                or facts['identity']['code_sha256'] != entry['code_sha256']
                or canonical_sha(facts) != entry['facts_sha256']
                or expected_acceptance != entry['acceptance']
                or (version == 2 and entry.get('detail_pointers') != _DETAIL_POINTERS)
                or reference_examples(facts) != entry.get('reference_examples')):
            raise ValueError('Planning evidence catalog binding mismatch')
        registry[identifier] = {'facts': facts, **entry, 'acceptance': acceptance_state(facts)}
    if set(registry) != set(records):
        raise ValueError('Planning evidence must cover exactly the selectable archive')
    return registry


def _scalar_at(document, pointer):
    if not isinstance(pointer, str) or not pointer.startswith('/') or len(pointer) > ceiling(240):
        raise ValueError('Evidence pointer must be a bounded absolute JSON pointer')
    value = document
    try:
        for token in pointer[1:].split('/'):
            token = token.replace('~1', '/').replace('~0', '~')
            value = value[int(token)] if isinstance(value, list) and token.isdigit() else value[token]
    except (KeyError, IndexError, TypeError, ValueError):
        raise ValueError('Evidence pointer does not resolve in the cited facts') from None
    if (value is not None and type(value) not in (bool, int, float, str)
            or isinstance(value, str) and len(value) > 160
            or isinstance(value, float) and not math.isfinite(value)):
        raise ValueError('Evidence pointer must name one finite scalar, not a table or prose')
    return value


def render_experiment_evidence(proposal, evidence_refs, target_checks, registry):
    """Verify claims, then render authoritative values and exact proposal binding."""
    parent_id = proposal['parent_id']
    if parent_id not in registry:
        raise ValueError('Selected parent lacks canonical planning evidence')
    if not isinstance(evidence_refs, list) or not 1 <= len(evidence_refs) <= ceiling(12):
        raise ValueError('Supply 1..12 structured evidence_refs')
    if not isinstance(target_checks, list) or len(target_checks) > ceiling(8):
        raise ValueError('Supply at most 8 structured target_checks')
    def resolve(ref, target=False):
        ref = ref.model_dump() if hasattr(ref, 'model_dump') else ref
        if not isinstance(ref, dict) or set(ref) != {'scope', 'candidate_id', 'code_sha256', 'pointer', 'claimed_value'}:
            raise ValueError('Evidence reference fields differ from the contract')
        row = registry.get(ref['candidate_id'])
        if row is None or ref['code_sha256'] != row['code_sha256']:
            raise ValueError('Evidence candidate ID or code SHA does not match the archive')
        scope = 'selected_parent' if ref['candidate_id'] == parent_id else 'historical'
        if ref['scope'] != scope:
            raise ValueError('Evidence scope must distinguish selected parent from historical candidates')
        pointer_correction = {'pointer_base': row['file'],
                              'reference_examples': reference_examples(row['facts'], scope=scope)}
        if (not isinstance(ref['pointer'], str) or
                not ref['pointer'].startswith(('/checks/', '/per_seed/', '/cases/', '/real/', '/supplemental_real_development/'))
                and ref['pointer'] not in ('/qualified', '/archive_correctness_passed', '/supplemental_complete')):
            raise PlanningEvidenceError('Evidence pointer must name a metric or check relative to the cited candidate facts file',
                                        pointer_correction)
        try:
            value = _scalar_at(row['facts'], ref['pointer'])
        except ValueError as exc:
            raise PlanningEvidenceError(str(exc), pointer_correction) from None
        claim = ref['claimed_value']
        if type(claim) is not type(value) or claim != value:
            raise PlanningEvidenceError('Claimed evidence value or type differs from canonical controller facts',
                {'canonical_reference': {'scope': scope, 'candidate_id': ref['candidate_id'],
                 'code_sha256': row['code_sha256'], 'pointer': ref['pointer'], 'claimed_value': value}})
        if target:
            targets = {x['pointer'] for x in row['acceptance']['failed_or_unknown_targets']}
            if scope != 'selected_parent' or ref['pointer'] not in targets:
                raise PlanningEvidenceError('Target must be an actual failed/unknown selected-parent acceptance or execution check',
                    {'selected_parent': parent_id, 'code_sha256': registry[parent_id]['code_sha256'],
                     'failed_or_unknown_targets': registry[parent_id]['acceptance']['failed_or_unknown_targets']})
        return {'scope': scope, 'candidate_id': ref['candidate_id'], 'code_sha256': row['code_sha256'],
                'facts_sha256': row['facts_sha256'], 'file': row['file'], 'pointer': ref['pointer'], 'value': value}
    def resolve_at(ref, field, index, target=False):
        try:
            return resolve(ref, target)
        except ValueError as exc:
            # Position is controller-derived; do not echo untrusted pointers.
            correction = dict(exc.correction) if isinstance(exc, PlanningEvidenceError) else {}
            correction['reference_location'] = [field, index]
            raise PlanningEvidenceError(str(exc), correction) from None
    evidence = [resolve_at(ref, 'evidence_refs', index) for index, ref in enumerate(evidence_refs)]
    targets = [resolve_at(ref, 'target_checks', index, True) for index, ref in enumerate(target_checks)]
    if not any(ref['scope'] == 'selected_parent' for ref in evidence):
        raise ValueError('At least one evidence reference must cite the selected parent')
    parent_facts=registry[parent_id]['facts']
    if (parent_facts.get('qualified') is not True
            or 'supplemental_complete' in parent_facts and parent_facts['supplemental_complete'] is not True) and not targets:
        raise ValueError('An unqualified or unmeasured parent requires a failed/unknown target check')
    return {'schema_version': 1, 'source': 'controller_verified_planning_evidence',
            'proposal_sha256': canonical_sha(proposal), 'parent_id': parent_id,
            'parent_code_sha256': registry[parent_id]['code_sha256'],
            'evidence_refs': evidence, 'target_checks': targets}


def verify_experiment_evidence(proposal, sidecar, registry):
    def claims(items):
        return [{**{k: item[k] for k in ('scope', 'candidate_id', 'code_sha256', 'pointer')},
                 'claimed_value': item['value']} for item in items]
    expected = render_experiment_evidence(proposal, claims(sidecar['evidence_refs']), claims(sidecar['target_checks']), registry)
    if sidecar != expected:
        raise ValueError('Experiment evidence sidecar is not bound to this proposal and canonical facts')
    return expected
