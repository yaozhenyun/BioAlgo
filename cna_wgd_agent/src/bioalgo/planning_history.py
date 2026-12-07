"""Route planning history without presenting another candidate's scores as parent facts."""
import json


def planning_history_context(incumbent, feedback, comparison):
    """Keep history discoverable; parent selection and numerical claims stay model-owned.

    Campaign code supplies controller records. No candidate is selected here and
    no measurement, gate or history file is rewritten. In particular, the latest
    measurement can belong to a worse branch than the current incumbent.
    """
    identity = feedback.get('measurement_identity', {})
    latest = {key: identity.get(key) for key in ('candidate_id', 'code_sha256', 'parent_id')}
    packet = {
        'source': 'controller_planning_history_navigation',
        'incumbent_id': incumbent,
        'incumbent_is_selected_parent': False,
        'latest_measurement_identity': latest,
        'latest_is_incumbent': latest['candidate_id'] == incumbent if latest['candidate_id'] else None,
        'candidate_facts': {
            'index': 'evidence_catalog.json',
            'path_template': 'evidence/<candidate_id>.json',
            'identity_rule': 'Use the selected parent ID and code SHA256 for every parent metric and failed check.',
        },
        'latest_measurement_files': {
            'identity': latest,
            'files': ['feedback.json', 'decision_facts.json', 'acceptance_state.json'],
            'scope': 'Latest measured candidate only; not the incumbent or selected parent unless identities match.',
        },
        'paired_history': {
            'identity': comparison.get('identity', {}),
            'file': 'comparison.json',
            'scope': 'Read the comparison identity before interpreting either side or a delta.',
        },
        'instructions': (
            'Choose a parent using candidate-bound navigation and facts. Before proposing a change, '
            'inspect that parent source and its actual failed checks. For historical evidence, cite '
            'the historical candidate separately. Do not copy numbers from the latest branch into '
            'the parent rationale. Read paired comparison and analyst interpretation on demand to '
            'learn from measured experiments; analyst prose remains unverified. Full evidence and '
            'consumed validation remain in the listed files; omission here is not deletion or success.'
        ),
    }
    failure = feedback.get('model_generation_failure')
    if failure:
        packet['latest_unmeasured_attempt'] = {
            key: failure.get(key) for key in
            ('attempted_candidate_id', 'category', 'consecutive_failures', 'measurement_status')
        }
        packet['latest_unmeasured_attempt']['details_file'] = 'feedback.json'
        packet['latest_unmeasured_attempt']['scope'] = 'Generation failure is not a new algorithm measurement.'
    return json.dumps(packet, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
