"""Test current proposal-review reasoning on a terminated run's original plan.

The new prompt receives the archived fifth-round plan and source, without an
operator-provided diagnosis. This is a bounded reviewer check, never a campaign
continuation, candidate execution, or input to a future scientific run.
"""
import json
from pathlib import Path

from preflight_copykat_manager import main
from bioalgo.autonomy_seal import verify_events
from bioalgo.campaign_decision_facts import decision_facts
from bioalgo.campaign_planning import proposal_review_prompt
from bioalgo.copykat_campaign import archived_measurement_feedback, campaign_candidate_contract
from bioalgo.copykat_protocol import frozen_policy
from bioalgo.util import read_json, sha256


def terminal_proposal_inputs(campaign):
    campaign = Path(campaign).resolve()
    if read_json(campaign / 'status.json')['status'] != 'not_qualified':
        raise ValueError('Only a completed unqualified campaign supplies this check')
    events = verify_events(campaign)
    if events[-1]['event'] != 'terminal_not_qualified':
        raise ValueError('Expected authoritative terminal event')
    config = read_json(campaign / 'campaign-seal.json')['configuration']
    sources = list((campaign / 'stages/round-005-proposal-review-revision-1-submission-0/attempt-000/workers').glob('session_*'))
    if len(sources) != 1:
        raise ValueError('Expected one original fifth-round revised proposal review')
    source = sources[0]
    names = ('parent.py', 'parent_identity.json', 'experiment.json', 'feedback_summary.json')
    initial = {name: (source / name).read_text(encoding='utf-8') for name in names}
    proposal = json.loads(initial['experiment.json'])
    identity = json.loads(initial['parent_identity.json'])
    accepted = [e['payload'] for e in events if e['event'] == 'model_parent_selection'
                and e['payload'].get('round') == 5]
    if len(accepted) != 1 or accepted[0]['proposal'] != proposal:
        raise ValueError('Original proposal does not match the campaign selection receipt')
    archive_path = campaign / 'archive' / (proposal['parent_id'] + '.json')
    parent = read_json(archive_path)
    if (parent['id'] != identity['id'] or parent['code']['sha256'] != identity['code_sha256']
            or sha256(source / 'parent.py') != parent['code']['sha256']):
        raise ValueError('Original parent source does not match archive identity')
    feedback = archived_measurement_feedback(parent)
    initial['decision_facts.json'] = json.dumps(decision_facts(feedback), ensure_ascii=False)
    summary = json.loads(initial['feedback_summary.json'])
    summary['full_evidence_location'] = ('Read decision_facts.json for controller-bound per-case values and '
                                         'per-seed gates; the proposed child has no measurements.')
    initial['feedback_summary.json'] = json.dumps(summary, ensure_ascii=False)
    prompt = proposal_review_prompt(campaign_candidate_contract(frozen_policy(), config['candidate_timeout_seconds']))
    prompt += (' Read decision_facts.json for compact controller-bound measurements. '
               'No supplied file contains a post-hoc diagnosis of this proposal.')
    paths = [*(source / name for name in names), archive_path, campaign / 'status.json',
             campaign / 'campaign-seal.json', campaign / 'campaign-events.jsonl',
             *(Path(item['path']) for item in parent['evidence'])]
    task = {'role': 'code_reviewer', 'prompt': prompt, 'initial': initial, 'context': None}
    return task, config, {str(path): sha256(path) for path in paths}


if __name__ == '__main__':
    raise SystemExit(main(terminal_proposal_inputs))
