"""Replay a terminated campaign's failed code-review task without executing code."""
import json
from pathlib import Path

from preflight_copykat_manager import ROOT, main
from bioalgo.copykat_campaign import campaign_candidate_contract, implementation_review_prompt
from bioalgo.copykat_protocol import frozen_policy
from bioalgo.util import read_json, sha256, stable_hash


def archived_reviewer_inputs(campaign):
    """Reconstruct the one failed review's original inputs and verify its hash."""
    campaign = Path(campaign).resolve()
    if read_json(campaign / 'status.json')['status'] not in {'blocked', 'not_qualified', 'qualified', 'failed'}:
        raise ValueError('Only a terminated campaign can supply preflight evidence')
    seal = read_json(campaign / 'campaign-seal.json')
    config = seal['configuration']
    sources = [p for p in (campaign / 'stages').glob('round-*-review-submission-0/attempt-000')
               if (p / 'failure.json').is_file()]
    if len(sources) != 1:
        raise ValueError('Expected exactly one failed original code-review stage')
    source = sources[0]
    sessions = list((source / 'workers').glob('session_*'))
    if len(sessions) != 1:
        raise ValueError('Expected one original reviewer workspace')
    paths = {name: sessions[0] / name for name in
             ('candidate.py', 'design.md', 'parent.py', 'changes.diff', 'experiment.json')}
    initial = {name: path.read_text(encoding='utf-8') for name, path in paths.items()}
    if any(len(value.encode('utf-8')) > 256000 for value in initial.values()):
        raise ValueError('Archived review document exceeds input limit')
    contract = campaign_candidate_contract(frozen_policy(), config['candidate_timeout_seconds'])
    task = {'role': 'code_reviewer', 'prompt': implementation_review_prompt(contract),
            'initial': initial, 'context': None}
    if stable_hash(task) != read_json(source / 'started.json')['inputs_sha256']:
        raise ValueError('Reconstructed task differs from the original review stage')
    bound = [*paths.values(), source / 'started.json', campaign / 'status.json', campaign / 'campaign-seal.json']
    return task, config, {str(path): sha256(path) for path in bound}


if __name__ == '__main__':
    raise SystemExit(main(archived_reviewer_inputs))
