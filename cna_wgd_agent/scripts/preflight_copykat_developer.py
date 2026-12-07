"""Replay the A8 failed developer task with current tools, without evaluation.

Generated code is not imported or executed and never enters a formal campaign.
The original task must match its historical start fingerprint before any
explicitly recorded, lossless role-context routing is applied.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.autonomous import provider_for, verify_worker_artifact
from bioalgo.autonomy_seal import verify_events
from bioalgo.campaign_limits import campaign_limits
from bioalgo.copykat_campaign import bounded_research_brief, campaign_candidate_contract, developer_request_prompt
from bioalgo.copykat_protocol import frozen_policy
from bioalgo.util import read_json, write_json, sha256, stable_hash, redact
from bioalgo.workers import DeepAgentsWorker, TransportRecoveryAllowance


def prepare(campaign, stage_name):
    if read_json(campaign/'status.json')['status'] != 'not_qualified':
        raise ValueError('Only terminated unqualified campaigns are supported')
    if verify_events(campaign)[-1]['event'] != 'terminal_not_qualified':
        raise ValueError('Missing terminal event')
    if not re.fullmatch(r'round-\d{3}-develop-submission-0', stage_name):
        raise ValueError('Expected original developer stage')
    stage = campaign/'stages'/stage_name/'attempt-000'
    workspaces = list((stage/'workers').glob('session_*'))
    if len(workspaces) != 1:
        raise ValueError('Expected one historical workspace')
    names = ['candidate.py', 'experiment.json', 'experiment-evidence.json', 'proposal_review_notes.json',
             'parent_summary.json', 'parent_feedback.json', 'decision_facts.json', 'acceptance_state.json',
             'feedback.json', 'comparison.json']
    paths = [workspaces[0]/name for name in names]
    paths += [p for p in workspaces[0].glob('*.json') if re.fullmatch(
        r'(?:comparison\.part-\d{3}|(?:parent_summary|parent_feedback|feedback)\.part-\d{5})\.json', p.name)]
    initial = {p.name: p.read_text(encoding='utf-8') for p in paths}
    proposal = json.loads(initial['experiment.json'])
    parent_path = campaign/'archive'/(proposal['parent_id']+'.json')
    parent = read_json(parent_path)
    if sha256(workspaces[0]/'candidate.py') != parent['code']['sha256']:
        raise ValueError('Replay requires untouched original parent source, not a partial edited draft')
    seal_path = campaign/'campaign-seal.json'
    seal = read_json(seal_path)
    config = seal['configuration']
    receipts = list((campaign/'stages').glob('research-submission-*/complete.json'))
    if len(receipts) != 1:
        raise ValueError('Expected one completed research synthesis')
    research = verify_worker_artifact(read_json(receipts[0])['result'], 'evidence.md')
    lessons = ROOT/config['lessons_file']
    if seal['files'].get(str(lessons.resolve())) != sha256(lessons):
        raise ValueError('Historical lessons changed')
    context = bounded_research_brief(research.read_text(), lessons.read_text())
    prompt = developer_request_prompt(campaign_candidate_contract(frozen_policy(), config['candidate_timeout_seconds']),
        parent['summary'], json.loads(initial['comparison.json']), json.loads(initial['feedback.json']))
    task = {'role': 'developer', 'prompt': prompt, 'initial': initial, 'context': context}
    if stable_hash(task) != read_json(stage/'started.json')['inputs_sha256']:
        raise ValueError('Reconstructed task differs from failed developer start; do not test a substitute task')
    historical = paths + [parent_path, seal_path, stage/'started.json', research, lessons,
                          campaign/'status.json', campaign/'campaign-events.jsonl', receipts[0]]
    return config, task, {str(p): sha256(p) for p in historical}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', required=True)
    parser.add_argument('--stage', default='round-004-develop-submission-0')
    parser.add_argument('--output', required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--focused-handoff', action='store_true')
    parser.add_argument('--model', help='Explicit model-transfer control; default preserves archived model')
    parser.add_argument('--stream-wire-limit-mib', type=int, choices=[8,16,32], default=8)
    parser.add_argument('--credential-stdin', action='store_true')
    args = parser.parse_args()
    campaign, output = (ROOT/args.campaign).resolve(), (ROOT/args.output).resolve()
    if campaign.parent != ROOT/'runs' or output.parent != ROOT/'runs' or output.exists():
        raise ValueError('Use an existing campaign and fresh direct child of runs')
    config, task, bindings = prepare(campaign, args.stage)
    config = {**config,'provider':{**config.get('provider',{}),
                                  'stream_wire_limit_bytes':args.stream_wire_limit_mib*1024*1024}}
    requested_model = args.model or config['resolved_model']
    if not re.fullmatch(r'[A-Za-z0-9_.:/-]{1,160}',requested_model):
        raise ValueError('Invalid model ID')
    if args.model:
        os.environ['LLM_MODEL'] = requested_model
    historical_task_sha256 = stable_hash(task)
    if args.focused_handoff:
        from bioalgo.developer_handoff import focused_developer_handoff
        prompt, initial, context = focused_developer_handoff(task['prompt'],task['initial'],task['context'])
        task = {**task,'prompt':prompt,'initial':initial,'context':context}
    framework = {str(p): sha256(p) for p in (ROOT/'src/bioalgo').glob('*.py')}
    framework[str(Path(__file__).resolve())] = sha256(__file__)
    limits = campaign_limits(config)['role_budgets']['developer']
    if args.credential_stdin:
        key = sys.stdin.read().strip()
        if not re.fullmatch(r'sk-[A-Za-z0-9_-]+', key):
            raise ValueError('Expected authorized credential on stdin')
        os.environ['LLM_API_KEY'] = key
        os.environ['LLM_BASE_URL'] = 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1'
        del key
    output.mkdir(exist_ok=False)
    write_json(output/'inputs.json', {'scope': 'Verified historical developer task; optional lossless context routing, no benchmark or campaign import',
        'task_sha256': stable_hash(task), 'historical_task_sha256':historical_task_sha256,
        'focused_handoff':args.focused_handoff,
        'archived_model':config['resolved_model'],'requested_model':requested_model,
        'model_changed':requested_model!=config['resolved_model'],
        'stream_wire_limit_mib':args.stream_wire_limit_mib,'stream_event_limit_mib':8,
        'historical_files': bindings, 'framework_files': framework, 'limits': limits})
    result = {'status': 'prepared', 'scientific_qualification': False,
              'requested_model':requested_model,'archived_model':config['resolved_model']}
    provider = None
    try:
        if not args.prepare_only:
            provider = provider_for(output, config)
            provider.request_limit = limits['max_requests']
            if (not provider.configured or provider.base_url != 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1'
                    or provider.model != requested_model):
                raise ValueError('Expected authorized endpoint and explicitly selected model')
            backend = read_json(campaign/'stages/capability/complete.json')['result']['backend']
            with provider.role_budget('developer', **limits):
                worker = DeepAgentsWorker(provider, backend, explicit_submission=True)
                generated = worker.run('developer', task['prompt'], output/'workers', evidence=task['context'],
                    initial_files=task['initial'], required_artifacts=['candidate.py', 'design.md'],
                    transport_recovery=TransportRecoveryAllowance(1))
            item = asdict(generated)
            write_json(output/'worker.json', item)
            candidate = verify_worker_artifact(item, 'candidate.py')
            verify_worker_artifact(item, 'design.md')
            if sha256(candidate) == next(v for k,v in bindings.items() if k.endswith('/candidate.py')):
                raise ValueError('Developer submitted unchanged parent')
            result.update(status='submitted', workspace=generated.workspace, candidate_sha256=sha256(candidate))
    except Exception as exc:
        result.update(status='failed', category=getattr(exc, 'category', type(exc).__name__), reason=redact(exc))
    finally:
        result['original_files_unchanged'] = all(sha256(p) == h for p,h in {**bindings, **framework}.items())
        if not result['original_files_unchanged']:
            result['status'] = 'failed'
        result['provider'] = provider.summary() if provider else {'request_count': 0}
        write_json(output/'result.json', result)
        print(json.dumps(result), flush=True)
    return 0 if result['status'] in {'prepared', 'submitted'} else 2


if __name__ == '__main__':
    raise SystemExit(main())
