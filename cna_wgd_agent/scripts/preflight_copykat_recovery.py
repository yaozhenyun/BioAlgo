"""Isolated live developer interface check with explicitly injected disconnects.

Uses a tiny generic source fixture, never a scientific candidate or patient data.
Its artifacts are never imported into formal campaigns. Two faults occur before
network transmission to exhaust one provider retry and exercise graph recovery.
"""
from dataclasses import asdict
import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.autonomous import provider_for, verify_worker_artifact
from bioalgo.response_stream import StreamDisconnected
from bioalgo.util import read_json, write_json, sha256, redact
from bioalgo.workers import DeepAgentsWorker, TransportRecoveryAllowance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--credential-stdin', action='store_true')
    args = parser.parse_args()
    campaign, output = (ROOT / args.campaign).resolve(), (ROOT / args.output).resolve()
    if (not campaign.is_relative_to(ROOT / 'runs') or output.parent != ROOT / 'runs'
            or output.exists()):
        raise ValueError('Use a terminal campaign and fresh direct child of runs')
    if read_json(campaign / 'status.json')['status'] != 'not_qualified':
        raise ValueError('Preflight source must be terminal')
    config = read_json(campaign / 'campaign-seal.json')['configuration']
    bindings = {str(ROOT / 'src/bioalgo' / name): sha256(ROOT / 'src/bioalgo' / name)
                for name in ('workers.py', 'candidate_submission.py', 'provider.py', 'response_stream.py')}
    bindings[str(Path(__file__).resolve())] = sha256(__file__)
    if args.credential_stdin:
        key = sys.stdin.read().strip()
        if not re.fullmatch(r'sk-[A-Za-z0-9_-]+', key):
            raise ValueError('Expected credential on stdin')
        os.environ['LLM_API_KEY'] = key
        os.environ['LLM_BASE_URL'] = 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1'
        del key
    output.mkdir(parents=True, exist_ok=False)
    source = 'MODE = "draft"\n\ndef transform(value):\n    return value\n'
    limits = {'max_requests': 6, 'timeout_seconds': 180}
    write_json(output / 'inputs.json', {
        'scope': 'Generic developer interface fixture, not scientific qualification',
        'sources': bindings, 'limits': limits, 'source': source,
        'injected_failures': 'Exactly two disconnects before network send, after a model-owned source edit',
    })
    provider, fault_ids = None, []
    result = {'status': 'failed', 'scientific_qualification': False}
    try:
        provider = provider_for(output, config)
        provider.request_limit = limits['max_requests']
        if (not provider.configured or provider.base_url != 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1'
                or provider.model != config['resolved_model']):
            raise ValueError('Expected authorized provider and archived model')
        if provider.max_retries != 1 or not provider.retry_stream_disconnects:
            raise ValueError('Fixture requires the existing single provider disconnect retry')
        actual_transport = provider._transport

        def injected_transport(payload):
            drafts = list((output / 'workers').glob('session_*/candidate.py'))
            changed = len(drafts) == 1 and drafts[0].read_text() != source
            if changed and len(fault_ids) < 2:
                request_id = next(r['request_id'] for r in reversed(provider.records) if r['event'] == 'request_start')
                fault_ids.append(request_id)
                provider._record({'event': 'preflight_injected_disconnect_before_network', 'request_id': request_id})
                raise StreamDisconnected('Isolated preflight injected disconnect before network send')
            return actual_transport(payload)

        provider._transport = injected_transport
        backend = read_json(campaign / 'stages/capability/complete.json')['result']['backend']
        recovery = TransportRecoveryAllowance(1)
        with provider.role_budget('developer', **limits):
            worker = DeepAgentsWorker(provider, backend, max_steps=64, explicit_submission=True)
            generated = worker.run('developer',
                'This is an isolated tool-interface fixture, not a scientific algorithm. '
                'In candidate.py change exactly MODE = "draft" to MODE = "edited", leaving transform unchanged. '
                'Then submit the edited file and a brief design stating what changed and that no performance was tested. '
                'Use a focused file edit. You may supply design_content directly to submit_candidate. '
                'No source execution or external files are needed. Do not return final prose instead of submitting.',
                output / 'workers', initial_files={'candidate.py': source},
                required_artifacts=['candidate.py', 'design.md'], transport_recovery=recovery)
        item = asdict(generated)
        write_json(output / 'worker.json', item)
        candidate = verify_worker_artifact(item, 'candidate.py')
        verify_worker_artifact(item, 'design.md')
        if candidate.read_text() != source.replace('"draft"', '"edited"'):
            raise ValueError('Fixture edit differs from requested change')
        if len(fault_ids) != 2 or recovery.used != 1:
            raise ValueError('Fixture did not exercise exactly one same-session recovery')
        if len(list((output / 'workers').glob('session_*'))) != 1:
            raise ValueError('Recovery created a fresh worker session')
        result.update(status='passed', same_workspace=True, transport_recoveries=recovery.used)
    except Exception as exc:
        result.update(category=getattr(exc, 'category', type(exc).__name__), reason=redact(exc))
    finally:
        result['original_files_unchanged'] = all(sha256(p) == digest for p, digest in bindings.items())
        if not result['original_files_unchanged']:
            result['status'] = 'failed'
        result['provider'] = provider.summary() if provider else {'request_count': 0}
        result['injected_before_network_request_ids'] = fault_ids
        result['actual_transport_calls'] = result['provider']['request_count'] - len(fault_ids)
        write_json(output / 'result.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result['status'] == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
