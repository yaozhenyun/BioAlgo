"""Bounded research-role check; never starts a scientific campaign or candidate."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bioalgo.copykat_research import load_research
from bioalgo.copykat_campaign import campaign_candidate_contract, research_character_budget, validate_research_handoff
from bioalgo.autonomous import provider_for
from bioalgo.copykat_protocol import frozen_policy
from bioalgo.provider import Provider
from bioalgo.research_portfolio import RESEARCH_PORTFOLIO_PROMPT
from bioalgo.util import write_json, sha256
from bioalgo.workers import DeepAgentsWorker


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--research', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/copykat_autonomous.yaml')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    lessons = (ROOT/config['lessons_file']).read_text() if config.get('lessons_file') else ''
    limits = config['role_budgets']['researcher']
    context, _ = load_research(args.research)
    if 'method_library' not in context:
        raise SystemExit('This check requires an expanded method library')
    if args.output.exists():
        raise SystemExit('Use a fresh preflight directory')
    credential = sys.stdin.read().strip()
    if not re.fullmatch(r'sk-[A-Za-z0-9_-]+', credential):
        raise SystemExit('Expected authorized credential on stdin')
    os.environ['LLM_API_KEY'] = credential
    os.environ['LLM_BASE_URL'] = 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1'
    del credential
    args.output.mkdir(parents=True)
    bindings = {str(p.resolve()):sha256(p) for p in (ROOT/'src/bioalgo').glob('*.py')}
    bindings[str(Path(__file__).resolve())] = sha256(__file__)
    write_json(args.output/'inputs.json', {'framework_files':bindings,'role_limits':limits,
        'character_limit':research_character_budget(lessons),'config_sha256':sha256(args.config),
        'scope':'Current research worker only; no campaign or candidate execution'})
    provider = provider_for(args.output, config)
    provider.request_limit = limits['max_requests']
    with provider.role_budget('researcher', **limits):
        result = DeepAgentsWorker(provider, 'native', explicit_submission=True).run(
            'researcher', RESEARCH_PORTFOLIO_PROMPT+'\nAuthoritative task contract:\n'+campaign_candidate_contract(frozen_policy(),config['candidate_timeout_seconds'])+
            '\nComplete synthesis limit: '+str(research_character_budget(lessons))+' characters including headings. '+
            'Prioritize complete estimator definitions and limitations over repeated source descriptions.', args.output / 'workers',
            required_artifacts=['evidence.md'], evidence=context,research_character_limit=research_character_budget(lessons))
    text = (Path(result.workspace) / 'evidence.md').read_text()
    validate_research_handoff(text, lessons)
    if not all(sha256(p)==expected for p,expected in bindings.items()):
        raise ValueError('Framework changed during research preflight')
    summary = {'status': 'research_artifact_generated', 'workspace': result.workspace,
               'characters': len(text), 'provider': provider.summary(),
               'source_ids_mentioned': [c['id'] for c in context['method_library']['cards'] if c['id'] in text],
               'scope': 'Interface and source coverage observation, not research quality certification or algorithm qualification',
               'formal_campaign_started': False}
    write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary))
