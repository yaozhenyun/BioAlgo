"""Reuse exact model prose only; frozen scientific evaluations remain required."""
from copy import deepcopy
from pathlib import Path

import pytest

from bioalgo import copykat_campaign as campaign
from bioalgo.autonomy_seal import CampaignSeal
from bioalgo.campaign_limits import campaign_limits
from bioalgo.copykat_cohort import cohort_policy
from bioalgo.research_reuse import KIND, synthesis_bindings, load_research_synthesis, materialize_research_synthesis
from bioalgo.util import read_json, sha256, stable_hash, write_json
from test_copykat_campaign_flow import framework
from test_copykat_multimodal_campaign import multimodal


ENDPOINT = 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1/responses'


def make_bundle(base, *, evidence=None, contract='Frozen scientific contract', lessons='', limit=8000,
                text='Source S1: fixture model synthesis. Scientific limitations remain.', include_contract=True):
    evidence = evidence or {'source': 'S1'}
    (base/'source').mkdir(parents=True)
    (base/'evidence.md').write_text(text, encoding='utf-8')
    (base/'source/lessons.md').write_text(lessons, encoding='utf-8')
    (base/'source/scientific-contract.txt').write_text(contract, encoding='utf-8')
    original_lessons = base/'original-lessons.md'
    original_lessons.write_text(lessons, encoding='utf-8')
    config = {'resolved_model': 'fixture', 'resolved_endpoint': ENDPOINT,
              'lessons_file': original_lessons.name if lessons else None}
    seal = CampaignSeal(base/'source')
    seal.create(config, [original_lessons] if lessons else [])
    # A reusable submission must have actually received the full contract.
    # The legacy no-library prompt intentionally does not embed that contract.
    prompt = campaign.research_task_prompt(evidence, contract, limit)
    if include_contract:
        prompt = 'Authoritative task contract:\n' + contract + '\n' + prompt
    inputs = {'role': 'researcher', 'prompt': prompt,
              'initial': None, 'context': evidence}
    write_json(base/'source/research-inputs.json', inputs)
    receipt = write_json(base/'source/stage-receipt.json', {
        'inputs_sha256': stable_hash(inputs),
        'files': {'attempt-000/workers/fixture/evidence.md': sha256(base/'evidence.md')},
        'result': {'artifacts': [{'path': '/original/workers/fixture/evidence.md',
                                 'sha256': sha256(base/'evidence.md'), 'bytes': (base/'evidence.md').stat().st_size}],
                   'audit': {'completion_basis': 'evidence_artifact_submission'}},
    })
    seal.append('stage_completed', {'name': 'research-submission-0', 'receipt_sha256': sha256(receipt)})
    seal.append('terminal_not_qualified', {'rounds': 0})
    bindings = synthesis_bindings(evidence, contract, lessons, limit, 'fixture', ENDPOINT)
    manifest = write_json(base/'manifest.json', {'kind': KIND, 'source_run_id': 'fixture-prior',
        'source_stage': 'research-submission-0', 'origin': 'runtime_api_generated',
        'artifact_sha256': sha256(base/'evidence.md'), 'bindings': bindings})
    return manifest, bindings


def test_reuses_exact_bytes_and_explicitly_records_no_new_request(tmp_path):
    manifest, bindings = make_bundle(tmp_path/'bundle', lessons='Frozen prior limitations.')
    checked = load_research_synthesis(manifest, bindings)
    result = materialize_research_synthesis(checked, tmp_path/'stage')
    assert (tmp_path/'stage/evidence.md').read_bytes() == (manifest.parent/'evidence.md').read_bytes()
    assert result['origin'] == 'verified_prior_model_synthesis'
    assert read_json(tmp_path/'stage/reuse-provenance.json')['new_model_requests'] == 0
    assert len(checked['files']) == 8


@pytest.mark.parametrize('key', ['evidence_sha256', 'scientific_contract_sha256', 'lessons_sha256',
                                 'character_limit', 'model', 'endpoint'])
def test_changed_campaign_binding_rejected(tmp_path, key):
    manifest, bindings = make_bundle(tmp_path/'bundle')
    changed = deepcopy(bindings)
    changed[key] = 7999 if key == 'character_limit' else 'changed'
    with pytest.raises(ValueError, match='inputs or contract differ'):
        load_research_synthesis(manifest, changed)


def test_relabelled_manifest_cannot_hide_different_original_scientific_inputs(tmp_path):
    manifest, bindings = make_bundle(tmp_path/'bundle')
    changed = synthesis_bindings({'different_source': True}, 'Different scientific contract', '', 8000, 'fixture', ENDPOINT)
    document = read_json(manifest)
    document['bindings'] = changed
    write_json(manifest, document)
    with pytest.raises(ValueError, match='scientific inputs differ'):
        load_research_synthesis(manifest, changed)


def test_source_without_full_scientific_contract_cannot_be_reused(tmp_path):
    manifest, bindings = make_bundle(tmp_path/'bundle', include_contract=False)
    with pytest.raises(ValueError, match='scientific inputs differ'):
        load_research_synthesis(manifest, bindings)


@pytest.mark.parametrize('file', ['evidence.md', 'source/stage-receipt.json', 'source/research-inputs.json',
                                  'source/campaign-events.jsonl', 'source/lessons.md'])
def test_tampered_synthesis_or_provenance_rejected(tmp_path, file):
    manifest, bindings = make_bundle(tmp_path/'bundle', lessons='Frozen prior limitations.')
    path = manifest.parent/file
    if file.endswith('.json'):
        value = read_json(path)
        value['tampered'] = True
        write_json(path, value)
    elif file.endswith('.jsonl'):
        path.write_text(path.read_text().replace('stage_completed', 'stage_changed'))
    else:
        path.write_text(path.read_text() + ' changed')
    with pytest.raises(ValueError):
        load_research_synthesis(manifest, bindings)


def test_source_changed_after_loading_is_rejected_before_copy(tmp_path):
    manifest, bindings = make_bundle(tmp_path/'bundle')
    checked = load_research_synthesis(manifest, bindings)
    (manifest.parent/'evidence.md').write_text('Changed after validation')
    with pytest.raises(ValueError, match='changed after launch'):
        materialize_research_synthesis(checked, tmp_path/'stage')
    assert not (tmp_path/'stage').exists()


def test_reused_prose_still_obeys_hard_limit(tmp_path):
    manifest, bindings = make_bundle(tmp_path/'bundle', limit=8000, text='x'*8001)
    with pytest.raises(ValueError, match='unchanged complete-document limit'):
        load_research_synthesis(manifest, bindings)


@pytest.mark.parametrize('multimodal', ['cohort'], indirect=True)
def test_cohort_reuse_skips_only_duplicate_research_and_requires_all_delivery_replays(multimodal):
    config = multimodal.config
    limits = campaign_limits(config)
    contract = campaign.campaign_candidate_contract(cohort_policy(), config.get('candidate_timeout_seconds', 600),
                                                    config.get('candidate_execution_limits', {'memory_limit': '6g', 'cpu_limit': 2}))
    manifest, _ = make_bundle(multimodal.root/'research-bundle', evidence={'fixture': True},
                             contract=contract, limit=limits['research_synthesis_character_limit'])
    config['research_synthesis'] = str(manifest.relative_to(multimodal.root))
    result = campaign.run_campaign(multimodal.root, config, 'reuse-complete-fixture')
    assert result['status'] == 'qualified', result  # Mocked flow only, not scientific qualification.
    assert 'researcher' not in multimodal.roles
    assert 'experiment_manager' in multimodal.roles and 'developer' in multimodal.roles
    assert len(multimodal.replays) == 24
    run = multimodal.root/'runs/reuse-complete-fixture'
    assert (run/'stages/research-reuse/complete.json').is_file()
    assert not (run/'stages/research-submission-0').exists()
    seal = read_json(run/'campaign-seal.json')
    assert str(manifest) in seal['files']
    assert sha256(manifest.parent/'evidence.md') == sha256(run/'stages/research-reuse/attempt-000/evidence.md')
