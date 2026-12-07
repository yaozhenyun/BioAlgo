"""Exact reuse of a submitted synthesis with unchanged scientific inputs.

This reuses model-authored prose only. It does not reuse measurements, choose an
algorithm, certify scientific claims, or recover an incomplete model response.
"""
import hashlib
from pathlib import Path

from .autonomy_seal import verify_events
from .util import read_json, sha256, stable_hash, write_json


KIND = 'bioalgo_research_synthesis_v1'
FILES = ('manifest.json', 'evidence.md', 'source/campaign-seal.json',
         'source/campaign-events.jsonl', 'source/stage-receipt.json',
         'source/research-inputs.json', 'source/scientific-contract.txt', 'source/lessons.md')


def synthesis_bindings(evidence, contract, lessons, character_limit, model, endpoint):
    digest = lambda text: hashlib.sha256(text.encode('utf-8')).hexdigest()
    return {'evidence_sha256': stable_hash(evidence), 'scientific_contract_sha256': digest(contract),
            'lessons_sha256': digest(lessons), 'character_limit': character_limit,
            'model': model, 'endpoint': endpoint}


def load_research_synthesis(path, bindings):
    """Fail closed unless original submission, provenance and inputs all match."""
    path = Path(path).resolve()
    if path.name != 'manifest.json':
        raise ValueError('Research synthesis requires manifest.json')
    base = path.parent
    paths = []
    for name in FILES:
        file = base/name
        if (file.is_symlink() or not file.resolve().is_relative_to(base)
                or not file.is_file() or file.stat().st_size > 2_000_000
                or (file.stat().st_size == 0 and name != 'source/lessons.md')):
            raise ValueError('Missing, unsafe or oversized research synthesis file: ' + name)
        paths.append(file)
    manifest = read_json(path)
    if manifest.get('kind') != KIND or manifest.get('bindings') != bindings:
        raise ValueError('Research synthesis inputs or contract differ from this campaign')
    if (manifest.get('origin') != 'runtime_api_generated'
            or not isinstance(manifest.get('source_run_id'), str) or not manifest['source_run_id']):
        raise ValueError('Research synthesis requires explicit model-owned source identity')
    artifact = base/'evidence.md'
    if sha256(artifact) != manifest.get('artifact_sha256'):
        raise ValueError('Research synthesis artifact changed')
    content = artifact.read_text(encoding='utf-8')
    if not content.strip() or len(content) > bindings['character_limit']:
        raise ValueError('Reused research synthesis exceeds the unchanged complete-document limit')

    events = verify_events(base/'source')
    if not events[-1]['event'].startswith('terminal_'):
        raise ValueError('Research synthesis source campaign has not terminated')
    source_seal = read_json(base/'source/campaign-seal.json')
    config = source_seal['configuration']
    if (config.get('resolved_model') != bindings['model']
            or config.get('resolved_endpoint') != bindings['endpoint']):
        raise ValueError('Research synthesis source model or endpoint differs')
    receipt_path = base/'source/stage-receipt.json'
    completions = [event for event in events if event['event'] == 'stage_completed'
                   and event['payload'].get('name') == manifest.get('source_stage')]
    if len(completions) != 1 or completions[0]['payload'].get('receipt_sha256') != sha256(receipt_path):
        raise ValueError('Research synthesis receipt is not bound to its original event chain')
    receipt = read_json(receipt_path)
    source_inputs = read_json(base/'source/research-inputs.json')
    source_contract = (base/'source/scientific-contract.txt').read_text(encoding='utf-8')
    source_lessons = (base/'source/lessons.md').read_text(encoding='utf-8')
    if (set(source_inputs) != {'role', 'prompt', 'initial', 'context'}
            or source_inputs['role'] != 'researcher' or source_inputs['initial'] is not None
            or stable_hash(source_inputs) != receipt['inputs_sha256']):
        raise ValueError('Research synthesis original inputs do not match the completed stage')
    if (source_contract not in source_inputs['prompt']
            or f"Complete synthesis limit: {bindings['character_limit']} characters" not in source_inputs['prompt']
            or synthesis_bindings(source_inputs['context'], source_contract, source_lessons,
                                  bindings['character_limit'], bindings['model'], bindings['endpoint']) != bindings):
        raise ValueError('Research synthesis scientific inputs differ from the original submission')
    lessons_name = config.get('lessons_file')
    lessons_digests = [digest for name,digest in source_seal['files'].items()
                       if lessons_name and name.replace('\\', '/').endswith('/' + lessons_name)]
    if ((lessons_name and lessons_digests != [sha256(base/'source/lessons.md')])
            or (not lessons_name and source_lessons)):
        raise ValueError('Research synthesis lessons differ from the original seal')
    result = receipt['result']
    artifacts = [item for item in result.get('artifacts', []) if Path(item['path']).name == 'evidence.md']
    receipt_hashes = [digest for name, digest in receipt.get('files', {}).items()
                      if Path(name).name == 'evidence.md']
    if (len(artifacts) != 1 or artifacts[0].get('sha256') != sha256(artifact)
            or artifacts[0].get('bytes') != artifact.stat().st_size
            or receipt_hashes != [sha256(artifact)]
            or result.get('audit', {}).get('completion_basis') != 'evidence_artifact_submission'):
        raise ValueError('Research synthesis was not an intact completed model submission')
    return {'manifest': manifest, 'content': content, 'artifact': artifact,
            'files': paths, 'file_hashes': {str(file): sha256(file) for file in paths}}


def materialize_research_synthesis(checked, output):
    """Copy the exact original bytes into a fresh, explicitly labelled stage."""
    for path, expected in checked['file_hashes'].items():
        if sha256(path) != expected:
            raise ValueError('Research synthesis changed after launch preparation')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    artifact = output/'evidence.md'
    with artifact.open('xb') as stream:
        stream.write(checked['artifact'].read_bytes())
    if sha256(artifact) != checked['manifest']['artifact_sha256']:
        raise ValueError('Research synthesis copy differs from its model original')
    provenance = write_json(output/'reuse-provenance.json', {
        'status': 'verified_prior_model_synthesis', 'new_model_requests': 0,
        'manifest': checked['manifest'], 'input_file_hashes': checked['file_hashes'],
        'scope': 'Reused unverified research prose; no reused candidate measurements or qualification claim',
    })
    return {'workspace': str(output), 'origin': 'verified_prior_model_synthesis',
            'source_run_id': checked['manifest']['source_run_id'],
            'artifacts': [{'path': str(path), 'sha256': sha256(path), 'bytes': path.stat().st_size}
                          for path in (artifact, provenance)]}
