"""Bind new CopyKAT execution to the exact original OCI image across stores.

Historical protocols retain their original image identity. A new launch may use
the configuration digest only when raw OCI metadata proves its membership in
that original index. No Docker tag, arbitrary ID override, or fallback is used.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

BINDING_NAME = 'container-image-binding.json'
PROOF_ENV = 'BIOALGO_IMAGE_PROOFS'


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch(r'sha256:[a-f0-9]{64}', value):
        raise ValueError('Pinned image digest required')
    return value


def _blob(proof, key, expected):
    try:
        raw = base64.b64decode(proof[key], validate=True)
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError('Invalid image identity proof blob') from exc
    if 'sha256:' + _sha(raw) != _digest(expected):
        raise ValueError('Image identity proof digest mismatch')
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError('Invalid image identity JSON') from exc
    if not isinstance(value, dict):
        raise ValueError('Image identity JSON must be an object')
    return value


def verify_proof(source_image, proof):
    """Recompute the index -> Linux/amd64 manifest -> config hash chain."""
    index = _blob(proof, 'index_base64', source_image)
    if index.get('mediaType') != 'application/vnd.oci.image.index.v1+json':
        raise ValueError('Expected the preserved OCI image index')
    manifests = [item for item in index.get('manifests', [])
                 if item.get('platform', {}).get('os') == 'linux'
                 and item.get('platform', {}).get('architecture') == 'amd64']
    if len(manifests) != 1:
        raise ValueError('Ambiguous Linux/amd64 image manifest')
    manifest = _blob(proof, 'manifest_base64', manifests[0]['digest'])
    image = _digest(manifest['config']['digest'])
    config = _blob(proof, 'config_base64', image)
    if config.get('os') != 'linux' or config.get('architecture') != 'amd64':
        raise ValueError('Image proof platform mismatch')
    if not config.get('rootfs', {}).get('diff_ids'):
        raise ValueError('Image proof lacks filesystem layer identities')
    return image, config


def execution_identity(source_image):
    """Resolve and inspect a new launch; never rewrite a historical record."""
    _digest(source_image)
    configured = os.environ.get(PROOF_ENV)
    proof = None
    if configured:
        document = json.loads(Path(configured).read_text())
        matches = [item for item in document.get('images', [])
                   if item.get('source_image') == source_image]
        if document.get('schema') != 1 or len(matches) != 1:
            raise ValueError('Missing or ambiguous image identity proof')
        proof = matches[0]['proof']
        image, expected = verify_proof(source_image, proof)
    else:
        image, expected = source_image, None
    inspected = json.loads(subprocess.check_output(['docker', 'image', 'inspect', image], text=True))
    if len(inspected) != 1 or inspected[0].get('Id') != image:
        raise ValueError('Pinned execution image is unavailable or changed')
    actual = inspected[0]
    if expected is not None:
        if (actual.get('Os') != expected['os'] or actual.get('Architecture') != expected['architecture']
                or actual.get('RootFS', {}).get('Layers') != expected['rootfs']['diff_ids']):
            raise ValueError('Execution image platform or layers differ from proof')
        for key, value in expected['config'].items():
            if actual.get('Config', {}).get(key) != value:
                raise ValueError('Execution image configuration differs from proof: ' + key)
    return {'source_image': source_image, 'execution_image': image, 'proof': proof}


def bind_launch(run, source_image):
    run = Path(run).resolve()
    protocol_bytes = (run / 'protocol.json').read_bytes()
    if json.loads(protocol_bytes).get('image') != source_image:
        raise ValueError('Prepared CopyKAT protocol declares another image')
    if (run / 'output').exists() or (run / 'container-id.txt').exists():
        raise FileExistsError('Existing CopyKAT execution must not be relaunched')
    identity = execution_identity(source_image)
    binding = {'schema': 1, 'protocol_sha256': _sha(protocol_bytes), **identity}
    with (run / BINDING_NAME).open('x') as stream:
        stream.write(json.dumps(binding, indent=2) + '\n')
    return identity['execution_image']


def checked_terminal_image(run, protocol, actual_image, source_image):
    """Strict legacy behavior, or a self-contained verified new-run binding."""
    run = Path(run)
    sidecar = run / BINDING_NAME
    if not sidecar.exists():
        if actual_image != source_image:
            raise ValueError('CopyKAT terminal image differs without a verified binding')
        return {}
    if protocol.get('image') != source_image:
        raise ValueError('CopyKAT source protocol image differs')
    raw = sidecar.read_bytes()
    binding = json.loads(raw)
    if (binding.get('schema') != 1 or binding.get('source_image') != source_image
            or binding.get('protocol_sha256') != _sha((run / 'protocol.json').read_bytes())):
        raise ValueError('CopyKAT execution binding or protocol changed')
    proof = binding.get('proof')
    expected = source_image if proof is None else verify_proof(source_image, proof)[0]
    if binding.get('execution_image') != expected or actual_image != expected:
        raise ValueError('CopyKAT terminal image does not match its execution proof')
    return {'execution_image': actual_image, 'image_binding_sha256': _sha(raw)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bind', type=Path, required=True)
    parser.add_argument('--source', required=True)
    args = parser.parse_args()
    print(bind_launch(args.bind, args.source))
