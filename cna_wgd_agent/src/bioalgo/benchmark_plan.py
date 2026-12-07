"""Inspect a complete candidate panel without launching inference or model calls."""
from collections import Counter, defaultdict
from pathlib import Path
import shutil

import pandas as pd

from .observations import ObservationReader
from .real_execution import (candidate_input_issue, freeze_protocol, project_path,
                             validate_candidates, verify_frozen)
from .util import read_json, sha256, write_json


def plan_benchmark(root, protocol, candidates, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Fresh plan directory required')
    panel_path = project_path(root, candidates)
    panel_hash = sha256(panel_path)
    panel = validate_candidates(root, read_json(panel_path))
    frozen = freeze_protocol(root, protocol)
    cases, pairs, tasks, sections = [], [], [], defaultdict(list)
    for case in frozen['protocol']['datasets']:
        # freeze_protocol already hashed payloads. Opening the reader here checks
        # stored dimensions and axes without allocating a dense high-resolution X.
        with ObservationReader(case['observation'], verify_hashes=False) as obs:
            n, g = map(int, obs.shape)
            meta = obs.manifest
            sparse_issue = None
            if meta.get('information_tier') not in {'rna_reference_free', 'reference_free',
                                                   'rna_supplied_reference', 'supplied_reference'}:
                sparse_issue = 'Portable CSR export needs an explicit RNA-only information tier'
            elif meta.get('count_mask_kind') != 'all_assayed' and not obs.axes['count_mask'].all():
                sparse_issue = 'Portable CSR export cannot represent unassayed counts'
            cases.append({'case_id': case['id'], 'dataset_id': meta['id'],
                          'patient_id': case['patient_id'], 'section_id': case['section_id'],
                          'storage_format': obs.storage, 'observations': n, 'genes': g,
                          'input_entries': n * g, 'manifest_sha256': sha256(obs.path),
                          'source_verified_identity': case['id'] in frozen['source_verified_identities']})
            sections[(case['patient_id'], case['section_id'])].append(case['id'])
            for candidate in panel:
                issue = candidate_input_issue(meta, candidate)
                if not issue and candidate['io_contract'] == 'bioalgo_csr_v1':
                    issue = sparse_issue
                # Exact payload for one fully retained CSR prediction: float32
                # signal plus uint8 call mask. Index/header/duplicate/input bytes
                # are excluded, so this is not a total disk-space estimate.
                payload = n * g * 5 if not issue and candidate['io_contract'] == 'bioalgo_csr_v1' else None
                pairs.append({'case_id': case['id'], 'method': candidate['id'],
                              'io_contract': candidate['io_contract'],
                              'status': 'unsupported' if issue else 'compatible', 'reason': issue,
                              'full_retention_single_prediction_payload_bytes': payload})
        for entry in case['evaluations']:
            tasks.append({'case_id': case['id'], 'task': entry['task'],
                          'declaration': entry.get('unavailable_kind', 'blocked')
                              if entry.get('unavailable_reason') else 'configured',
                          'reason': entry.get('unavailable_reason'),
                          'truth_declared': bool(entry.get('truth'))})
    verify_frozen(frozen)
    if panel_hash != sha256(panel_path):
        raise ValueError('Candidate panel changed during planning')
    validate_candidates(root, read_json(panel_path))
    parent = output.parent
    while not parent.exists():
        parent = parent.parent
    free = shutil.disk_usage(parent).free
    payload = sum(p['full_retention_single_prediction_payload_bytes'] or 0 for p in pairs)
    known = sum(p['full_retention_single_prediction_payload_bytes'] is not None for p in pairs)
    repeated = [{'patient_id': patient, 'section_id': section, 'cases': views}
                for (patient, section), views in sections.items() if len(views) > 1]
    result = {'status': 'planned', 'scope': frozen['protocol']['scope'],
              'datasets': len(cases), 'methods': len(panel), 'planned_pairs': len(pairs),
              'compatible_pairs': sum(p['status'] == 'compatible' for p in pairs),
              'declared_tasks': len(tasks), 'task_declarations': dict(Counter(t['declaration'] for t in tasks)),
              'declared_section_groups': len(sections), 'repeated_section_views': repeated,
              'source_verified_identity_cases': len(frozen['source_verified_identities']),
              'candidate_panel_sha256': panel_hash, 'inference_runs': 0, 'api_calls': 0,
              'storage': {'available_bytes_at_plan': free,
                          'known_full_retention_single_prediction_payload_bytes': payload,
                          'pairs_with_known_payload': known, 'pairs_without_payload_estimate': len(pairs) - known,
                          'full_retention_payload_exceeds_available': payload > free,
                          'scope': 'Single float32 signal + uint8 mask per fully retained CSR pair. Excludes input exports, retained copies, index arrays, NPZ outputs, optional outputs and temporary files. Smaller candidate retention changes actual size; this is not a guaranteed upper bound or admission check.'},
              'limitations': ['Configured means declared inputs exist, not completed evaluation or confirmed algorithm capability.',
                              'Hashes, axes and contract compatibility are checked; this does not rerun all count/metric validations.',
                              'Section groups use declared patient/section IDs, not proof of biological independence. Repeated resolution views must not count as independent replicates.',
                              'Unavailable tasks remain in the denominator. No overall accuracy score is computed.',
                              'A later run-candidates invocation freezes inputs again; this plan is not a completed run.']}
    output.mkdir(parents=True)
    write_json(output / 'protocol.json', frozen)
    write_json(output / 'candidates.json', panel)
    pd.DataFrame(cases).to_csv(output / 'cases.tsv', sep='\t', index=False)
    pd.DataFrame(pairs).to_csv(output / 'applications.tsv', sep='\t', index=False)
    pd.DataFrame(tasks).to_csv(output / 'tasks.tsv', sep='\t', index=False)
    write_json(output / 'result.json', result)
    return result
