"""Prepare every deferred QC100 resolution without starting inference."""
from copy import deepcopy
import json
from pathlib import Path

from bioalgo.util import read_json, sha256, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    parent = root / 'configs/real_benchmark_public_complete.json'
    source = read_json(parent)
    receipt = root / 'data/st_cnabench/spatch_remaining_batches_20260924.json'
    targets = {resolution: root / f'configs/real_benchmark_spatch_qc100_{resolution}_all.json'
               for resolution in ('native', '16um')}
    if any(path.exists() for path in [receipt, *targets.values()]):
        raise FileExistsError('Fresh batch definitions required')
    rows, covered = [], set()
    for resolution, target in targets.items():
        protocol = deepcopy(source)
        cases = [case for case in protocol['datasets']
                 if case['id'].startswith('SPATCH_COAD_QC100_') and case['id'].endswith('_' + resolution)]
        if len(cases) != 4 or len({case['section_id'] for case in cases}) != 4:
            raise ValueError('Complete four-technology resolution stratum required')
        protocol['datasets'] = cases
        # Larger matrices have much larger serialization and validation costs.
        # Declare this before execution; no after-the-fact success-driven retry.
        protocol['timeout_seconds'] = 3600
        protocol['scope'] = (
            f'Full prepared-input parent panel, complete {resolution} QC100 SPATCH stratum across four technologies. '
            'All prepared observations and genes retained in the input. Full tissue extension, not exact paper ROI. '
            'RNA consensus concordance is not independent DNA accuracy. One-hour predeclared candidate timeout for '
            'these larger matrices; same pinned Docker image, 1 CPU and 1 GiB memory.')
        write_json(target, protocol)
        case_rows = []
        for case in cases:
            manifest = root / case['observation']
            meta = read_json(manifest)
            shape = meta['prepared_shape']
            case_rows.append({'id': case['id'], 'section_id': case['section_id'], 'shape': shape,
                              'observation_manifest_sha256': sha256(manifest),
                              'single_full_retention_prediction_payload_bytes': shape[0] * shape[1] * 5})
            covered.add(case['id'])
        rows.append({'resolution': resolution, 'protocol': str(target.relative_to(root)),
                     'protocol_sha256': sha256(target), 'candidate_timeout_seconds': 3600,
                     'status': 'prepared_not_run', 'datasets': case_rows})
    expected = {case['id'] for case in source['datasets']
                if case['id'].startswith('SPATCH_COAD_QC100_') and not case['id'].endswith('_32um')}
    if covered != expected:
        raise ValueError('A deferred SPATCH view was omitted or added')
    result = {'status': 'prepared_not_run', 'parent_protocol_sha256': sha256(parent),
              'batches': rows, 'covered_views': len(covered), 'declared_task_evaluations': len(covered) * len(source['required_tasks']),
              'policy': 'Operational batches preserve all parent views. No data reduction, inference, model calls or downloads. Storage/readiness must be checked before execution.'}
    write_json(receipt, result)
    print(json.dumps({'status': result['status'], 'views': len(covered),
                      'declared_tasks': result['declared_task_evaluations'], 'receipt': str(receipt)}, indent=2), flush=True)


if __name__ == '__main__':
    main()
