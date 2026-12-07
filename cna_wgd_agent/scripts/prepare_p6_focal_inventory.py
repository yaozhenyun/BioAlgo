"""Inventory actual P6 focal truth without synthesizing candidate segment calls."""
from pathlib import Path
import json

import pandas as pd

from bioalgo.benchmark_focal import annotate_focal_events
from bioalgo.benchmark_segmentation import _validate
from bioalgo.real_benchmark import checked_facets_truth, upstream
from bioalgo.util import read_json, write_json, sha256


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / 'runs/p6-focal-truth-inventory-20260924'
    spec_path = root / 'configs/benchmarks/p6-focal-recovery.json'
    if out.exists() or spec_path.exists():
        raise FileExistsError('Fresh outputs required')
    manifest = root / 'data/st_cnabench/truth/P6_facets/P6_vis_rep1_full.truth.json'
    truth, vcf = checked_facets_truth(manifest, require_minor=False)
    records = []
    for line in vcf.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        fields = line.split('\t')
        info = dict(v.split('=', 1) for v in fields[7].split(';') if '=' in v)
        records.append({'Chromosome': fields[0], 'Start': int(fields[1]) - 1,
                        'End': int(info['END']), 'TotalCopy': int(info['TCN_EM'])})
    assayed = _validate(pd.DataFrame(records))
    upstream(root)
    from st_cnabench.evaluate.utils.constants import HG38_INFO
    events = annotate_focal_events(assayed.loc[assayed.TotalCopy != 2].reset_index(drop=True), HG38_INFO)
    source = root / 'runs/benchmark-p6-full-dna-20260924/result.json'
    prior = read_json(source)
    inference_path = root / 'runs/benchmark-p6-full-20260924/result.json'
    if sha256(inference_path) != prior['source_result_sha256']:
        raise ValueError('Original inference receipt changed')
    inference = read_json(inference_path)
    methods = [v['method'] for v in prior['predictions']]
    applications = []
    for pred in prior['predictions']:
        row = next(v for v in inference['applications'] if v['method'] == pred['method'])
        app = Path(row['application'])
        if sha256(app) != pred['application_sha256'] or sha256(app) != row['application_sha256']:
            raise ValueError('Application changed')
        state = row.get('optional_outputs', {}).get('segmentation_accuracy')
        if not state or state.get('status') != 'unsupported':
            raise ValueError('Expected explicit unsupported segment output, do not infer absence')
        applications.append({'method': pred['method'], 'application': str(app),
                             'sha256': sha256(app), 'segmentation_output': state})
    out.mkdir(parents=True)
    events.to_csv(out / 'truth_event_classes.tsv', sep='\t', index=False)
    record = {'status': 'verified_truth_only', 'dataset_id': truth['dataset_id'],
              'truth_manifest_sha256': sha256(manifest), 'source_vcf_sha256': sha256(vcf),
              'assayed_segments': len(assayed), 'altered_events': len(events),
              'focal_type1_events': int(events.Focal_Type1.sum()), 'focal_type2_events': int(events.Focal_Type2.sum()),
              'unknown_arm_events': int(events.Focal_Type2.isna().sum()), 'applications': applications,
              'inference_receipt_sha256': sha256(inference_path),
              'candidate_accuracy_computed': False, 'api_calls': 0}
    write_json(out / 'result.json', record)
    write_json(spec_path, {'schema_version': '1.0', 'methods': methods,
        'comparison_protocol': {'scope': 'Frozen P6 engineering outputs; no evaluator-created calls. Capability audit, not successful event-recovery evaluation.',
                               'source_result_sha256': sha256(source), 'truth_inventory_sha256': sha256(out / 'result.json')},
        'datasets': [{'dataset_id': truth['dataset_id'], 'unavailable_reason': 'Both frozen engineering candidates explicitly lack called CNA segments; native bin sensitivity cannot substitute for event recovery.'}]})
    print(json.dumps({k: v for k, v in record.items() if k != 'applications'}, indent=2))


if __name__ == '__main__':
    main()
