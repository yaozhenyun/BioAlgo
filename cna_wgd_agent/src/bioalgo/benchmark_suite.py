"""Deterministic task suite: preserve missing evidence and per-task outcomes."""
import json
from pathlib import Path
import re

from .real_benchmark import file_hash
from .util import redact, write_json

TASKS = {'cna_profile', 'rna_proxy_profile', 'published_dna_correlation', 'normal_diploid_rmse', 'published_cn_loh', 'cn_loh', 'segmentation_accuracy', 'subclone_genomic_profile', 'tumor_normal', 'subclone_detection_in_slice',
         'subclone_detection_organ', 'clonal_evolution', 'cna_resolution', 'computational_efficiency', 'published_mouse_clone_correlation'}
NEEDS_TRUTH = {'cna_profile', 'rna_proxy_profile', 'published_dna_correlation', 'normal_diploid_rmse', 'published_cn_loh', 'cn_loh', 'segmentation_accuracy', 'subclone_genomic_profile', 'tumor_normal', 'subclone_detection_in_slice', 'subclone_detection_organ', 'published_mouse_clone_correlation'}
PARAMETERS = {'cna_profile': {'bin_size'}, 'rna_proxy_profile': set(), 'cn_loh': {'bin_size'},
    'published_dna_correlation': {'minimum_coverage'}, 'normal_diploid_rmse': {'minimum_coverage'}, 'published_cn_loh': {'minimum_coverage'},
    'segmentation_accuracy': set(),
    'subclone_genomic_profile': {'bin_size', 'gt_log2_threshold'}, 'published_mouse_clone_correlation': {'minimum_coverage'},
    'tumor_normal': {'spatial_threshold', 'seed'}, 'subclone_detection_in_slice': {'spatial_threshold', 'seed'},
    'subclone_detection_organ': {'spatial_threshold', 'seed'},
    'clonal_evolution': {'mode', 'subset_tolerance'}, 'cna_resolution': set(), 'computational_efficiency': set()}


def run_suite(root, spec_path, output):
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    if spec.get('schema_version') != '1.0' or not isinstance(spec.get('evaluations'), list) or not spec['evaluations']:
        raise ValueError('Suite requires schema_version 1.0 and nonempty evaluations')
    required = spec.get('required_tasks')
    if not isinstance(required, list) or not required or not set(required) <= TASKS:
        raise ValueError('Explicit supported required_tasks list required')
    seen, tasks = set(), set()
    for item in spec['evaluations']:
        if not isinstance(item, dict) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,99}', item.get('id', '')):
            raise ValueError('Invalid evaluation ID')
        if item['id'] in seen or item.get('task') not in TASKS:
            raise ValueError('Duplicate evaluation ID or unsupported task')
        seen.add(item['id'])
        tasks.add(item['task'])
        if set(item) - {'id', 'task', 'inputs', 'truth', 'parameters', 'unavailable_reason', 'unavailable_kind'}:
            raise ValueError('Unknown evaluation fields')
        if item.get('unavailable_reason'):
            if not isinstance(item['unavailable_reason'], str):
                raise ValueError('Unavailable reason must be text')
            if item.get('unavailable_kind', 'blocked') not in {'blocked', 'unsupported'}:
                raise ValueError('Unavailable kind must be blocked or unsupported')
            continue
        if 'unavailable_kind' in item:
            raise ValueError('Unavailable kind requires an explicit reason')
        if not isinstance(item.get('inputs'), dict) or not item['inputs'] or not all(isinstance(v, str) for v in item['inputs'].values()):
            raise ValueError('Each runnable evaluation requires MethodName=manifest inputs')
        if item['task'] in NEEDS_TRUTH and not isinstance(item.get('truth'), str):
            raise ValueError('Truth manifest required for accuracy evaluation')
        params = item.get('parameters', {})
        if not isinstance(params, dict) or not set(params) <= PARAMETERS[item['task']]:
            raise ValueError('Unknown task parameters')
    if not set(required) <= tasks:
        raise ValueError('Every required task needs an evaluation or explicit unavailable reason')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'suite_spec.json', spec)
    record = {'schema_version': '1.0', 'status': 'running', 'spec_sha256': file_hash(spec_path),
              'required_tasks': required, 'evaluations': [], 'overall_accuracy_score': None,
              'policy': 'Task-specific results only; missing truth or unsupported outputs are not passed evaluations.'}
    write_json(output / 'result.json', record)

    def resolve(value):
        path = Path(value)
        return path.resolve() if path.is_absolute() else (spec_path.parent / path).resolve()

    for item in spec['evaluations']:
        row = {'id': item['id'], 'task': item['task'], 'adapter_invoked': False}
        if item.get('unavailable_reason'):
            row.update(status=item.get('unavailable_kind', 'blocked'), reason=item['unavailable_reason'])
        else:
            try:
                inputs = {name: resolve(path) for name, path in item['inputs'].items()}
                truth = resolve(item['truth']) if item['task'] in NEEDS_TRUTH else None
                params = item.get('parameters', {})
                destination = output / item['id']
                task = item['task']
                row['adapter_invoked'] = True
                if task == 'cna_profile':
                    from .real_benchmark import evaluate_cna_profile
                    result = evaluate_cna_profile(root, inputs, truth, destination, **params)
                elif task == 'rna_proxy_profile':
                    from .benchmark_rna_proxy import evaluate_rna_proxy
                    result = evaluate_rna_proxy(root, inputs, truth, destination)
                elif task in {'published_dna_correlation', 'normal_diploid_rmse'}:
                    from .benchmark_published_dna import evaluate_published_dna
                    result = evaluate_published_dna(root, inputs, truth, destination,
                        normal=task == 'normal_diploid_rmse', **params)
                elif task == 'cn_loh':
                    from .benchmark_loh import evaluate_cn_loh
                    result = evaluate_cn_loh(root, inputs, truth, destination, **params)
                elif task == 'published_cn_loh':
                    from .benchmark_published_loh import evaluate_published_loh
                    result = evaluate_published_loh(root, inputs, truth, destination, **params)
                elif task == 'segmentation_accuracy':
                    from .benchmark_segmentation import evaluate_segmentation
                    result = evaluate_segmentation(root, inputs, truth, destination)
                elif task == 'subclone_genomic_profile':
                    from .benchmark_clone_profiles import evaluate_clone_profiles
                    result = evaluate_clone_profiles(root, inputs, truth, destination, **params)
                elif task == 'published_mouse_clone_correlation':
                    from .benchmark_published_mouse import evaluate_mouse_correlations
                    result = evaluate_mouse_correlations(root, inputs, truth, destination, **params)
                elif task in {'tumor_normal', 'subclone_detection_in_slice', 'subclone_detection_organ'}:
                    from .benchmark_labels import evaluate_labels
                    result = evaluate_labels(root, inputs, truth, destination, task=task, **params)
                elif task == 'clonal_evolution':
                    from .benchmark_evolution import infer_evolution
                    result = infer_evolution(root, inputs, destination, **params)
                elif task == 'cna_resolution':
                    from .benchmark_resolution import evaluate_resolution
                    result = evaluate_resolution(root, inputs, destination)
                else:
                    from .benchmark_efficiency import evaluate_efficiency
                    result = evaluate_efficiency(root, inputs, destination)
                status = result['status']
                if status == 'completed' and (result.get('unscored_methods') or any(not m.get('eligible_for_comparison', True) for m in result.get('measurements', []))):
                    status = 'partial'
                report = destination / 'result.json'
                row.update(status=status, result=f'{item["id"]}/result.json', result_sha256=file_hash(report))
            except FileNotFoundError as exc:
                row.update(status='blocked', reason='Missing required artifact: ' + redact(exc))
            except Exception as exc:
                row.update(status='failed', error_type=type(exc).__name__, reason=redact(exc))
        record['evaluations'].append(row)
        write_json(output / 'result.json', record)
    states = [row['status'] for row in record['evaluations']]
    record['status'] = states[0] if len(set(states)) == 1 else 'partial'
    record['counts'] = {state: states.count(state) for state in sorted(set(states))}
    write_json(output / 'result.json', record)
    return record
