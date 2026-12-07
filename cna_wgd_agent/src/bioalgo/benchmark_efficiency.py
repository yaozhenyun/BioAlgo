"""Truth-free runtime reporting with failed runs kept outside success comparisons."""
import importlib
import json
from pathlib import Path
import re
import shutil
from types import SimpleNamespace

import numpy as np

from .datasets import BENCH_COMMIT
from .real_benchmark import checked_artifact, file_hash, upstream
from .util import write_json


def evaluate_efficiency(root, measurements, output):
    import pandas as pd
    if not measurements:
        raise ValueError('At least one measurement required')
    records, comparison = [], None
    for name, manifest in measurements.items():
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]*', name):
            raise ValueError('Invalid method name')
        meta, path = checked_artifact(manifest, 'perf')
        for key in ('dataset_id', 'input_sha256', 'hardware', 'execution_environment', 'measurement_scope', 'measurement_tool'):
            if not meta.get(key):
                raise ValueError('Missing measurement provenance: ' + key)
        if meta['measurement_tool'] != 'GNU time -v' or meta.get('memory_scope') != 'algorithm_process_tree':
            raise ValueError('Requires algorithm-process GNU time measurement, not Docker client memory')
        if meta.get('status') not in {'completed', 'failed', 'timed_out', 'cancelled', 'artifact_missing'}:
            raise ValueError('Terminal run status required')
        identity = json.dumps({key: meta[key] for key in ('dataset_id', 'input_sha256', 'hardware', 'execution_environment', 'measurement_scope')}, sort_keys=True)
        if comparison is not None and identity != comparison:
            raise ValueError('Efficiency comparison requires identical inputs, hardware, environment and scope')
        comparison = identity
        text = path.read_text()
        patterns = {'runtime': r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\d+:\d+(?::\d+)?(?:\.\d+)?)',
                    'rss': r'Maximum resident set size \(kbytes\): (\d+)',
                    'cpu': r'Percent of CPU this job got: (\d+)%', 'exit': r'Exit status: (\d+)'}
        values = {}
        for key, pattern in patterns.items():
            matches = re.findall(pattern, text)
            if len(matches) != 1:
                raise ValueError('Missing or ambiguous GNU time field: ' + key)
            values[key] = matches[0]
        exit_code = int(values['exit'])
        if meta['status'] == 'completed' and exit_code != 0:
            raise ValueError('Completed run has nonzero exit status')
        records.append((name, meta, path, values, file_hash(manifest)))
    upstream(root)
    loader = importlib.import_module('st_cnabench.evaluate.loaders.base').BaseLoader
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows, provenance = [], {}
    for name, meta, path, values, digest in records:
        folder = output / name
        folder.mkdir()
        shutil.copyfile(path, folder / 'run.perf')
        row = loader.extract_computational_efficiency_data(SimpleNamespace(model_name=name, result_dir=folder))
        if not np.isfinite(row['runtime_sec']) or row['runtime_sec'] < 0:
            raise ValueError('Invalid measured runtime')
        row.update(status=meta['status'], eligible_for_comparison=meta['status'] == 'completed',
                   peak_rss_kib=int(values['rss']), memory_gib_unrounded=int(values['rss']) / 1024**2)
        rows.append(row)
        provenance[name] = {'manifest_sha256': digest, 'metadata': meta}
    table = pd.DataFrame(rows)
    table.to_csv(output / 'measurements.tsv', sep='\t', index=False)
    eligible = table[table.eligible_for_comparison]
    if not eligible.empty:
        import matplotlib
        matplotlib.use('Agg')
        plot = importlib.import_module('st_cnabench.evaluate.tasks.computational_efficiency.plot').run_plot
        plot(eligible, output / 'efficiency.png')
    result = {'status': 'completed', 'task': 'computational_efficiency', 'upstream_commit': BENCH_COMMIT,
              'measurements': rows, 'provenance': provenance, 'plot': 'efficiency.png' if not eligible.empty else None,
              'memory_unit': 'GiB (upstream labels GB); exact KiB retained',
              'limitations': ['GNU time maximum RSS is not simultaneous summed memory of all concurrent workers.',
                  'Failure, timeout and missing-output records are retained but excluded from success plots.',
                  'No efficiency ranking across different inputs, hardware or execution scopes.']}
    write_json(output / 'result.json', result)
    return result
