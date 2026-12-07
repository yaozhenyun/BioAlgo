"""Isolated observation-only replay of one archived CLI with three entry screens."""
import contextlib
import inspect
import io
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, '/work')
import candidate

source = inspect.getsource(candidate.proposal_observations)
original = 'return z, witness, (~cal.used) & (u > threshold)'
assert source.count(original) == 1
with np.load('/work/input.npz', allow_pickle=False) as f:
    measured = np.where(f['count_mask'], f['counts'], 0).sum(axis=1) > 0
    broad = measured & ~f['reference_mask'].astype(bool)
for arm in ('original', 'half_threshold', 'broad'):
    expression = {'original': original,
                  'half_threshold': 'return z, witness, (~cal.used) & (u > 0.5 * threshold)',
                  'broad': 'return z, witness, broad.copy()'}[arm]
    scope = dict(candidate.__dict__, broad=broad)
    exec(compile(source.replace(original, expression), '<entry-screen>', 'exec'), scope)
    candidate.proposal_observations = scope['proposal_observations']
    prediction = '/tmp/replay.npz'
    sys.argv = ['candidate.py', '--input', '/work/input.npz', '--output', prediction]
    trace = io.StringIO()
    with contextlib.redirect_stdout(trace):
        candidate.main()
    stages = {}
    for line in trace.getvalue().splitlines():
        if line.startswith('[bioalgo-partition] '):
            record = json.loads(line.split(' ', 1)[1])
            stage = record['stage']
            assert stage not in stages
            stages[stage] = record['labels']
    assert set(stages) == {'screen', 'proposed', 'confirmed'}
    with np.load(prediction, allow_pickle=False) as f:
        stages['final'] = f['clone_labels'].tolist()
    print(json.dumps({'arm': arm, 'stages': stages}))
