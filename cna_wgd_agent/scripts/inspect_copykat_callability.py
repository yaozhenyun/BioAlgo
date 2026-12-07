"""Inspect prediction availability only; never loads DNA truth."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
run = Path(sys.argv[1])
mapping = pd.read_csv(run/'input/gene_mapping.tsv',sep='\t')
raw = pd.read_csv(run/'output/profile_native.tsv',sep='\t')
spot_mask = np.isin((run/'input/spots.txt').read_text().splitlines(),(run/'output/called_nonreference_spots.txt').read_text().splitlines())
gene_mask = mapping.ensembl_gene_id.isin(raw.ensembl_gene_id).to_numpy()
joint = None
results = {}
for method,stage in [('Bioalgo-a7','round-003-real'),('Pooled-v4-1','baseline-real')]:
    receipt = json.loads((root/'runs/autonomous-qualified-20260924-a7/stages'/stage/'complete.json').read_text())
    pm = Path(receipt['result']['prediction'])
    metadata = json.loads(pm.read_text())
    with np.load(pm.parent/metadata['arrays_file'],allow_pickle=False) as arr:
        calls = arr['callable_mask'][spot_mask][:,gene_mask]
    joint = calls if joint is None else joint & calls
    results[method] = {'selected_shape':list(calls.shape),'all_called_genes':int(calls.all(axis=0).sum()),'all_called_spots':int(calls.all(axis=1).sum()),'call_fraction':float(calls.mean()),'per_gene_min':int(calls.sum(axis=0).min())}
results['joint'] = {'all_called_genes':int(joint.all(axis=0).sum()),'all_called_spots':int(joint.all(axis=1).sum()),'call_fraction':float(joint.mean()),'per_gene_min':int(joint.sum(axis=0).min())}
with (run/'callability-inspection.json').open('x') as output:
    json.dump(results,output,indent=2)
print(json.dumps(results))
