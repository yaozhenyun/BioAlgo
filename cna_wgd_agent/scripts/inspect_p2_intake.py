"""Read-only inspection of the acquired three P2 ST sections."""
import gzip
import json
from pathlib import Path
import pandas as pd

root = Path('/mnt/c/cSCC_five_patients_20261003')
receipt = json.loads((root/'spatial-acquisition.json').read_text(encoding='utf-8-sig'))
for rep in (1, 2, 3):
    gsm = f'GSM{4284315+rep}'
    directory = root/'spatial_RNA/P2'/gsm
    counts = pd.read_csv(directory/f'{gsm}_P2_ST_rep{rep}_stdata.tsv.gz', sep='\t', index_col=0)
    spots = pd.read_csv(directory/f'{gsm}_spot_data-selection-P2_ST_rep{rep}.tsv.gz', sep='\t')
    print(json.dumps({'section': f'P2_ST_rep{rep}', 'shape': list(counts.shape),
        'row_names': list(counts.index[:6]), 'column_names': list(counts.columns[:10]),
        'counts_min': float(counts.to_numpy().min()), 'counts_max': float(counts.to_numpy().max()),
        'counts_integer': bool((counts.to_numpy() % 1 == 0).all()),
        'total_counts': float(counts.to_numpy().sum()),
        'spots_shape': list(spots.shape), 'spots_columns': list(spots.columns),
        'spots_preview': spots.head(3).to_dict('records'),
        'source_receipts': [r for r in receipt if r['geo'] == gsm]}, ensure_ascii=False), flush=True)
