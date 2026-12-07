"""Validate acquired small TAR members and register matched P6 bulk DNA truth."""
import json
from pathlib import Path
from bioalgo.p6_truth import prepare_p6_small_archive, prepare_p6_facets

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    archive = root / 'data/st_cnabench/P6_small_complete_20260924'
    acquisition = prepare_p6_small_archive(root, archive)
    truth = prepare_p6_facets(root, archive, root / 'data/st_cnabench/truth/P6_facets')
    print(json.dumps({'acquisition': {k:v for k,v in acquisition.items() if k not in ('files','excluded')}, 'truth':truth}, indent=2), flush=True)
