"""Record the scoring code and matched-domain rules before reading DNA scores."""
import json
from pathlib import Path
import sys
import hashlib

root = Path(__file__).resolve().parents[1]
run = Path(sys.argv[1]).resolve()
assert not any(run.glob('comparison*/metrics_long_format.tsv'))
assert not any(run.glob('comparison*/result.json'))
filename = sys.argv[2] if len(sys.argv)>2 else 'scoring-plan.json'
assert Path(filename).name==filename
plan = {
    'status':'frozen_before_DNA_scoring',
    'scoring_script_sha256':hashlib.sha256((root/'scripts/score_copykat_p6.py').read_bytes()).hexdigest(),
    'population':'Same CopyKAT-retained non-reference spots AND genes for CopyKAT, Bioalgo-a7 and Pooled-v4-1',
    'selection':'Official supplied-reference gene intermediate, chosen before inference',
    'primary_metrics':['PCC','Gain_AUC','Loss_AUC'],
    'coverage':'Retained eligible spots, genes and 100kb bins relative to original P6 input',
    'tuned_using_DNA':False,
}
if filename!='scoring-plan.json':
    plan['previous_plan_sha256']=hashlib.sha256((run/'scoring-plan.json').read_bytes()).hexdigest()
    plan['implementation_fix']='Validate callability only on preselected shared genes, not discarded genes. Original selected population and metrics unchanged. Prior attempt stopped before DNA mapping/scoring.'
with (run/filename).open('x') as output:
    json.dump(plan,output,indent=2)
print(json.dumps(plan))
