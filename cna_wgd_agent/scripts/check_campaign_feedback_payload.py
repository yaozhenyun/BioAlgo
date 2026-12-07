"""Exercise real archived feedback through every model-facing encoding path."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bioalgo.campaign_feedback import encode_feedback,decision_summary,parent_decision_summary
from bioalgo.util import read_json,write_json,sha256

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Fresh output required')
    checks=[]
    for file in sorted((args.campaign/'archive').glob('*.json')):
        record=read_json(file); summary=record['summary']
        preview=parent_decision_summary(summary)
        full=encode_feedback(summary,120000)
        decoded=json.loads(full)
        for seed,gate in summary.get('per_seed',{}).items():
            assert decoded['per_seed'][seed]==gate
            assert json.loads(preview)['per_seed'][seed]['checks']==gate['checks']
        checks.append({'file':str(file),'sha256':sha256(file),'parent_preview_chars':len(preview),'full_parent_chars':len(full)})
    feedback=args.campaign/'seed/feedback.json'
    content=read_json(feedback)
    prompt=decision_summary(content); full=encode_feedback(content,120000)
    assert json.loads(full)['development_by_seed']==content['development_by_seed']
    if not checks: raise ValueError('No real archive records exercised')
    result={'status':'passed','archives':checks,'decision_preview_chars':len(prompt),
            'full_feedback_chars':len(full),'model_requests':0,'feedback_sha256':sha256(feedback)}
    write_json(args.output,result)
    print(json.dumps(result))
