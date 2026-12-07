from pathlib import Path
import json,base64,time,urllib.request,urllib.error,datetime
O=Path(__file__).resolve().parent;P=O/'vision-continuity.json';assert not P.exists()
auth=json.loads(Path('/opt/bioalgo/runtime/studio/credential-profiles/openai-relay.json').read_text())
F=Path('/opt/bioalgo/external_runs/cna_wgd_agent/studio-20261115T082245Z-7bffa71d-denovo/stages/round-001-figures/attempt-000/figures')
imgs=sorted(F.glob('*.png'))[:6];assert len(imgs)==6
content=[{'type':'input_text','text':'Transport verification only. Do not evaluate these scientific results. Reply exactly OK.'}]+[{'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()} for p in imgs]
payload=json.dumps({'model':'gpt-6-astra','reasoning':{'effort':'low'},'input':[{'role':'user','content':content}],'stream':False}).encode()
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
report={'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'compression':True,'mss':1000,'request_bytes':len(payload),'images':6,'automatic_retries':0,'status':'running','requests':[]}
P.write_text(json.dumps(report,indent=2))
for i in range(3):
 t=time.monotonic();row={'index':i+1}
 try:
  req=urllib.request.Request('http://127.0.0.1:18765/v1/responses',data=payload,headers={'Authorization':'Bearer '+auth['api_key'],'Content-Type':'application/json'})
  with opener.open(req,timeout=120) as res:d=json.load(res)
  text=''.join(c.get('text','') for o in d.get('output',[]) for c in o.get('content',[]) if c.get('type')=='output_text')
  row.update(status=d.get('status'),model=d.get('model'),response_id=d.get('id'),text=text,completion='received',usage=d.get('usage'))
  assert d.get('status')=='completed' and d.get('model')=='gpt-6-astra' and text.strip()=='OK'
 except urllib.error.HTTPError as e:
  row.update(status='failed',http_status=e.code,completion='received')
 except Exception as e:row.update(status='failed',error_type=type(e).__name__,completion='unknown')
 row['elapsed_seconds']=time.monotonic()-t;report['requests'].append(row);P.write_text(json.dumps(report,indent=2));print(json.dumps(row),flush=True)
 if row['status']!='completed':report['status']='failed';break
else:report['status']='passed'
report['finished_at']=datetime.datetime.now(datetime.timezone.utc).isoformat();P.write_text(json.dumps(report,indent=2));print(json.dumps({'status':report['status'],'completed':len(report['requests'])}),flush=True)
