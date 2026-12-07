"""Inspect official P6 download headers and confirmation page without raw data fetch."""
import json, shutil, requests
from pathlib import Path
out=Path(__file__).resolve().parent.parent/'data'/'P6_vis_rep1'
out.mkdir(parents=True,exist_ok=True)
url='https://drive.usercontent.google.com/download?id=1WvsmmnYYDYwAq87ZdIw50NHOyNNwXhEp&export=download&confirm=t'
s=requests.Session()
record={'official_url':url,'disk_free_bytes':shutil.disk_usage(out).free,'budget_bytes':8*1024**3}
try:
    with s.get(url,stream=True,timeout=(15,40),headers={'Range':'bytes=0-65535'}) as r:
        record.update(status_code=r.status_code,resolved_url=r.url,headers=dict(r.headers))
        b=next(r.iter_content(65536),b'')
        (out/'probe.bin').write_bytes(b)
        record['probe_bytes']=len(b)
        record['prefix']=b[:100].decode('ascii',errors='replace')
except Exception as e: record['error']=str(e)
(out/'probe.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps(record,indent=2))
