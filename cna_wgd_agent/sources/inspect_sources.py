"""Bounded, read-only retrieval of public source text; never executes downloaded code."""
from pathlib import Path
import concurrent.futures, json, requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache'

def fetch(item):
    name, url = item
    try:
        r = requests.get(url, timeout=40)
        target = CACHE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if r.status_code == 200 and len(r.content) < 15_000_000:
            target.write_bytes(r.content)
        return {'name':name,'url':url,'resolved_url':r.url,'status':r.status_code,'bytes':len(r.content)}
    except Exception as e:
        return {'name':name,'error':type(e).__name__+': '+str(e)[:200]}

if __name__ == '__main__':
    items=[]
    for repo, files in {
        'YangLabHKUST/ST-CNABench':['LICENSE','docs/tutorials/quickstart_demo.md','configs/examples/cscc_demo/data.yaml','src/st_cnabench/model/tools_scripts/copykat/run_copykat.R','src/st_cnabench/evaluate/loaders/copykat.py'],
        'XiDsLab/SpaCNA':['LICENSE','SpaCNA.R','utils_codes/functions.R','readme.md'],
    }.items():
        tree=json.loads((CACHE/(repo.replace('/','_')+'_tree.json')).read_text())
        if 'SpaCNA' in repo:
            files=sorted(set(files+[x['path'] for x in tree['tree'] if x['path'].endswith('.R') and x.get('size',0)<200000]))
        for f in files:
            items.append((repo.replace('/','_')+'/'+f,f'https://raw.githubusercontent.com/{repo}/{tree["sha"]}/{f}'))
    items += [('epmc-docs.html','https://europepmc.org/RestfulWebService'),('spacna-fulltext.xml','https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13346761/fullTextXML')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(fetch,items))
    (CACHE/'retrieval_log.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    for r in results: print(json.dumps(r))
