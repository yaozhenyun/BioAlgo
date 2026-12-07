
"""Server-only UI verification against read-only real artifacts and explicit UI fixtures."""
from pathlib import Path
import asyncio,base64,functools,http.server,json,os,runpy,subprocess,threading,time,urllib.request
import websockets
R=Path(__file__).resolve().parents[1]
partition_run = os.environ.get('BIOALGO_PARTITION_UI_RUN')
E = R/'evidence'/('partition-ui' if partition_run else 'ui')
E.mkdir(exist_ok=True, parents=True)
reader=runpy.run_path(str(R/'src/remote_reader.py'))
live='studio-20261112T023637Z-14cd7556'
saved='studio-20261112T004908Z-3ba8aa79'
launch=json.loads(Path('/opt/bioalgo/reports/promptcache-validation-20261112T004204Z/standard/launch.json').read_text())['invocation']
launch={**launch,'state':'running','can_stop':True,'can_resume':False,'can_reset':False}
control={'capabilities':{'start':True,'stop':True,'resume':True,'reset':True},'invocations':[launch],'defaults':{'max_rounds':5,'route':'dual'}}
calls=[]
fixture="""window.fixtureCalls=[];window.bioalgo={version:'3.0.0',request:async x=>{fixtureCalls.push(x.action);const r=await fetch('/api/read',{method:'POST',body:JSON.stringify(x)});const j=await r.json();if(!j.ok)throw new Error(j.error);return j.result;},control:async x=>{fixtureCalls.push(x.action);const r=await fetch('/api/control',{method:'POST',body:JSON.stringify(x)});const j=await r.json();if(!j.ok)throw new Error(j.error);return j.result;},copy:async()=>true,save:async()=>false,fullscreen:async x=>{window.fixtureFullscreen=x;return x;}};window.fixtureErrors=[];window.addEventListener('error',e=>fixtureErrors.push(e.message));window.addEventListener('unhandledrejection',e=>fixtureErrors.push(String(e.reason)));"""
class Handler(http.server.SimpleHTTPRequestHandler):
 def log_message(self,*a):pass
 def do_GET(self):
  if self.path.split('?')[0]=='/fixture.js':
   raw=fixture.encode();self.send_response(200);self.send_header('Content-Type','application/javascript');self.end_headers();self.wfile.write(raw);return
  if self.path.split('?')[0] in ('/','/index.html'):
   raw=(R/'src/ui/index.html').read_text().replace("connect-src 'none'","connect-src 'self'").replace('<script src="pause-control.js">','<script src="fixture.js"></script><script src="pause-control.js">').encode()
   self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(raw);return
  return super().do_GET()
 def do_POST(self):
  try:
   q=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))));calls.append(q['action'])
   if self.path=='/api/read':result=reader['main'](q)
   elif self.path=='/api/control' and q['action']=='status':result=control
   elif self.path=='/api/control' and q['action']=='model_catalog':result={'profiles':[],'models':[],'default':{'model':'gpt-6.1-sol','secondary_model':'gpt-6.1-terra','api_profile':'openai-relay'}}
   else:raise ValueError('Mutations are forbidden in this test server')
   raw=json.dumps({'ok':True,'result':result},allow_nan=False).encode()
  except Exception as e:raw=json.dumps({'ok':False,'error':str(e)}).encode()
  self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(raw)
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Handler,directory=str(R/'src/ui')))
threading.Thread(target=server.serve_forever,daemon=True).start()
profile=Path.home()/'snap/chromium/common'/('bioalgo-studio3-test-'+str(os.getpid()));profile.mkdir(parents=True,exist_ok=True)
log=(E/('chromium-'+str(os.getpid())+'.log')).open('w')
chrome=subprocess.Popen(['/snap/bin/chromium','--headless','--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--no-first-run','--disable-background-networking','--remote-debugging-port=0','--remote-allow-origins=*','--window-size=1480,1100','--user-data-dir='+str(profile),'about:blank'],stdout=log,stderr=log)
results=[]
async def main():
 for _ in range(200):
  try:
   port=int((profile/'DevToolsActivePort').read_text().splitlines()[0]);break
  except (FileNotFoundError,ValueError):await asyncio.sleep(.1)
 else:raise RuntimeError('Chromium did not start')
 targets=json.load(urllib.request.urlopen('http://127.0.0.1:'+str(port)+'/json'))
 wsurl=next(t['webSocketDebuggerUrl'] for t in targets if t['type']=='page')
 async with websockets.connect(wsurl,max_size=32*1024*1024) as ws:
  seq=0
  async def cdp(method,params={}):
   nonlocal seq;seq+=1;i=seq;await ws.send(json.dumps({'id':i,'method':method,'params':params}))
   while True:
    obj=json.loads(await ws.recv())
    if obj.get('id')==i:
     if 'error'in obj:raise RuntimeError(obj['error'])
     return obj.get('result',{})
  async def js(code):
   v=await cdp('Runtime.evaluate',{'expression':code,'returnByValue':True,'awaitPromise':True,'userGesture':True})
   if v.get('exceptionDetails'):raise RuntimeError(v['exceptionDetails'])
   return v.get('result',{}).get('value')
  async def wait(code,timeout=35):
   start=time.time()
   while time.time()-start<timeout:
    if await js(code):return
    await asyncio.sleep(.15)
   (E/'timeout-debug.json').write_text(json.dumps(await js("({state:__monitorTestState(),errors:fixtureErrors,content:document.querySelector('#content').innerText.slice(0,1800),sources:comparisonItems().map(s=>({id:s.id,wgd:!!s.wgd,cases:s.wgd?.cases?.length,role:s.role})),selected:state.comparatorIds})"),indent=2));await shot('timeout');raise AssertionError('Timed out: '+code)
  async def check(name,code):
   assert await js(code),name;results.append({'name':name,'passed':True});print('PASS',name,flush=True)
  async def shot(name):
   data=await cdp('Page.captureScreenshot',{'format':'png'});(E/(name+'.png')).write_bytes(base64.b64decode(data['data']))
  await cdp('Page.enable');await cdp('Runtime.enable')
  await cdp('Emulation.setDeviceMetricsOverride',{'width':1480,'height':1100,'deviceScaleFactor':1,'mobile':False})
  await cdp('Page.navigate',{'url':f'http://127.0.0.1:{server.server_port}/index.html'})
  await wait('window.__monitorReady && state.data && !state.pending')
  if partition_run:
   group, lane = partition_run.rsplit('-', 1)
   rid = os.environ['BIOALGO_PARTITION_UI_ROUND']
   await js(f"chooseGroup({json.dumps(group)},true,{json.dumps(lane)})")
   await js(f'selectRound({json.dumps(rid)})')
   await wait(f"state.round === {json.dumps(rid)} && state.data?.selected_round === {json.dumps(rid)}")
   await js("setTab('figures')")
   await wait("comparisonItems().some(s=>s.round_id==='round-004') && !!document.querySelector('[data-partition-round=\"round-002\"]')")
   await js("document.querySelector('[data-comparator$=\"round-004\"]').click()")
   await wait("document.querySelector('#content').textContent.includes('No partition maps for round-004')")
   await check('Visualizations page lists only rounds with saved maps',
               "Array.from(document.querySelectorAll('[data-partition-round]')).map(e=>e.dataset.partitionRound).sort().join(',')==='round-001,round-002,round-003'")
   await js("document.querySelector('[data-partition-round=\"round-002\"]').scrollIntoView({block:'center'})")
   await shot('visualizations-entry')
   await js("document.querySelector('[data-partition-round=\"round-002\"]').click()")
   await wait("gallery.type==='subclone_partition' && !!document.querySelector('.viewer-image')?.naturalWidth")
   await check('Real map displayed in full-screen viewer',
               "gallery.open && gallery.items.length>0 && gallery.items.every(i=>i.figure.type==='subclone_partition')")
   await check('Map filter and three panel sources present',
               "document.querySelector('#viewer-type').selectedOptions[0].text==='Subclone partition maps' && ['Ground truth','Candidate','Parent code'].every(t=>document.querySelector('.viewer-explanation').textContent.includes(t))")
   await check('No CopyKAT subclone panel', "!document.querySelector('.viewer-explanation').textContent.includes('CopyKAT')")
   await check('Original image digest verified', "document.querySelector('.viewer-explanation').textContent.includes('SHA-256 verified')")
   await shot('subclone-partition')
   await js('closeGallery()')
   await check('Navigation stayed read only', "!fixtureCalls.some(x=>['start','stop','resume','reset'].includes(x))")
   await check('No renderer errors', 'fixtureErrors.length===0')
   return
  await js(f"chooseGroup('{live}',true,'parent')");await js('pollSibling()')
  await check('Two connected lane diagrams', "document.querySelectorAll('.workflow-card svg').length===2")
  await check('Current release process recognized', "state.data.activity.process_live===true")
  await check('No horizontal overflow', 'document.body.scrollWidth<=document.body.clientWidth+1')
  await shot('live-workflow')
  # Explicit synthetic partial progress checks visual ratios and failure separation.
  await js("window.savedActivity=state.data.activity;state.data.activity={...savedActivity,round_id:'round-001',stage:'round-001-development',jobs:{completed:23,total:60,running:4,failed:1},process_live:true,status:'running'};renderLiveProgress()")
  await check('23 of 60 uses actual successful numerator', "document.querySelector('.workflow-card[data-route=parent] .case-count').textContent==='23 / 60'")
  await check('Progress width equals measured fraction', "Math.abs(parseFloat(document.querySelector('.workflow-card[data-route=parent] .execution-fill').style.width)-23/60*100)<.01")
  await check('Failures are explicit, not counted as success', "document.querySelector('.workflow-card[data-route=parent]').textContent.includes('1 failed')")
  await shot('progress-fixture-23-of-60')
  await js('state.data.activity=savedActivity;renderLiveProgress()')
  await js(f"chooseGroup('{saved}',true,'parent')")
  await wait("state.data?.selected_round==='round-001'")
  await check('Actual round data includes subclone WGD', "state.data.wgd.target_unit==='clone'&&state.data.wgd.metrics.clones_planned===144")
  await js("setTab('figures')")
  await wait("gallery.open && document.querySelector('.viewer-image')?.naturalWidth>0",60)
  await check('Visualizations opens fullscreen viewer', "document.querySelector('#figure-viewer').open&&fixtureFullscreen===true")
  await check('Image fills full viewport', "document.querySelector('#figure-viewer').getBoundingClientRect().width===innerWidth")
  await check('Explanation and original caption available', "document.querySelector('.viewer-explanation').textContent.includes('Recorded explanation')&&document.querySelector('.viewer-explanation').textContent.includes('SHA-256 verified')")
  await shot('full-screen-figure')
  await js("document.querySelector('#viewer-zoom-in').click()")
  print('ZOOMSTATE',await js("JSON.stringify({z:gallery.zoom,style:document.querySelector('.viewer-image')?.style.transform,errors:fixtureErrors,gen:gallery.token,items:gallery.items.length})"),flush=True)
  await check('Zoom changes the image transform', "gallery.zoom>1&&document.querySelector('.viewer-image').style.transform.includes('scale(1.25)')")
  await js("document.querySelector('.viewer-canvas').dispatchEvent(new WheelEvent('wheel',{deltaY:-100,cancelable:true}));")
  await check('Mouse wheel zooms', 'gallery.zoom>1.25')
  await js("resetGallery();document.querySelector('.viewer-canvas').dispatchEvent(new MouseEvent('dblclick',{bubbles:true}))")
  await check('Double click zooms', 'gallery.zoom===2')
  await js("document.querySelector('#viewer-next').click()")
  await wait("gallery.index===1&&document.querySelector('.viewer-image')?.naturalWidth>0")
  await check('Next image resets zoom', 'gallery.zoom===1')
  await js("document.querySelector('#figure-viewer').dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowLeft',bubbles:true}))")
  await wait("gallery.index===0&&document.querySelector('.viewer-image')?.naturalWidth>0")
  await check('Keyboard navigation works', 'gallery.index===0')
  await js("document.querySelector('#viewer-search').value='no-such-figure-xyz';document.querySelector('#viewer-search').dispatchEvent(new Event('input'))")
  await check('Search has explicit empty state', "document.querySelector('.viewer-canvas').textContent.includes('No matching figures')")
  await js("document.querySelector('#viewer-search').value='';document.querySelector('#viewer-search').dispatchEvent(new Event('input'))")
  await wait("document.querySelector('.viewer-image')?.naturalWidth>0")
  await js("closeGallery()")
  await check('Close exits fullscreen without changing run', "!document.querySelector('#figure-viewer').open&&!fixtureFullscreen&&state.group==='"+saved+"'")
  await js("setTab('results');state.table='wgd';renderContent()")
  await wait("!!document.querySelector('.clone-table')")
  await check('WGD renders matched clone evidence', "document.querySelector('#content').textContent.includes('Unmatched')&&document.querySelector('#content').textContent.includes('0 / 144')")
  await shot('subclone-wgd')
  await js("setTab('code')")
  await wait("state.artifactValue?.text?.length>100",35)
  await check('Code/report reader still works', "state.artifactValue.text.length>100")
  await js("setTab('overview')")
  await shot('completed-overview')
  await check('No renderer exceptions', 'fixtureErrors.length===0')
  await check('Navigation does not mutate campaigns', "!fixtureCalls.some(x=>['start','stop','resume','reset'].includes(x))")
  await cdp('Emulation.setDeviceMetricsOverride',{'width':1050,'height':780,'deviceScaleFactor':1,'mobile':False})
  await check('Compact desktop layout fits', 'document.body.scrollWidth<=document.body.clientWidth+1')
  await shot('compact-overview')
  (E/'browser-state.json').write_text(json.dumps(await js('window.__monitorTestState()'),indent=2))
try:
 asyncio.run(main());(E/'results.json').write_text(json.dumps({'passed':len(results),'failed':0,'checks':results,'control':'explicit test fixture; mutations forbidden','scientific_data':'read-only actual runs'},indent=2))
finally:
 server.shutdown();server.server_close();chrome.terminate()
 try:chrome.wait(timeout=10)
 except subprocess.TimeoutExpired:chrome.kill();chrome.wait()
 log.close()
