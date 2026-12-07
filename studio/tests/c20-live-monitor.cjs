'use strict';
// Run only after the operator confirms C20 has started. Reads packaged app sources
// and existing server state; never starts a campaign, model call, or analysis.
const {app,BrowserWindow,ipcMain,protocol,net}=require('electron');
const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {spawn}=require('node:child_process');
const {pathToFileURL}=require('node:url');
const rootArg=process.argv.find(x=>x.startsWith('--app-root='));
const appRoot=rootArg?path.resolve(rootArg.slice(11)):path.resolve(__dirname,'../dist/BioAlgo Studio/resources/app');
const outputArg=process.argv.find(x=>x.startsWith('--output-dir='));
const src=path.join(appRoot,'src'),output=outputArg?path.resolve(outputArg.slice(13)):path.resolve(__dirname,'../test-output/c20-packaged-live');
const {createBridge}=require(path.join(src,'bridge.cjs'));
const bridge=createBridge(),records=[],inputLabelObservations=[];
const verifyInputLabels=process.argv.includes('--verify-input-labels');
let win,latestId;
app.setPath('userData',path.join(app.getPath('temp'),'bioalgo-c20-live-'+process.pid));
protocol.registerSchemesAsPrivileged([{scheme:'bioalgo',privileges:{standard:true,secure:true,supportFetchAPI:true}}]);
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const js=code=>win.webContents.executeJavaScript(code);
async function waitFor(code,timeout=45000){const begin=Date.now();while(Date.now()-begin<timeout){if(await js(code))return;await sleep(100);}throw new Error('Timed out: '+code);}
async function capture(name){await sleep(350);await fs.writeFile(path.join(output,name+'.png'),(await win.webContents.capturePage()).toPNG());}
async function tab(name){await js(`document.querySelector('[data-tab="${name}"]').click()`);await waitFor('!window.__monitorBusy');}
async function checkProcesses(data){
  const expected=(data.processes||[]).filter(p=>p.role==='campaign'&&p.runs.includes(data.run_id));
  assert.equal(data.process_live,expected.length>0,'process_live must correspond to this exact lane');
  assert.equal(data.process_live,true,'C20 controller should be live at this check');
  const checks=expected.map(p=>({pid:p.pid,uid:p.uid,start_ticks:p.start_ticks,run_id:data.run_id}));
  const source=`import os,json\nchecks=json.loads(${JSON.stringify(JSON.stringify(checks))})\nresult=[]\nfor expected in checks:\n p='/proc/'+str(expected['pid'])\n try:\n  stat=open(p+'/stat').read().rsplit(')',1)[1].split()\n  args=open(p+'/cmdline','rb').read().decode().split('\\0')\n  module=next((args[i+1] for i,a in enumerate(args[:-1]) if a=='-m'),None)\n  run=args[args.index('--run-id')+1] if '--run-id' in args else None\n  result.append({'pid':expected['pid'],'uid_matches':os.stat(p).st_uid==expected['uid']==os.getuid(),'start_matches':stat[19]==str(expected['start_ticks']),'not_zombie':stat[0] not in ('Z','X','x'),'module_matches':module in ('bioalgo','bioalgo.cli'),'command_run_matches':run==expected['run_id'] and 'run' in args})\n except (OSError,ValueError,IndexError):\n  result.append({'pid':expected['pid'],'unavailable':True})\nprint(json.dumps(result))\n`;
  const verified=await new Promise((resolve,reject)=>{
    const child=spawn('wsl.exe',['-d','Ubuntu','-u','yun','--','ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12','bioalgo-server','bash /opt/bioalgo/runtime/python.sh -B -'],{windowsHide:true,stdio:['pipe','pipe','pipe']});
    let stdout='';const timeout=setTimeout(()=>{child.kill();reject(new Error('Read-only /proc check timed out'));},30000);
    child.stdout.on('data',chunk=>stdout+=chunk);child.stderr.on('data',()=>{});child.on('error',reject);child.on('close',code=>{clearTimeout(timeout);if(code!==0)return reject(new Error('Read-only /proc verification failed'));try{resolve(JSON.parse(stdout));}catch(e){reject(e);}});child.stdin.end(source);
  });
  for(const p of verified){assert.equal(p.unavailable,undefined,'Controller must still exist during independent /proc check');for(const [key,value]of Object.entries(p))if(key!=='pid')assert.equal(value,true,'Live controller verification '+key);}
  return verified;
}
async function checkLane(route){
  await js(`chooseGroup(${JSON.stringify(latestId)},true,${JSON.stringify(route)})`);await waitFor('!window.__monitorTestState().pending && !window.__monitorBusy');
  await tab('overview');
  const data=await js('state.data');const ui=await js('window.__monitorTestState()');
  assert.equal(ui.runId,latestId+'-'+route);assert.equal(ui.error,null);
  assert.equal(data.run_id,ui.runId);assert.equal(ui.round,data.selected_round);
  const processes=await checkProcesses(data);
  const selected=data.rounds.find(r=>r.id===data.selected_round),real=data.main_real||selected?.main_real||{},values=await js('[...document.querySelectorAll(".metric-value")].slice(0,2).map(n=>n.childNodes[0].textContent)');
  const expected=['PCC','Macro_AUC'].map(key=>typeof real.candidate?.[key]==='number'?real.candidate[key].toFixed(3):'—');
  assert.deepEqual(values,expected,'Overview must show this C20 payload or missing-value dashes');
  assert.match(await js('document.querySelector("#run-title").textContent'),/^C20/);
  assert.ok(await js('document.querySelector(".hero.running")!==null'));
  if(verifyInputLabels){
    const expectedLabels={'real-inputs':'真实数据输入初始化','supplemental-real-inputs':'补充真实数据输入初始化'};
    const labels=await js('[...document.querySelectorAll(".timeline-copy")].map(n=>({stage:n.querySelector("small")?.textContent,label:n.querySelector("b")?.textContent}))');
    for(const row of labels)if(expectedLabels[row.stage]){assert.equal(row.label,expectedLabels[row.stage]);inputLabelObservations.push({route,...row});}
  }
  await capture(route+'-overview');
  await tab('results');
  assert.equal(await js('window.__monitorTestState().tableRows'),(data.tables.patients||[]).length);
  if(!(data.tables.patients||[]).length)assert.match(await js('document.querySelector("#content").textContent'),/暂无此类结果/);
  await capture(route+'-results');
  await tab('code');
  const renderedPath=await js('window.__monitorTestState().artifact');
  if(!data.artifacts.length){assert.equal(await js('document.querySelectorAll(".code-line").length'),0);assert.match(await js('document.querySelector("#content").textContent'),/候选产物尚未生成/);}
  else{
    const chosen=data.artifacts.find(a=>a.path===renderedPath);assert.ok(chosen,'Only an artifact from the current C20 detail can be selected');
    const current=await bridge.request({action:'artifact',run_id:data.run_id,path:chosen.path,expected_sha256:chosen.expected_sha256||null});
    let expectedText=current.text||'';if(chosen.path.endsWith('.json')){try{expectedText=JSON.stringify(JSON.parse(expectedText),null,2);}catch{}}
    const rendered=await js('[...document.querySelectorAll(".code-line")].map(n=>n.textContent).join("\\n")');
    assert.equal(rendered,expectedText.split('\n').map(line=>line||' ').join('\n'),'Rendered artifact must be the current C20 artifact');
  }
  await capture(route+'-code');
  await tab('figures');
  if(!data.figures.length){assert.equal(await js('document.querySelectorAll(".figure-image-wrap img").length'),0);assert.match(await js('document.querySelector("#content").textContent'),/尚未生成图表/);}
  else assert.equal(await js('window.__monitorTestState().imageLoaded'),true);
  await capture(route+'-figures');
  const result={name:'packaged C20 '+route,passed:true,run_id:data.run_id,selected_round:data.selected_round,status:data.status,checked_at:data.checked_at,process_live:data.process_live,processes,metric_values:values,patient_rows:(data.tables.patients||[]).length,artifact_count:data.artifacts.length,figure_count:data.figures.length};
  records.push(result);console.log('PASS '+result.name);
}
app.whenReady().then(async()=>{
  await fs.mkdir(output,{recursive:true});
  try{
    const runs=await bridge.request({action:'runs'});latestId=runs.runs[0]?.id;
    assert.match(latestId||'',/^cluster-dual-bin25-\d{8}-c20$/,'C20 must be the latest server batch');
    assert.deepEqual(runs.runs[0].lanes.map(l=>l.route).sort(),['denovo','parent']);
    const hashes={};for(const name of ['app.js','styles.css'])hashes[name]=createHash('sha256').update(await fs.readFile(path.join(src,'ui',name))).digest('hex');
    records.push({name:'packaged resources and latest two-lane batch',passed:true,appRoot,hashes,latestId,lanes:runs.runs[0].lanes});
    protocol.handle('bioalgo',request=>{const u=new URL(request.url);if(u.host!=='app'||!['/index.html','/app.js','/styles.css'].includes(u.pathname))return new Response('Not found',{status:404});return net.fetch(pathToFileURL(path.join(src,'ui',u.pathname.slice(1))).href);});
    ipcMain.handle('monitor:read',(_event,input)=>bridge.request(input));ipcMain.handle('monitor:save',()=>false);ipcMain.handle('monitor:copy',()=>true);
    win=new BrowserWindow({width:1480,height:940,show:false,backgroundColor:'#101113',webPreferences:{preload:path.join(src,'preload.cjs'),contextIsolation:true,nodeIntegration:false,sandbox:true,offscreen:true,backgroundThrottling:false}});
    await win.loadURL('bioalgo://app/index.html');await waitFor('window.__monitorReady && window.__monitorTestState().runId');
    assert.equal(await js('window.__monitorTestState().runId'),latestId+'-denovo','Follow latest initially opens C20');
    // Populate old code/metrics, then prove navigation renders only the new run.
    await js("chooseGroup('cluster-dual-bin25-20261019-c19',true,'denovo')");await tab('code');
    assert.ok(await js('document.querySelectorAll(".code-line").length')>100);
    records.push({name:'old C19 artifact loaded before isolation checks',passed:true,state:await js('window.__monitorTestState()')});
    await checkLane('denovo');await checkLane('parent');
    if(verifyInputLabels){for(const name of ['real-inputs','supplemental-real-inputs'])assert.ok(inputLabelObservations.some(row=>row.stage===name),'Actual renderer must contain '+name);records.push({name:'live renderer input-stage labels',passed:true,observations:inputLabelObservations});}
    await fs.writeFile(path.join(output,'c20-live-monitor.json'),JSON.stringify({passed:true,checked_at:new Date().toISOString(),records},null,2));
    app.exit(0);
  }catch(error){if(win)await capture('failure');await fs.writeFile(path.join(output,'c20-live-monitor.json'),JSON.stringify({passed:false,error:String(error.stack),records},null,2));console.error(error.stack);app.exit(2);}
}).catch(error=>{console.error(error.stack);app.exit(3);});
app.on('before-quit',()=>bridge.close());
