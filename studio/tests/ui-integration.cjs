'use strict';
// Read-only live checks, followed by controlled connection/race fixtures in IPC.
const {app,BrowserWindow,ipcMain,protocol,net}=require('electron');
const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {createBridge}=require('../src/bridge.cjs');
const output=path.resolve(__dirname,'../test-output/ui-independent');
app.setPath('userData',path.join(app.getPath('temp'),'bioalgo-ui-integration-'+process.pid));
protocol.registerSchemesAsPrivileged([{scheme:'bioalgo',privileges:{standard:true,secure:true,supportFetchAPI:true}}]);
const bridge=createBridge(), records=[], snapshots=new Map();
let win,fixture=false,runFailure=false,heldPath=null,releaseArtifact=null,lastArtifact=null,latest=null;
const clone=x=>structuredClone(x),sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const js=code=>win.webContents.executeJavaScript(code);
async function waitFor(code,timeout=45000){const start=Date.now();while(Date.now()-start<timeout){if(await js(code))return;await sleep(100);}throw new Error('Timed out: '+code);}
async function record(name,details={}){const state=await js('window.__monitorTestState()');records.push({name,passed:true,...details,state});console.log('PASS '+name);}
async function capture(name){await sleep(300);await fs.writeFile(path.join(output,name+'.png'),(await win.webContents.capturePage()).toPNG());}
async function tab(name){await js(`document.querySelector('[data-tab="${name}"]').click()`);await waitFor('!window.__monitorBusy');}
async function choose(selector,value){await js(`(()=>{const n=document.querySelector(${JSON.stringify(selector)});n.value=${JSON.stringify(value)};n.dispatchEvent(new Event('change'));})()`);await waitFor('!window.__monitorTestState().pending && !window.__monitorBusy');}
async function input(selector,value){await js(`(()=>{const n=document.querySelector(${JSON.stringify(selector)});n.value=${JSON.stringify(value)};n.dispatchEvent(new Event('input'));})()`);}
async function refresh(){await js('refreshDetail(true)');await waitFor('!window.__monitorBusy');}
app.whenReady().then(async()=>{
  await fs.mkdir(output,{recursive:true});
  protocol.handle('bioalgo',request=>{const u=new URL(request.url);if(u.host!=='app'||!['/index.html','/app.js','/styles.css'].includes(u.pathname))return new Response('Not found',{status:404});return net.fetch(pathToFileURL(path.join(__dirname,'../src/ui',u.pathname.slice(1))).href);});
  ipcMain.handle('monitor:read',async(_event,input)=>{
    if(runFailure&&input.action==='run')throw new Error('Integration test: SSH temporarily unavailable');
    if(input.action==='artifact'&&input.path===heldPath){const response=await bridge.request(input);await new Promise(resolve=>{releaseArtifact=resolve;});return response;}
    if(fixture&&input.action==='run'){
      const cached=latest&&input.round_id===null?latest:snapshots.get(input.run_id+'|'+input.round_id)||snapshots.get(input.run_id+'|null');
      if(cached){const response=clone(cached);response.checked_at=Date.now()/1000;return response;}
    }
    const response=await bridge.request(input);
    if(input.action==='run'){snapshots.set(input.run_id+'|'+input.round_id,clone(response));snapshots.set(input.run_id+'|'+response.selected_round,clone(response));}
    if(input.action==='artifact')lastArtifact=response;
    return response;
  });
  ipcMain.handle('monitor:copy',()=>true);ipcMain.handle('monitor:save',()=>false);
  win=new BrowserWindow({width:1480,height:940,show:false,backgroundColor:'#101113',webPreferences:{preload:path.join(__dirname,'../src/preload.cjs'),contextIsolation:true,nodeIntegration:false,sandbox:true,backgroundThrottling:false,offscreen:true}});
  win.webContents.on('console-message',(_event,level,message)=>{if(level>=2)console.error('renderer: '+message);});
  await win.loadURL('bioalgo://app/index.html');
  try{
    await waitFor('window.__monitorReady');
    await js("chooseGroup('cluster-dual-bin25-20261019-c19',true,'denovo')");
    await waitFor('!window.__monitorTestState().pending');
    assert.equal(await js('document.querySelectorAll(".metric-card").length'),4);
    assert.match(await js('document.querySelector("#run-title").textContent'),/C19/);
    await capture('01-overview-live');await record('live C19 overview has 4 metric cards');
    await tab('results');
    await js("[...document.querySelectorAll('.pill')].find(n=>n.textContent==='模拟 · 有参考').click()");
    assert.equal(await js('window.__monitorTestState().tableRows'),20);
    const firstId=await js('document.querySelector(".metric-table tbody tr td").childNodes[0].textContent');
    await input('[aria-label="筛选结果"]',firstId);
    await js("(()=>{const n=document.querySelector('[aria-label=\"筛选结果\"]');n.focus();n.setSelectionRange(2,5);})()");
    await refresh();
    assert.equal(await js('document.querySelector("[aria-label=筛选结果]").value'),firstId);
    assert.equal(await js('document.activeElement.selectionStart'),2);
    assert.equal(await js('window.__monitorTestState().tableRows'),1);
    await capture('02-simulation-filtered');await record('simulation filter and focus survive explicit refresh');
    await js("[...document.querySelectorAll('.pill')].find(n=>n.textContent==='模拟 · 无参考').click()");
    assert.equal(await js('window.__monitorTestState().tableRows'),20);
    await input('[aria-label="筛选结果"]','nonexistent-case');
    assert.equal(await js('window.__monitorTestState().tableRows'),0);
    await js("[...document.querySelectorAll('.pill')].find(n=>n.textContent==='模拟 · 有参考').click()");
    assert.equal(await js('document.querySelector("[aria-label=筛选结果]").value'),firstId);
    const lastRead=await js('window.__monitorTestState().lastRead');
    await waitFor(`window.__monitorTestState().lastRead!==${JSON.stringify(lastRead)}`,16000);
    assert.equal(await js('document.querySelector("[aria-label=筛选结果]").value'),firstId);
    await record('8-second poll retains independent simulation scope filters');
    await choose('#lane-select','parent');
    await choose('#round-select','round-003');
    assert.equal(await js('window.__monitorTestState().round'),'round-003');
    await refresh();assert.equal(await js('window.__monitorTestState().round'),'round-003');
    await record('parent historical round 003 remains selected');
    await tab('code');
    const oldArtifact=await js('window.__monitorTestState().artifact');
    assert.ok(await js('document.querySelectorAll(".code-line").length')>10);
    await input('#code-search','import');await js('document.querySelector(".code-frame").scrollTop=240');
    await refresh();assert.equal(await js('document.querySelector("#code-search").value'),'import');
    assert.equal(await js('document.querySelector(".code-frame").scrollTop'),240);
    await tab('overview');await tab('code');assert.equal(await js('window.__monitorTestState().artifact'),oldArtifact);
    assert.equal(await js('document.querySelector("#code-search").value'),'import');
    await capture('03-parent-historical-code');await record('code search selection and scroll retained');
    await tab('figures');await input('[aria-label="筛选图表"]','cna');
    await js("document.querySelectorAll('.figure-button')[1].click()");await waitFor('!window.__monitorBusy');
    const oldFigure=await js('window.__monitorTestState().figure');
    await js("[...document.querySelectorAll('.figure-tools button')].find(n=>n.textContent==='放大 / 适应').click()");
    await refresh();assert.equal(await js('document.querySelector("[aria-label=筛选图表]").value'),'cna');
    assert.equal(await js('window.__monitorTestState().figure'),oldFigure);
    assert.equal(await js('document.querySelector(".figure-image-wrap").classList.contains("zoomed")'),true);
    assert.equal(await js('window.__monitorTestState().imageLoaded'),true);
    await capture('04-historical-figure');await record('figure filter selection zoom and decoded image retained');
    fixture=true;
    await tab('results');const beforeFailure=await js('document.querySelector("#content").textContent');
    runFailure=true;await refresh();
    assert.equal(await js('document.querySelector("#content").textContent'),beforeFailure);
    assert.equal(await js('document.querySelector("#error-banner").hidden'),false);
    await capture('05-connection-failure');await record('connection failure retains visible result content');
    runFailure=false;await refresh();assert.equal(await js('document.querySelector("#error-banner").hidden'),true);
    await record('connection recovery clears banner');
    // Make a code read finish after changing tabs; it must not change the new view.
    await tab('code');
    const otherArtifact=await js("[...document.querySelector('[aria-label=\"选择代码或报告\"]').options].find(n=>n.value!==window.__monitorTestState().artifact).value");
    heldPath=otherArtifact;await js(`(()=>{const n=document.querySelector('[aria-label="选择代码或报告"]');n.value=${JSON.stringify(otherArtifact)};n.dispatchEvent(new Event('change'));})()`);
    for(let i=0;i<400&&!releaseArtifact;i++)await sleep(50);assert.ok(releaseArtifact);
    await tab('results');releaseArtifact();heldPath=null;releaseArtifact=null;await sleep(300);
    assert.equal(await js('window.__monitorTestState().tab'),'results');assert.equal(await js('document.querySelectorAll(".code-frame").length'),0);
    await record('late artifact response cannot replace a different tab');
    // New latest round appears while historical browsing is pinned, then following advances.
    const current=await js('window.__monitorTestState()');latest=clone(snapshots.get(current.runId+'|null'));
    const next=clone(latest.rounds.at(-1));next.id='round-999';latest.rounds.push(next);latest.selected_round=next.id;latest.artifacts=[];latest.figures=[];
    await refresh();assert.equal(await js('window.__monitorTestState().round'),'round-003');
    await js("(()=>{const n=document.querySelector('#follow-latest');n.checked=true;n.dispatchEvent(new Event('change'));})()");
    await waitFor('!window.__monitorTestState().pending && window.__monitorTestState().round==="round-999"');
    await record('new round does not disturb history and follow latest advances');
    assert.equal(await js('document.body.scrollWidth>document.body.clientWidth'),false);
    await record('no horizontal page overflow');
    await fs.writeFile(path.join(output,'ui-integration.json'),JSON.stringify({passed:true,checked_at:new Date().toISOString(),records},null,2));
    app.exit(0);
  }catch(error){console.error(error.stack);await capture('failure');await fs.writeFile(path.join(output,'ui-integration.json'),JSON.stringify({passed:false,error:String(error.stack),records},null,2));app.exit(2);}
}).catch(error=>{console.error(error.stack);app.exit(3);});
app.on('before-quit',()=>bridge.close());
