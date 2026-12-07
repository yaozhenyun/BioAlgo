'use strict';
// The IPC fixture is explicit: this test cannot contact or control the server.
const {app,BrowserWindow,ipcMain,protocol,net}=require('electron');
const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {createFixture,GROUP,RUN}=require('./studio-fixtures.cjs');
const fixture=createFixture(),records=[];

const baseRead=fixture.request,held=new Map(),counts=new Map();
let offlineRun=null;
const groups=['nav-a','nav-b','nav-c','nav-d','nav-e','nav-f'];
fixture.request=async input=>{
  if(input.action==='runs')return {runs:groups.map((id,i)=>({id,updated:100-i,status:'completed',lanes:[{id:id+'-denovo',route:'denovo',status:'completed'}]}))};
  if(input.action==='run'){
    counts.set(input.run_id,(counts.get(input.run_id)||0)+1);
    const wait=held.get(input.run_id);if(wait)await wait.promise;
    if(input.run_id===offlineRun)throw Error('fixture network unavailable');
    return {...fixture.detail(input.round_id||'round-003'),run_id:input.run_id,process_live:false,checked_at:new Date().toISOString()};
  }
  return baseRead(input);
};
function hold(id){let release;const promise=new Promise(resolve=>{release=resolve;});held.set(id,{promise,release});}
function release(id){const entry=held.get(id);held.delete(id);entry?.release();}

const output=path.resolve(__dirname,'../test-output/studio-navigation');
app.setPath('userData',path.join(app.getPath('temp'),'bioalgo-studio-v2-test-'+process.pid));
protocol.registerSchemesAsPrivileged([{scheme:'bioalgo',privileges:{standard:true,secure:true,supportFetchAPI:true}}]);
let win;
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const js=code=>win.webContents.executeJavaScript(code);
async function until(code,ms=8000){const start=Date.now();while(Date.now()-start<ms){if(await js(code))return;await sleep(50);}throw new Error('Timed out: '+code);}
async function click(selector){await js(`document.querySelector(${JSON.stringify(selector)}).click()`);await sleep(120);}
async function record(name){records.push({name,passed:true,state:await js('window.__monitorTestState()')});console.log('PASS '+name);}
async function capture(name){await sleep(120);await fs.writeFile(path.join(output,name+'.png'),(await win.webContents.capturePage()).toPNG());}
async function tab(name){await click(`[data-tab="${name}"]`);await until('!window.__monitorBusy');}
async function refreshControl(){await js('typeof refreshControl === "function" ? refreshControl() : undefined');await sleep(150);}
app.whenReady().then(async()=>{
  await fs.mkdir(output,{recursive:true});
  protocol.handle('bioalgo',request=>{const u=new URL(request.url);if(u.host!=='app'||!['/index.html','/app.js','/styles.css'].includes(u.pathname))return new Response('Not found',{status:404});return net.fetch(pathToFileURL(path.join(__dirname,'../src/ui',u.pathname.slice(1))).href);});
  ipcMain.handle('monitor:read',(_event,input)=>fixture.request(input));
  ipcMain.handle('studio:control',(_event,input)=>fixture.control(input));
  ipcMain.handle('monitor:copy',()=>true);ipcMain.handle('monitor:save',()=>false);
  win=new BrowserWindow({width:1480,height:940,show:false,backgroundColor:'#101113',webPreferences:{preload:path.join(__dirname,'../src/preload.cjs'),contextIsolation:true,nodeIntegration:false,sandbox:true,backgroundThrottling:false,offscreen:true}});
  win.webContents.on('console-message',(_event,level,message)=>{if(level>=2)console.error('renderer: '+message);});
  try{
    await win.loadURL('bioalgo://app/index.html');
    await until('window.__monitorReady');await until('!window.__monitorBusy');
    await sleep(200);

    await js('clearTimeout(state.prefetchTimer)');
    hold('nav-e-denovo');
    const cold=await js('(()=>{const t=performance.now();chooseGroup("nav-e",true);return {ms:performance.now()-t,run:state.runId,data:state.data,selected:document.querySelector(".run-item.selected").dataset.runId,title:document.querySelector("#run-title").textContent};})()');
    assert.equal(cold.run,'nav-e-denovo');assert.equal(cold.data,null);assert.equal(cold.selected,'nav-e');assert.ok(cold.ms<150);
    await record('cold navigation immediately selects target and clears prior results');
    release('nav-e-denovo');await until('!window.__monitorTestState().pending');
    await js('chooseGroup("nav-c",true)');await until('!window.__monitorTestState().pending');
    hold('nav-e-denovo');
    const warm=await js('(()=>{const t=performance.now();chooseGroup("nav-e",true);return {ms:performance.now()-t,run:state.data?.run_id,hasContent:!!document.querySelector(".hero"),pending:!!state.pending};})()');
    assert.equal(warm.run,'nav-e-denovo');assert.equal(warm.hasContent,true);assert.equal(warm.pending,true);assert.ok(warm.ms<150);
    await record('visited run renders immediately while network validation remains held');
    release('nav-e-denovo');await until('!window.__monitorTestState().pending');
    hold('nav-b-denovo');hold('nav-d-denovo');
    await js('chooseGroup("nav-b",true);chooseGroup("nav-d",true);void 0');
    release('nav-d-denovo');await until('state.data?.run_id==="nav-d-denovo"&&!state.pending');
    release('nav-b-denovo');await sleep(200);
    assert.equal(await js('state.data.run_id'),'nav-d-denovo');
    await record('late response cannot replace the most recently selected run');
    hold('nav-f-denovo');await js('chooseGroup("nav-f",true);void 0');
    const before=counts.get('nav-f-denovo');
    await js('refreshDetail({background:true})');assert.equal(counts.get('nav-f-denovo'),before);
    await record('background polling does not supersede a pending foreground navigation');
    await js('clearInvocationView()');release('nav-f-denovo');await sleep(150);
    assert.equal(await js('state.detailCache.size'),0);assert.equal(await js('state.data'),null);
    await record('reset prevents an in-flight read from restoring cleared cache or results');
    await js('chooseGroup("nav-a",true)');await until('!state.pending');
    await js('chooseGroup("nav-c",true)');await until('!state.pending');
    offlineRun='nav-a-denovo';await js('chooseGroup("nav-a",true)');await until('!state.pending');
    assert.equal(await js('state.data.run_id'),'nav-a-denovo');assert.match(await js('state.error'),/unavailable/);
    await record('offline revisit keeps only the target snapshot and marks it stale');
    await fs.writeFile(path.join(output,'navigation-performance.json'),JSON.stringify({passed:true,cold_selection_ms:cold.ms,cached_render_ms:warm.ms,records},null,2));

    app.exit(0);
  }catch(error){console.error(error.stack);await capture('failure');await fs.writeFile(path.join(output,'ui-integration.json'),JSON.stringify({passed:false,fixture_only:true,server_contacted:false,error:String(error.stack),records,calls:fixture.calls},null,2));app.exit(2);}
}).catch(error=>{console.error(error.stack);app.exit(3);});
