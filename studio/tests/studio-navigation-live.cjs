'use strict';
// The IPC fixture is explicit: this test cannot contact or control the server.
const {app,BrowserWindow,ipcMain,protocol,net}=require('electron');
const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {createFixture,GROUP,RUN}=require('./studio-fixtures.cjs');
const reader=require('../src/bridge.cjs').createBridge(),controller=require('../src/control-bridge.cjs').createControlBridge();
const fixture={request:x=>reader.request(x),control:x=>controller.request(x)},records=[];
app.on('before-quit',()=>{reader.close();controller.close();});
const output=path.resolve(__dirname,'../test-output/studio-navigation-live');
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

    await js('chooseGroup("cluster-dual-bin25-20261019-c19",true)');await until('!state.pending',45000);
    await js('chooseGroup("cluster-dual-bin25-20261022-c21",true)');await until('!state.pending',45000);
    const result=await js('(()=>{const t=performance.now();chooseGroup("cluster-dual-bin25-20261019-c19",true);return {cached_render_ms:performance.now()-t,run_id:state.data?.run_id,selected:document.querySelector(".run-item.selected").dataset.runId,visible:!!document.querySelector(".hero")};})()');
    assert.equal(result.run_id,'cluster-dual-bin25-20261019-c19-denovo');assert.equal(result.visible,true);assert.ok(result.cached_render_ms<150);
    await until('!state.pending',45000);await capture('cached-history');
    await tab('figures');await until('state.comparisons?.items.length>1&&!state.comparisonLoading',45000);await until('window.__monitorTestState().imageLoaded',45000);
    await js('chooseGroup("cluster-dual-bin25-20261022-c21",true)');await until('!state.pending',45000);
    const comparison=await js('(()=>{const t=performance.now();chooseGroup("cluster-dual-bin25-20261019-c19",true);return {cached_render_ms:performance.now()-t,count:state.comparisons?.items.length,run_id:state.data?.run_id};})()');
    assert.ok(comparison.count>1);assert.ok(comparison.cached_render_ms<150);
    await until('!state.pending&&!window.__monitorBusy',45000);await capture('cached-comparison');
    await fs.writeFile(path.join(output,'live-navigation.json'),JSON.stringify({passed:true,read_only:true,history:result,comparison,checked_at:new Date().toISOString()},null,2));
    console.log(JSON.stringify({passed:true,history:result,comparison}));

    app.exit(0);
  }catch(error){console.error(error.stack);await capture('failure');await fs.writeFile(path.join(output,'ui-integration.json'),JSON.stringify({passed:false,fixture_only:false,server_contacted:true,error:String(error.stack),records,calls:fixture.calls},null,2));app.exit(2);}
}).catch(error=>{console.error(error.stack);app.exit(3);});
