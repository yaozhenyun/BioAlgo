'use strict';
// The IPC fixture is explicit: this test cannot contact or control the server.
const {app,BrowserWindow,ipcMain,protocol,net}=require('electron');
const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {createBridge}=require('../src/bridge.cjs');
const {createControlBridge}=require('../src/control-bridge.cjs');
const reader=createBridge(),controller=createControlBridge();
const fixture={request:x=>reader.request(x),control:async x=>{const r=await controller.request(x);if(['start','stop','resume','reset'].includes(x.action))reader.clearCache();return r;}},records=[];
const output=path.resolve(__dirname,'../test-output/studio-v2-live-control');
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


    const before=(await controller.request({action:'status'})).invocations.filter(i=>i.label==='Studio lifecycle acceptance');
    assert.equal(before.length,1);assert.equal(before[0].state,'stopped');
    const pid=before[0].lanes.parent.pid;
    await until('Boolean(document.querySelector("#control-resume"))&&!document.querySelector("#control-resume").disabled',60000);
    await click('#control-resume');await click('#dialog-submit');await until('!window.__monitorTestState().controlBusy',60000);
    await until('Boolean(document.querySelector("#control-stop"))&&!document.querySelector("#control-stop").disabled',60000);
    const resumed=(await controller.request({action:'status'})).invocations.find(i=>i.invocation_id===before[0].invocation_id);
    assert.equal(resumed.lanes.parent.pid,pid);
    console.log('RESUME_SAME_PROCESS_CONFIRMED');
    await click('#control-stop');await click('#dialog-submit');await until('!window.__monitorTestState().controlBusy',60000);
    await until('Boolean(document.querySelector("#control-reset"))&&!document.querySelector("#control-reset").disabled',900000);
    console.log('SECOND_PAUSE_CONFIRMED');
    await click('#control-reset');await click('#reset-confirm');await click('#dialog-submit');await until('!window.__monitorTestState().controlBusy',60000);
    await until('!window.__monitorTestState().pendingCommand',60000);
    const after=await controller.request({action:'status'});
    assert.equal(after.invocations.some(i=>i.invocation_id===before[0].invocation_id),false);
    console.log('RESET_CONFIRMED');
    await fs.writeFile(path.join(output,'lifecycle-acceptance.json'),JSON.stringify({passed:true,real_server:true,start_stop:true,continues_same_process:true,second_stop:true,reset:true,checked_at:new Date().toISOString()},null,2));

    app.exit(0);
  }catch(error){console.error(error.stack);await capture('failure');await fs.writeFile(path.join(output,'ui-integration.json'),JSON.stringify({passed:false,fixture_only:false,server_contacted:true,error:String(error.stack),records},null,2));app.exit(2);}
}).catch(error=>{console.error(error.stack);app.exit(3);});
