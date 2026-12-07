'use strict';
// Live catalog reads only; no start/stop/reset or model generation is permitted.
const {app,BrowserWindow,ipcMain,protocol,net}=require('electron');
const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {createControlBridge}=require('../src/control-bridge.cjs');
const {createFixture}=require('./studio-fixtures.cjs');
const fixture=createFixture(),bridge=createControlBridge(),calls=[];
app.setPath('userData',path.join(app.getPath('temp'),'bioalgo-model-live-'+process.pid));
protocol.registerSchemesAsPrivileged([{scheme:'bioalgo',privileges:{standard:true,secure:true,supportFetchAPI:true}}]);
app.whenReady().then(async()=>{
 const out=path.resolve(__dirname,'../test-output/model-selection-live');await fs.mkdir(out,{recursive:true});
 protocol.handle('bioalgo',req=>net.fetch(pathToFileURL(path.join(__dirname,'../src/ui',new URL(req.url).pathname.slice(1))).href));
 ipcMain.handle('monitor:read',(_e,input)=>fixture.request(input));
 ipcMain.handle('studio:control',(_e,input)=>{assert(['status','model_catalog'].includes(input.action));calls.push(input);return bridge.request(input);});
 const win=new BrowserWindow({width:1480,height:1000,show:false,webPreferences:{preload:path.join(__dirname,'../src/preload.cjs'),contextIsolation:true,nodeIntegration:false,sandbox:true,offscreen:true,backgroundThrottling:false}});
 const js=c=>win.webContents.executeJavaScript(c);
 const until=async c=>{for(let i=0;i<180;i++){if(await js(c))return;await new Promise(r=>setTimeout(r,250));}throw Error('Timed out: '+c);};
 try{
  await win.loadURL('bioalgo://app/index.html');await until('window.__monitorReady && !document.querySelector("#new-invocation").disabled');
  await js('document.querySelector("#new-invocation").click()');
  await until('document.querySelector("#start-model").options.length>2');
  const first=await js('({api:document.querySelector("#start-api-profile").value,models:document.querySelector("#start-model").options.length-1})');
  await fs.writeFile(path.join(out,'openai-relay.png'),(await win.webContents.capturePage()).toPNG());
  await js('document.querySelector("#start-api-profile").value="tsinghua";document.querySelector("#start-api-profile").dispatchEvent(new Event("change"))');
  await until('document.querySelector("#start-model").options.length>2 && document.querySelector("#start-model").value==="glm-5.3"');
  const second=await js('({api:document.querySelector("#start-api-profile").value,models:document.querySelector("#start-model").options.length-1})');
  await fs.writeFile(path.join(out,'tsinghua.png'),(await win.webContents.capturePage()).toPNG());
  await fs.writeFile(path.join(out,'result.json'),JSON.stringify({passed:true,checked_at:new Date().toISOString(),first,second,calls},null,2));
  console.log(JSON.stringify({passed:true,first,second}));bridge.close();app.exit(0);
 }catch(e){console.error(e.stack);bridge.close();app.exit(1);}
});
