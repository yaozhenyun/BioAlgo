'use strict';
// The IPC fixture is explicit: this test cannot contact or control the server.
const {app,BrowserWindow,ipcMain,protocol,net}=require('electron');
const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {createFixture,GROUP,RUN}=require('./studio-fixtures.cjs');
const fixture=createFixture(),records=[];
const output=path.resolve(__dirname,'../test-output/studio-v2-fixture');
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
    assert.equal(fixture.calls.filter(x=>x.channel==='control'&&['start','stop','resume','reset'].includes(x.action)).length,0);
    await record('opening Studio makes no lifecycle mutation');await capture('01-overview');
    assert.equal(await js('Boolean(document.querySelector("#new-invocation"))'),true);
    await click('#new-invocation');
    await until('document.querySelector("#control-dialog").open');
    assert.equal(await js('Number(document.querySelector("#start-rounds").value)'),5);
    assert.match(await js('document.querySelector("#control-dialog").textContent'),/停止|结束/);
    await until('document.querySelector("#start-model").value === "gpt-6-astra"');
    await js('document.querySelector("#start-api-profile").value="tsinghua";document.querySelector("#start-api-profile").dispatchEvent(new Event("change"))');
    await until('document.querySelector("#start-model").value === "glm-5.3"');
    assert.equal(await js('[...document.querySelector("#start-model").options].some(o=>o.value==="gpt-6-astra")'),false);
    await js('document.querySelector("#start-model").value="__custom__";document.querySelector("#start-model").dispatchEvent(new Event("change"))');
    assert.equal(await js('document.querySelector("#dialog-submit").disabled'),true);
    await js('document.querySelector("#start-model-custom").value="custom-model-2";document.querySelector("#start-model-custom").dispatchEvent(new Event("input"))');
    assert.equal(await js('document.querySelector("#dialog-submit").disabled'),false);
    await record('API switch replaces model list; manual model requires a valid ID');
    await capture('02-start-dialog');await click('#dialog-cancel');
    assert.equal(fixture.calls.filter(x=>x.action==='start').length,0);
    await record('start dialog defaults to a bounded five-round batch; cancel does not launch');
    await tab('results');await capture('03-results');

    await tab('figures');await until('window.__monitorTestState().imageLoaded');await capture('04-figures');
    const currentImage=await js('document.querySelector(".figure-image-wrap img").src');
    await click('[data-comparator="seed"]');await until('window.__monitorTestState().imageLoaded');
    assert.notEqual(await js('document.querySelector(".figure-image-wrap img").src'),currentImage);
    assert.match(await js('document.querySelector(".figure-image-wrap img").alt'),/父算法/);
    await record('selecting initial parent loads its corresponding image');
    await click('[data-comparator="copykat"]');await until('window.__monitorTestState().imageLoaded');
    assert.match(await js('document.querySelector(".shared-panel-note").textContent'),/组合图/);
    await click('[data-figure-key="real|P6|with_he|spatial"]');
    assert.match(await js('document.querySelector(".figure-card").textContent'),/没有对应图像/);
    assert.equal(await js('Boolean(document.querySelector(".figure-image-wrap img"))'),false);
    await record('CopyKAT shared panels are labeled; missing counterpart never substitutes another image');
    await click('[data-comparator="round-003"]');await click('#comparison-split');await click('[data-comparator="seed"]');
    await until('document.querySelectorAll(".figure-image-wrap img").length===2');
    assert.equal(await js('document.querySelectorAll(".figure-card").length'),2);
    await capture('04b-comparison');await record('side-by-side shows chosen candidates for the same semantic image');

    assert.equal(await js('document.body.scrollWidth>document.body.clientWidth'),false);
    await record('visualization decodes fixture image with no horizontal page overflow');
    win.setSize(1040,780);await sleep(200);await capture('05-compact');
    assert.equal(await js('document.body.scrollWidth>document.body.clientWidth'),false);
    await record('compact window has no horizontal page overflow');win.setSize(1480,940);
    await tab('code');await capture('06-code');
    assert.ok((await js('window.__monitorTestState().codeChars'))>50);await record('code remains available alongside control and comparison workspace');
    await tab('overview');await refreshControl();
    await click('#control-stop');await until('document.querySelector("#control-dialog").open');await click('#dialog-submit');await sleep(200);
    assert.equal(fixture.calls.filter(x=>x.action==='stop').length,1);await record('stop sends exactly one identified command');

    await refreshControl();await capture('07-stopped');
    await click('#control-resume');await click('#dialog-submit');await until('!window.__monitorTestState().controlBusy');
    fixture.setUnknown();
    await click('#control-stop');await click('#dialog-submit');await until('!window.__monitorTestState().controlBusy');
    // Automatic reconciliation may already resolve a first unknown response. Force one to remain through reload.
    fixture.setState('running');await refreshControl();
    await js('state.commandQueryAt=Date.now()');fixture.setUnknown();
    await click('#control-stop');await click('#dialog-submit');await until('!!window.__monitorTestState().pendingCommand');
    const unresolved=await js('window.__monitorTestState().pendingCommand.request_id');
    assert.equal(await js('document.querySelector("#new-invocation").disabled'),true);
    await win.reload();await until('window.__monitorReady');await sleep(200);
    await until('!window.__monitorTestState().pendingCommand');
    assert.ok(fixture.calls.some(x=>x.action==='command_status'&&x.request_id===unresolved));
    await record('lost reply survives reload and reconciles by the same request without replay');
    await refreshControl();fixture.setReject();
    const oldRun=await js('window.__monitorTestState().runId');
    await click('#control-reset');await click('#reset-confirm');await click('#dialog-submit');await until('!window.__monitorTestState().controlBusy');
    assert.equal(await js('window.__monitorTestState().runId'),oldRun);
    assert.match(await js('document.querySelector("#toast").textContent'),/refused/);
    await record('rejected reset preserves visible results and local selection');
    fixture.setReaderOffline(true);await js('refresh()');
    assert.match(await js('document.querySelector("#error-banner").textContent'),/快照/);
    fixture.setReaderOffline(false);await js('refresh()');
    await click('#control-reset');await click('#reset-confirm');await click('#dialog-submit');await until('!window.__monitorTestState().controlBusy');
    await until('window.__monitorTestState().runId===null');
    assert.equal(await js('JSON.parse(localStorage.getItem("bioalgo-studio-ui-v2")).choices.length'),0);
    assert.equal(await js('localStorage.getItem("bioalgo-studio-pending-command-v2")'),null);
    await record('confirmed reset removes invocation results, choices and pending request from desktop state');

    await click('#new-invocation');await until('document.querySelector("#start-model").value === "gpt-6-astra"');
    await js('document.querySelector("#start-model").value="test-model-b";document.querySelector("#start-model").dispatchEvent(new Event("change"))');
    await click('#dialog-submit');await until('!window.__monitorTestState().controlBusy');
    const sent=fixture.calls.filter(x=>x.action==='start');assert.equal(sent.length,1);assert.equal(sent[0].options.api_profile,'openai-relay');assert.equal(sent[0].options.model,'test-model-b');
    await record('start transports selected API and model exactly once');
    await fs.writeFile(path.join(output,'ui-integration.json'),JSON.stringify({passed:true,fixture_only:true,server_contacted:false,checked_at:new Date().toISOString(),records,calls:fixture.calls},null,2));
    app.exit(0);
  }catch(error){console.error(error.stack);await capture('failure');await fs.writeFile(path.join(output,'ui-integration.json'),JSON.stringify({passed:false,fixture_only:true,server_contacted:false,error:String(error.stack),records,calls:fixture.calls},null,2));app.exit(2);}
}).catch(error=>{console.error(error.stack);app.exit(3);});
