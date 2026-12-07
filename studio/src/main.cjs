'use strict';
const { app, BrowserWindow, ipcMain, protocol, net, session, dialog, clipboard } = require('electron');
const path = require('node:path');
const fs = require('node:fs/promises');
const { pathToFileURL } = require('node:url');
const { createBridge, validateRequest } = require('./bridge.cjs');
const { createControlBridge } = require('./control-bridge.cjs');
protocol.registerSchemesAsPrivileged([{ scheme: 'bioalgo', privileges: { standard: true, secure: true, supportFetchAPI: true } }]);
const ui = path.join(__dirname, 'ui');
const bridge = createBridge();
const control = createControlBridge();
let win;
const smoke = process.argv.includes('--smoke-ui');
if (smoke) app.setPath('userData', path.join(app.getPath('temp'), 'bioalgo-studio-smoke-' + process.pid));
if (!app.requestSingleInstanceLock() && !smoke) app.quit();
app.on('second-instance', () => { if (win) { if (win.isMinimized()) win.restore(); win.focus(); } });
function trusted(event) {
  if (!win || event.sender !== win.webContents || event.senderFrame !== win.webContents.mainFrame || event.senderFrame.url !== 'bioalgo://app/index.html') throw new Error('Untrusted viewer request');
}
app.whenReady().then(async () => {
  protocol.handle('bioalgo', request => {
    const url = new URL(request.url);
    const allow = new Set(['/index.html', '/styles.css', '/app.js', '/pause-control.js', '/studio.js']);
    if (url.host !== 'app' || !allow.has(url.pathname)) return new Response('Not found', { status: 404 });
    return net.fetch(pathToFileURL(path.join(ui, url.pathname.slice(1))).href);
  });
  session.defaultSession.setPermissionRequestHandler((_wc, _permission, callback) => callback(false));
  session.defaultSession.setPermissionCheckHandler(() => false);
  ipcMain.handle('studio:fullscreen', (event, enabled) => { trusted(event); if(typeof enabled !== 'boolean')throw new Error('Invalid fullscreen state'); win.setFullScreen(enabled); return win.isFullScreen(); });
  ipcMain.handle('monitor:read', async (event, input) => { trusted(event); return bridge.request(input); });
  ipcMain.handle('studio:control', async (event, input) => {
    trusted(event);
    const result = await control.request(input);
    if (['start', 'stop', 'resume', 'reset'].includes(input?.action) || result.reset_complete || result.result?.reset_complete) bridge.clearCache();
    return result;
  });
  ipcMain.handle('monitor:copy', (event, text) => { trusted(event); if (typeof text !== 'string' || text.length > 2e6) throw new Error('Invalid text'); clipboard.writeText(text); return true; });
  ipcMain.handle('monitor:save', async (event, input) => {
    trusted(event); validateRequest(input);
    if (input.action !== 'artifact') throw new Error('Choose an artifact to save');
    const value = await bridge.request(input);
    const chosen = await dialog.showSaveDialog(win, { defaultPath: path.basename(value.path) });
    if (chosen.canceled || !chosen.filePath) return false;
    await fs.writeFile(chosen.filePath, value.data ? Buffer.from(value.data, 'base64') : value.text, value.data ? undefined : 'utf8');
    return true;
  });
  win = new BrowserWindow({ width: 1480, height: 940, minWidth: 1000, minHeight: 680,
    title: 'BioAlgo Studio', icon: path.join(__dirname, 'assets', 'icon.png'), backgroundColor: '#f5f5f7', autoHideMenuBar: true, show: !smoke,
    webPreferences: { preload: path.join(__dirname, 'preload.cjs'), contextIsolation: true, nodeIntegration: false, sandbox: true, webSecurity: true, offscreen: smoke, backgroundThrottling: !smoke } });
  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  win.webContents.on('will-navigate', (event, url) => { if (url !== 'bioalgo://app/index.html') event.preventDefault(); });
  win.setMenu(null);
  await win.loadURL('bioalgo://app/index.html');
  if (smoke) {
    const smokeOutput = process.argv.find(value => value.startsWith('--smoke-output='));
    const output = smokeOutput ? path.resolve(smokeOutput.slice('--smoke-output='.length)) : path.resolve(__dirname, '../test-output');
    await fs.mkdir(output, { recursive: true });
    const results = [];
    try {
      for (let i = 0; i < 80; i++) {
        const ready = await win.webContents.executeJavaScript('Boolean(window.__monitorReady)');
        if (ready) break;
        await new Promise(resolve => setTimeout(resolve, 500));
      }
      const groupArg=process.argv.find(x=>x.startsWith('--smoke-group='));
      if(groupArg) await win.webContents.executeJavaScript('chooseGroup('+JSON.stringify(groupArg.slice('--smoke-group='.length))+',true)');
      const state = await win.webContents.executeJavaScript('window.__monitorTestState()');
      results.push({ type: 'initial', ...state });
      await new Promise(resolve => setTimeout(resolve, 500));
      await fs.writeFile(path.join(output, 'overview.png'), (await win.webContents.capturePage()).toPNG());
      for (const tab of ['results', 'code', 'figures']) {
        await win.webContents.executeJavaScript(`document.querySelector('[data-tab="${tab}"]').click()`);
        for (let i = 0; i < 80; i++) {
          const ready = await win.webContents.executeJavaScript('!window.__monitorBusy && !window.__monitorTestState().comparisonLoading');
          if (ready) break;
          await new Promise(resolve => setTimeout(resolve, 500));
        }
        await new Promise(resolve => setTimeout(resolve, 300));
        results.push({ type: tab, ...await win.webContents.executeJavaScript('window.__monitorTestState()') });
        await fs.writeFile(path.join(output, tab+'.png'), (await win.webContents.capturePage()).toPNG());
      }
      await fs.writeFile(path.join(output, 'ui-smoke.json'), JSON.stringify(results, null, 2));
      const okay = results.every(x => x.runId && !x.error && !x.controlError && !x.comparisonError) && results.find(x=>x.type==='figures')?.comparisonCount>1 && results.find(x => x.type==='code')?.codeChars > 100 && results.find(x => x.type==='figures')?.imageLoaded;
      app.exit(okay ? 0 : 2);
    } catch (error) { await fs.writeFile(path.join(output, 'ui-error.txt'), String(error.stack)); app.exit(3); }
  }
});
app.on('window-all-closed', () => app.quit());
app.on('before-quit', () => { bridge.close(); control.close(); });
