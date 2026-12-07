'use strict';
const { contextBridge, ipcRenderer } = require('electron');
contextBridge.exposeInMainWorld('bioalgo', Object.freeze({
  request: input => ipcRenderer.invoke('monitor:read', input),
  control: input => ipcRenderer.invoke('studio:control', input),
  save: artifact => ipcRenderer.invoke('monitor:save', artifact),
  copy: text => ipcRenderer.invoke('monitor:copy', text),
  fullscreen: enabled => ipcRenderer.invoke('studio:fullscreen', enabled),
  version: '3.0.0',
}));
