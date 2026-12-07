'use strict';
const { spawn } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');

const SAFE_ID = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,150}$/;
function validateRequest(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) throw new Error('Invalid request');
  const actions = {
    runs: ['action'], run: ['action', 'run_id', 'round_id'],
    comparisons: ['action', 'run_id', 'round_id'], activity: ['action', 'run_id'],
    artifact: ['action', 'run_id', 'path', 'expected_sha256'],
  };
  const allowed = Object.hasOwn(actions, input.action) ? actions[input.action] : null;
  if (!allowed || Object.keys(input).some(k => !allowed.includes(k))) throw new Error('Unsupported request');
  if (input.action !== 'runs' && (!SAFE_ID.test(input.run_id || '') || typeof input.run_id !== 'string')) throw new Error('Invalid run ID');
  if (input.round_id != null && (typeof input.round_id !== 'string' || !/^(round-\d+|seed)$/.test(input.round_id))) throw new Error('Invalid round ID');
  if (input.action === 'artifact') {
    if (typeof input.path !== 'string' || input.path.length > 1500 || input.path.includes('\0') || input.path.startsWith('/') || input.path.includes('\\') || input.path.split('/').some(p => !p || p === '.' || p === '..')) throw new Error('Invalid artifact path');
    if (input.expected_sha256 != null && (typeof input.expected_sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(input.expected_sha256))) throw new Error('Invalid artifact identity');
  }
  return input;
}

function createBridge({ timeoutMs = 45000, spawnImpl = spawn, readerPath = path.join(__dirname, 'remote_reader.py') } = {}) {
  const source = fs.readFileSync(readerPath, 'utf8');
  const inFlight = new Map();
  const cache = new Map();
  const children = new Map();
  let closed = false;
  let cacheGeneration = 0;

  function remote(request) {
    return new Promise((resolve, reject) => {
      const encoded = Buffer.from(JSON.stringify(request), 'utf8').toString('base64');
      const script = `import json,base64\nREQUEST=json.loads(base64.b64decode('${encoded}'))\n${source}`;
      const args = ['-d', 'Ubuntu', '--', 'ssh', '-T', '-C', '-o', 'ControlMaster=auto', '-o', 'ControlPersist=60', '-o', 'ControlPath=~/.ssh/bioalgo-studio-%C', '-o', 'BatchMode=yes',
        '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=10',
        '-o', 'ServerAliveCountMax=2', process.env.BIOALGO_SSH_TARGET || 'bioalgo-server',
        'bash /opt/bioalgo/runtime/python.sh -B -'];
      const child = spawnImpl('wsl.exe', args, { windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
      let stdout = [], size = 0, settled = false;
      const finish = (error, value) => {
        if (settled) return;
        settled = true; clearTimeout(timer); children.delete(child);
        if (error) reject(error); else resolve(value);
      };
      const timer = setTimeout(() => {
        child.kill(); finish(new Error('SSH read timed out. Keeping the last snapshot; next refresh retries the connection.'));
      }, timeoutMs);
      children.set(child, () => finish(new Error('Viewer is closed')));
      child.stdout.on('data', chunk => {
        size += chunk.length;
        if (size > 24 * 1024 * 1024) { child.kill(); finish(new Error('Server response exceeds the viewer limit.')); }
        else stdout.push(chunk);
      });
      // SSH/WSL diagnostics can contain host details; report a fixed actionable error.
      child.stderr.on('data', () => {});
      child.on('error', () => finish(new Error('Cannot start WSL/SSH. Check the Ubuntu SSH connection.')));
      child.on('close', code => {
        if (settled) return;
        if (code !== 0) return finish(new Error('SSH connection failed. Check the network. No BioAlgo job was started or retried.'));
        try {
          const payload = JSON.parse(Buffer.concat(stdout).toString('utf8').trim());
          if (!payload.ok) throw new Error(payload.error || 'Server read failed');
          finish(null, payload.result);
        } catch (error) { finish(new Error(error.message === 'Unexpected end of JSON input' ? 'Incomplete server response. Refresh shortly.' : error.message)); }
      });
      child.stdin.on('error', () => {});
      child.stdin.end(script, 'utf8');
    });
  }

  async function request(input) {
    if (closed) throw new Error('Viewer is closed');
    validateRequest(input);
    const key = JSON.stringify(input);
    const known = cache.get(key);
    const ttl = input.action === 'artifact' ? (input.expected_sha256 ? 10 * 60000 : 5000) : 2500;
    if (known && Date.now() - known.at < ttl) return known.value;
    if (inFlight.has(key)) return inFlight.get(key);
    const generation = cacheGeneration;
    const promise = remote(input).then(value => {
      if (closed) throw new Error('Viewer is closed');
      if (generation === cacheGeneration) cache.set(key, { at: Date.now(), value });
      while (cache.size > 30) cache.delete(cache.keys().next().value);
      return value;
    }).finally(() => inFlight.delete(key));
    inFlight.set(key, promise);
    return promise;
  }
  return { request, clearCache() { cacheGeneration++; cache.clear(); }, close() {
    closed = true;
    for (const [child, cancel] of children) { cancel(); child.kill(); }
    cache.clear();
  } };
}
module.exports = { createBridge, validateRequest };
