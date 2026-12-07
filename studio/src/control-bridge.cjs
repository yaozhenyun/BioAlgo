'use strict';
// Studio control data travels on stdin. No user-controlled shell command is built.
const { spawn } = require('node:child_process');
const ID = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,150}$/;
const EXTERNAL_ID = /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$/;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const MUTATIONS = new Set(['start', 'stop', 'resume', 'reset']);
const COMMAND = 'bash /opt/bioalgo/runtime/python.sh -B /opt/bioalgo/runtime/studio-control.py';

function validateControl(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) throw new Error('Invalid control request');
  const fields = {
    model_catalog: ['action', 'api_profile'], status: ['action'], command_status: ['action', 'request_id'],
    start: ['action', 'request_id', 'options'],
    stop: ['action', 'request_id', 'invocation_id'],
    resume: ['action', 'request_id', 'invocation_id', 'expected_pause_revision', 'expected_pause_episode_id', 'ack_unknown_request_ids'], reset: ['action', 'request_id', 'invocation_id'],
  };
  if (!Object.hasOwn(fields, input.action) || Object.keys(input).some(k => !fields[input.action].includes(k))) throw new Error('Unsupported control request');
  if (!['status', 'model_catalog'].includes(input.action) && (typeof input.request_id !== 'string' || !UUID.test(input.request_id))) throw new Error('Missing valid command identity');
  if (['stop', 'resume', 'reset'].includes(input.action) && (typeof input.invocation_id !== 'string' || !ID.test(input.invocation_id))) throw new Error('No valid run selected');
  if (input.action === 'resume') {
    const fields = ['expected_pause_revision', 'expected_pause_episode_id', 'ack_unknown_request_ids'];
    const present = fields.filter(k => Object.hasOwn(input, k));
    if (present.length && present.length !== fields.length) throw new Error('Missing complete pause revision');
    if (present.length) {
      if (!Number.isSafeInteger(input.expected_pause_revision) || input.expected_pause_revision < 1 ||
          typeof input.expected_pause_episode_id !== 'string' || !UUID.test(input.expected_pause_episode_id)) throw new Error('Invalid pause revision');
      const ids = input.ack_unknown_request_ids;
      if (!Array.isArray(ids) || ids.length > 4096 || ids.some(id => typeof id !== 'string' || !EXTERNAL_ID.test(id)) || new Set(ids).size !== ids.length) throw new Error('Invalid unknown-request acknowledgment');
    }
  }
  if (input.action === 'model_catalog' && input.api_profile !== undefined && !['openai','openai-relay','tsinghua'].includes(input.api_profile)) throw new Error('Invalid API profile');
  if (input.action === 'start') {
    const o = input.options;
    if (!o || typeof o !== 'object' || Array.isArray(o) || Object.keys(o).some(k => !['max_rounds', 'route', 'label', 'api_profile', 'model', 'secondary_model'].includes(k))) throw new Error('Invalid start configuration');
    if ('secondary_model' in o && (!('model' in o) || typeof o.secondary_model !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_./:+-]{0,199}$/.test(o.secondary_model))) throw new Error('Invalid secondary model ID');
    if (('api_profile' in o) !== ('model' in o)) throw new Error('Select both API profile and model');
    if ('api_profile' in o && (!['openai','openai-relay','tsinghua'].includes(o.api_profile) || typeof o.model !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_./:+-]{0,199}$/.test(o.model))) throw new Error('Invalid API profile or model ID');
    if (!Number.isInteger(o.max_rounds) || o.max_rounds < 1 || o.max_rounds > 5) throw new Error('Round limit must be an integer from 1 to 5');
    if (!['dual', 'parent', 'denovo'].includes(o.route)) throw new Error('Select a valid route');
    if (o.label !== undefined && (typeof o.label !== 'string' || o.label.length > 80 || /[\x00-\x1f\x7f]/.test(o.label))) throw new Error('Run name must be one line, at most 80 characters');
  }
  return input;
}

function createControlBridge({ spawnImpl = spawn, timeoutMs = 180000 } = {}) {
  const inFlight = new Map(), identities = new Map(), children = new Map();
  let closed = false;
  function remote(input) {
    const mutation = MUTATIONS.has(input.action);
    return new Promise((resolve, reject) => {
      const args = ['-d', 'Ubuntu', '--', 'ssh', '-T', '-o', 'BatchMode=yes',
        '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=10',
        '-o', 'ServerAliveCountMax=2', process.env.BIOALGO_SSH_TARGET || 'bioalgo-server', COMMAND];
      let child, timer, done = false, size = 0, chunks = [];
      const finish = (error, value) => {
        if (done) return;
        done = true; clearTimeout(timer); if (child) children.delete(child);
        if (error) reject(error); else resolve(value);
      };
      const uncertain = message => {
        if (mutation) finish(null, { outcome: 'unknown', action: input.action, request_id: input.request_id,
          invocation_id: input.invocation_id || null, message: message + ' The command may have reached the server. Check its outcome before retrying.' });
        else finish(new Error(message));
      };
      try { child = spawnImpl('wsl.exe', args, { windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] }); }
      catch { finish(new Error('Cannot start WSL/SSH; command not sent.')); return; }
      timer = setTimeout(() => { uncertain('Server control response timed out.'); child.kill(); }, timeoutMs);
      children.set(child, () => uncertain('Studio closed the connection.'));
      child.stdout.on('data', chunk => {
        size += chunk.length;
        if (size > 4 * 1024 * 1024) { uncertain('Control response exceeds the size limit.'); child.kill(); }
        else chunks.push(chunk);
      });
      child.stderr.on('data', () => {});
      child.on('error', () => finish(new Error('Cannot start WSL/SSH; command not sent.')));
      child.on('close', code => {
        if (done) return;
        if (code !== 0) { uncertain('Cannot connect to run control. Check the network and server.'); return; }
        let envelope;
        try { envelope = JSON.parse(Buffer.concat(chunks).toString('utf8').trim()); }
        catch { uncertain('Incomplete control response.'); return; }
        if (!envelope || typeof envelope.ok !== 'boolean') { uncertain('Cannot confirm control response.'); return; }
        if (!envelope.ok) { finish(new Error(typeof envelope.error === 'string' ? envelope.error : 'Server rejected the control request')); return; }
        if (envelope.result?.reset_complete || envelope.result?.result?.reset_complete) identities.clear();
        finish(null, envelope.result);
      });
      child.stdin.on('error', () => {});
      child.stdin.end(JSON.stringify(input) + '\n', 'utf8');
    });
  }
  async function request(input) {
    if (closed) throw new Error('Studio control is closed');
    validateControl(input);
    const payload = JSON.stringify(input), key = input.action === 'model_catalog' ? 'catalog:' + (input.api_profile || '') : input.action === 'status' ? 'status' : input.action === 'command_status' ? 'query:' + input.request_id : input.request_id;
    if (MUTATIONS.has(input.action)) {
      const previous = identities.get(input.request_id);
      if (previous && previous !== payload) throw new Error('A request ID cannot identify different commands');
      identities.set(input.request_id, payload);
    }
    if (inFlight.has(key)) return inFlight.get(key);
    const task = remote(input).finally(() => inFlight.delete(key));
    inFlight.set(key, task);
    return task;
  }
  return { request, close() { closed = true; for (const [child, cancel] of children) { cancel(); child.kill(); } } };
}
module.exports = { createControlBridge, validateControl, COMMAND };
