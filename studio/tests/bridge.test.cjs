'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const { PassThrough } = require('node:stream');
const { createBridge, validateRequest } = require('../src/bridge.cjs');

function fakeSpawn(reply = { ok: true, result: { read_only: true } }, delay = 1) {
  const calls = [];
  const spawnImpl = (command, args, options) => {
    const child = new EventEmitter();
    child.stdin = new PassThrough(); child.stdout = new PassThrough(); child.stderr = new PassThrough();
    child.killed = false; child.kill = () => { child.killed = true; };
    const call = { command, args, options, child, script: '' };
    calls.push(call);
    child.stdin.on('data', chunk => { call.script += chunk.toString(); });
    child.stdin.on('finish', () => {
      if (reply === null) return;
      setTimeout(() => {
        if (child.killed) return;
        child.stdout.write(typeof reply === 'string' ? reply : JSON.stringify(reply));
        child.stdout.end(); child.emit('close', 0);
      }, delay);
    });
    return child;
  };
  return { calls, spawnImpl };
}

test('only supported read actions and bounded safe paths pass validation', () => {
  for (const request of [null, [], { action: '__proto__' }, { action: 'run', run_id: '../escape' },
    { action: 'run', run_id: 'valid', round_id: 1 }, { action: 'runs', execute: 'rm' },
    ...['/etc/passwd', '../x', 'x/../y', 'x//y', './x', 'x\\y', 'x\0y'].map(path => ({action:'artifact',run_id:'valid',path})),
    { action:'artifact',run_id:'valid',path:'x.py',expected_sha256:'bad' }]) {
    assert.throws(() => validateRequest(request));
  }
  assert.equal(validateRequest({ action:'artifact',run_id:'valid',path:'stage/candidate.py' }).action, 'artifact');
});

test('SSH command is fixed and request data is base64, with no shell interpolation', async () => {
  const fake = fakeSpawn(); const bridge = createBridge(fake);
  const request = { action:'artifact',run_id:'valid',path:"file';$(whoami).py" };
  const value = await bridge.request(request);
  assert.equal(value.read_only, true);
  assert.equal(fake.calls.length, 1);
  const call = fake.calls[0];
  assert.equal(call.command, 'wsl.exe'); assert.equal(call.options.windowsHide, true);
  assert.equal(call.args.at(-1), 'bash /opt/bioalgo/runtime/python.sh -B -');
  assert(!call.args.join(' ').includes('whoami'));
  assert(!call.script.includes('whoami'));
  const encoded = call.script.match(/REQUEST=json.loads\(base64.b64decode\('([^']+)'\)\)/)[1];
  assert.deepEqual(JSON.parse(Buffer.from(encoded,'base64').toString()), request);
  bridge.close();
});

test('concurrent duplicate reads share one process and successful result is cached', async () => {
  const fake = fakeSpawn(undefined, 10); const bridge = createBridge(fake);
  const [a,b] = await Promise.all([bridge.request({action:'runs'}), bridge.request({action:'runs'})]);
  assert.deepEqual(a,b); await bridge.request({action:'runs'});
  assert.equal(fake.calls.length,1); bridge.close();
});

test('server read errors reject and are not cached as success', async () => {
  const fake = fakeSpawn({ok:false,error:'Artifact hash differs'}); const bridge = createBridge(fake);
  await assert.rejects(bridge.request({action:'runs'}), /Artifact hash differs/);
  await assert.rejects(bridge.request({action:'runs'}), /Artifact hash differs/);
  assert.equal(fake.calls.length,2); bridge.close();
});

test('malformed response rejects', async () => {
  const fake = fakeSpawn('{'); const bridge = createBridge(fake);
  await assert.rejects(bridge.request({action:'runs'})); bridge.close();
});

test('timeout kills only the reader process and does not automatically replay', async () => {
  const fake = fakeSpawn(null); const bridge = createBridge({...fake,timeoutMs:10});
  await assert.rejects(bridge.request({action:'runs'}), /timed out/);
  assert.equal(fake.calls.length,1); assert.equal(fake.calls[0].child.killed,true); bridge.close();
});

test('close immediately rejects pending reads and prevents future requests', async () => {
  const fake = fakeSpawn(null); const bridge = createBridge(fake);
  const pending = bridge.request({action:'runs'}); const rejected = assert.rejects(pending,/closed/);
  bridge.close(); await rejected;
  assert.equal(fake.calls[0].child.killed,true);
  await assert.rejects(bridge.request({action:'runs'}),/closed/);
});

test('oversized response is stopped instead of retained or parsed', async () => {
  const fake = fakeSpawn(null); const bridge = createBridge(fake);
  const pending = bridge.request({action:'runs'}); const rejected = assert.rejects(pending,/viewer limit/);
  fake.calls[0].child.stdout.write(Buffer.alloc(24*1024*1024+1));
  await rejected; assert.equal(fake.calls[0].child.killed,true); bridge.close();
});

test('a read finishing after lifecycle cache invalidation cannot repopulate stale cache', async () => {
  const fake = fakeSpawn(undefined, 10); const bridge = createBridge(fake);
  const before = bridge.request({action:'runs'}); bridge.clearCache(); await before;
  await bridge.request({action:'runs'});
  assert.equal(fake.calls.length,2); bridge.close();
});
