'use strict';
// Sends test source over stdin. Python executes exclusively on the server.
const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'src/remote_reader.py'), 'utf8');
const tests = fs.readFileSync(path.join(__dirname, 'remote_reader_server_test.py'), 'utf8');
const script = `import base64\nREADER_SOURCE=base64.b64decode('${Buffer.from(source).toString('base64')}').decode('utf-8')\n${tests}`;
const child = spawn('wsl.exe', ['-d','Ubuntu','-u','yun','--','ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
  'bioalgo-server','bash /opt/bioalgo/runtime/python.sh -B -'], {windowsHide:true,stdio:['pipe','pipe','pipe']});
let stdout = '', stderr = '';
child.stdout.on('data', c => { stdout += c.toString('utf8'); });
child.stderr.on('data', c => { stderr += c.toString('utf8'); });
child.stdin.on('error', () => {});
child.on('error', e => { console.error(e.message); process.exitCode = 1; });
child.on('close', code => {
  const out = path.join(root, 'test-output'); fs.mkdirSync(out,{recursive:true});
  fs.writeFileSync(path.join(out,'reader-server-tests.log'), stdout+'\n'+stderr);
  if (code) { console.error(stderr); process.exitCode=code; return; }
  try {
    const report = JSON.parse(stdout.trim());
    fs.writeFileSync(path.join(out,'reader-server-tests.json'), JSON.stringify(report,null,2));
    console.log(JSON.stringify(report,null,2));
  } catch(e) { console.error(stdout,stderr,e.message); process.exitCode=1; }
});
child.stdin.end(script,'utf8');
