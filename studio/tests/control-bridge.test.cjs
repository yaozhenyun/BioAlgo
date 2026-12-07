'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {EventEmitter} = require('node:events');
const {PassThrough} = require('node:stream');
const {createControlBridge, validateControl, COMMAND} = require('../src/control-bridge.cjs');
const requestId = '4edc35ea-53b3-45ab-bd0c-297bb8188911';
const start = {action:'start',request_id:requestId,options:{max_rounds:5,route:'dual',label:'一次运行'}};
function fake(reply={ok:true,result:{status:'accepted'}}, delay=1) {
  const calls=[];
  function spawnImpl(command,args,options) {
    const child=new EventEmitter();
    Object.assign(child,{stdin:new PassThrough(),stdout:new PassThrough(),stderr:new PassThrough(),killed:false});
    child.kill=()=>{child.killed=true;};
    const call={command,args,options,child,stdin:''};calls.push(call);
    child.stdin.on('data',chunk=>{call.stdin+=chunk;});
    child.stdin.on('finish',()=>{if(reply===null)return;setTimeout(()=>{if(child.killed)return;child.stdout.write(typeof reply==='string'?reply:JSON.stringify(reply));child.emit('close',0);},delay);});
    return child;
  }
  return {spawnImpl,calls};
}
test('control validates bounded structured commands and rejects arbitrary executable input',()=>{
  for(const input of [null,[],{action:'__proto__'},{action:'status',path:'/etc/passwd'},
    {...start,command:'rm'},{...start,request_id:'shell;'},
    {...start,options:{...start.options,max_rounds:0}}, {...start,options:{...start.options,max_rounds:21}},
    {...start,options:{...start.options,max_rounds:1.2}}, {...start,options:{...start.options,route:'all;'}},
    {...start,options:{...start.options,label:'x\ny'}}, {...start,options:{...start.options,config:'/tmp/changed'}},
    {action:'reset',request_id:requestId,invocation_id:'../outside'},
    {action:'resume',request_id:requestId,invocation_id:12}]) assert.throws(()=>validateControl(input));
  for(const input of [start,{action:'status'},{action:'command_status',request_id:requestId},
    ...['stop','resume','reset'].map(action=>({action,request_id:requestId,invocation_id:'studio-123'}))]) assert.equal(validateControl(input),input);
});
test('commands use fixed SSH destination and executable; all user input is JSON stdin',async()=>{
  const transport=fake(),bridge=createControlBridge(transport);
  const value=await bridge.request({...start,options:{...start.options,label:"quoted';$(whoami)"}});
  assert.equal(value.status,'accepted');
  const c=transport.calls[0];assert.equal(c.args.at(-1),COMMAND);assert.equal(c.options.windowsHide,true);
  assert.equal(c.args.includes('StrictHostKeyChecking=yes'),true);assert(!c.args.join(' ').includes('whoami'));
  assert.equal(JSON.parse(c.stdin).options.label,"quoted';$(whoami)");bridge.close();
});
test('concurrent identical request shares one transport, changed reuse is rejected',async()=>{
  const transport=fake(undefined,10),bridge=createControlBridge(transport);
  await Promise.all([bridge.request(start),bridge.request(start)]);assert.equal(transport.calls.length,1);
  await assert.rejects(bridge.request({...start,options:{...start.options,max_rounds:2}}),/different commands/);bridge.close();
});
test('timeout of mutation returns unknown with exact identity and does not replay',async()=>{
  const transport=fake(null),bridge=createControlBridge({...transport,timeoutMs:10});
  const value=await bridge.request(start);assert.equal(value.outcome,'unknown');assert.equal(value.request_id,requestId);
  assert.equal(transport.calls.length,1);assert.equal(transport.calls[0].child.killed,true);bridge.close();
});
test('status timeout rejects without creating a mutation outcome',async()=>{
  const transport=fake(null),bridge=createControlBridge({...transport,timeoutMs:10});
  await assert.rejects(bridge.request({action:'status'}),/timed out/);bridge.close();
});
test('malformed mutation response is uncertain, while explicit refusal is rejected',async()=>{
  const a=createControlBridge(fake('{'));assert.equal((await a.request(start)).outcome,'unknown');a.close();
  const b=createControlBridge(fake({ok:false,error:'已有任务运行'}));await assert.rejects(b.request(start),/已有任务/);b.close();
});
test('connection loss after sending never reports stopped or repeats mutation',async()=>{
  const transport=fake(null),bridge=createControlBridge(transport);
  const p=bridge.request({action:'stop',request_id:requestId,invocation_id:'studio-123'});
  transport.calls[0].child.emit('close',255);
  assert.equal((await p).outcome,'unknown');assert.equal(transport.calls.length,1);bridge.close();
});
test('closing Studio cancels transport only and allows caller to retain unresolved command',async()=>{
  const transport=fake(null),bridge=createControlBridge(transport),pending=bridge.request(start);
  bridge.close();assert.equal((await pending).outcome,'unknown');assert.equal(transport.calls.length,1);
  await assert.rejects(bridge.request({action:'status'}),/closed/);
});
test('request outcome query does not share the mutation channel or return cached result',async()=>{
  const transport=fake(),bridge=createControlBridge(transport);
  await bridge.request(start);await bridge.request({action:'command_status',request_id:requestId});
  assert.equal(transport.calls.length,2);assert.equal(JSON.parse(transport.calls[1].stdin).action,'command_status');bridge.close();
});

test('API/model pair is structured and model catalog requires no mutation ID',async()=>{
  for(const api_profile of ['openai','openai-relay','tsinghua']) {
    assert.equal(validateControl({action:'model_catalog',api_profile}).api_profile,api_profile);
    const transport=fake(),bridge=createControlBridge(transport);
    await bridge.request({...start,options:{...start.options,api_profile,model:'model-B'}});
    assert.equal(JSON.parse(transport.calls[0].stdin).options.model,'model-B');bridge.close();
  }
  for(const options of [{api_profile:'openai'},{model:'x'},{api_profile:'../secret',model:'x'},{api_profile:'openai',model:'x\ny'}])
    assert.throws(()=>validateControl({...start,options:{...start.options,...options}}));
});
