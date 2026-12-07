'use strict';
// Explicit UI-only fixtures. No BioAlgo algorithm, model call, or server execution.
const crypto = require('node:crypto');
const GROUP = 'studio-ui-fixture';
const RUN = GROUP + '-parent';
const METRICS = ['PCC', 'Macro_AUC', 'Gain_AUC', 'Loss_AUC'];
const mean = n => Object.fromEntries(METRICS.map((m,i)=>[m,n+i*.035]));
const cells = n => Object.fromEntries(METRICS.map((m,i)=>[m,{value:n+i*.035,defined:4,planned:4}]));
const clone = x => structuredClone(x);
function figure(round, type='genome') {
  const colors={seed:'#567d98','round-001':'#a986c4','round-002':'#67b89f','round-003':'#dfb36b'};
  const label = 'UI TEST · ' + round;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="520" viewBox="0 0 1100 520"><rect width="1100" height="520" fill="#f8fafc"/><text x="35" y="45" font-family="sans-serif" font-size="22" fill="#1d293b">${label} / ${type} / Synthetic preview only</text>${Array.from({length:120},(_,i)=>`<rect x="${35+(i%30)*34}" y="${82+Math.floor(i/30)*85}" width="32" height="80" fill="${i%4===0?colors[round]:'#dbe4ec'}"/>`).join('')}<text x="35" y="475" font-family="sans-serif" font-size="16" fill="#64748b">These shapes test image selection and layout. They are not scientific results.</text></svg>`;
  const raw=Buffer.from(svg),sha=crypto.createHash('sha256').update(raw).digest('hex');
  const path=`stages/${round}-figures/figures/${type}.png`;
  return {meta:{id:`${round}-${type}`,title:type==='genome'?'P6 · CNA 全基因组':'P6 · 空间分布',caption:'UI 测试数据，不代表科学测量',type:type==='genome'?'cna_heatmap':'spatial',path,run_id:RUN,bytes:raw.length,expected_sha256:sha,comparison_key:`real|P6|with_he|${type}`,figure_key:`real|P6|with_he|${type}`,presentation:'candidate',baseline_only:false},payload:{path,bytes:raw.length,sha256:sha,verified:true,mime:'image/svg+xml',data:raw.toString('base64')}};
}
function createFixture() {
  let lifecycle='running', commandUnknown=false, readerOffline=false, controlOffline=false, rejectNext=false, unknownRequest=null;
  const calls=[], images=new Map();
  const figures={};for(const r of ['seed','round-001','round-002','round-003']){figures[r]=['genome','spatial'].map(type=>{const f=figure(r,type);images.set(f.meta.path,f.payload);return f.meta;});}
  const tables=n=>({patients:['P2','P5','P6','P9'].map((id,i)=>({id,candidate:cells(n+i*.01),baseline:cells(.53),provisional:id!=='P6',coverage:1,status:'completed',scope:'UI fixture only'})),sections:[{id:'P6_ST_rep1',candidate:cells(n),baseline:cells(.53),coverage:1}],simulation:[{id:'empirical_nb / cna',candidate:cells(n),baseline:cells(.55),scope:'supplied_reference',failures:0}],reference_free:[{id:'empirical_nb / cna',candidate:cells(n-.1),baseline:cells(.55),scope:'reference_free',failures:0}],supplemental:[{id:'HCC1',candidate:cells(n),baseline:cells(.55),scope:'HCC-1L / HCC-1T'}],he:[{id:'P6',candidate:cells(n),baseline:cells(n-.02),paired:true}]});
  const detail=(round='round-003')=>({
    run_id:RUN,status:{status:lifecycle==='running'?'running':'not_qualified',scientific_qualification:false},checked_at:new Date().toISOString(),selected_round:round,
    rounds:['seed','round-001','round-002','round-003'].map((id,i)=>({id,parent_id:i?'seed':null,measured:i<3,qualified:false,checks_passed:80+i,checks_total:131,code_sha256:String(i).repeat(64),main_real:{candidate:mean(.4+i*.03),CopyKAT:mean(.53),complete_patient_set:true,patient_count:4}})),
    stages:[{name:'round-003-plan-submission-0',status:'completed',started:Date.now()/1000-500},{name:'round-003-proposal-review-submission-0',status:'completed',started:Date.now()/1000-300},{name:'round-003-develop-submission-0',status:'in_progress',started:Date.now()/1000-100}],
    events:[],process_live:lifecycle==='running',processes:lifecycle==='running'?[{pid:123,role:'campaign',runs:[RUN]}]:[],
    activity:{state:lifecycle==='running'?'running':'paused',status:lifecycle==='running'?'running':'paused',current_round:'round-003',round_id:'round-003',stage:'round-003-develop-submission-0',stage_name:'round-003-develop-submission-0',subagent:'developer',role:'developer',active_role:'developer',stage_status:'running',process_live:lifecycle==='running',checked_at:new Date().toISOString(),model_request:{role:'developer',status:'in_flight'},pending_model_requests:1,unknown_model_requests:0},
    artifacts:[{kind:'code',path:`stages/${round}/candidate.py`,bytes:200,title:'candidate.py'}],figures:clone(figures[round]),tables:tables(round==='round-001'?.42:.49),checks:{accuracy:false,execution:true,coverage:true},
    proposal:{title:'UI 测试候选',hypothesis:'仅用于桌面界面的交互验证'},case_metrics:[],figure_status:'completed',figure_limitations:['UI 测试数据，不代表科学结果'],real_scope:'UI fixture: fixed-domain, same dataset',main_real:{candidate:mean(.49),CopyKAT:mean(.53),patient_count:4,complete_patient_set:true,expected_patients:['P2','P5','P6','P9']}
  });
  const invocation=()=>({id:GROUP,invocation_id:GROUP,label:'界面验收 · 测试运行',state:lifecycle,group_id:GROUP,run_ids:{parent:RUN,denovo:GROUP+'-denovo'},max_rounds:5,current_round:3,active_stage:'round-003-develop-submission-0',created_at:new Date().toISOString(),can_stop:lifecycle==='running',can_resume:lifecycle==='stopped'||lifecycle==='paused',can_reset:['stopped','paused','completed'].includes(lifecycle)});
  const controlStatus=()=>({schema_version:1,status:'ready',capabilities:{start:true,stop:true,resume:true,reset:true,can_start:true,can_stop:true,can_resume:true,can_reset:true,routes:['dual','parent','denovo'],supported_routes:['dual','parent','denovo']},current_invocation_id:GROUP,invocations:lifecycle==='reset'?[]:[invocation()]});
  async function request(input) {
    calls.push({channel:'read',...clone(input)});
    if(readerOffline)throw new Error('UI fixture: SSH offline');
    if(input.action==='runs'&&lifecycle==='reset')return {runs:[]};
    if(input.action==='runs')return {checked_at:new Date().toISOString(),runs:[{id:GROUP,status:'running',updated:Date.now()/1000,lanes:[{id:RUN,route:'parent',status:'running'},{id:GROUP+'-denovo',route:'denovo',status:'running'}]}]};
    if(input.action==='run')return {...detail(input.round_id||'round-003'),run_id:input.run_id};
    if(input.action==='activity')return detail().activity;
    if(input.action==='comparisons'){
      const selected=input.round_id||'round-003';
      const items=['seed','round-001','round-002',selected].filter((x,i,a)=>a.indexOf(x)===i).map((id,i)=>({id,label:id==='seed'?'本次初始父算法':id===selected?'当前候选':`第 ${Number(id.split('-')[1])} 轮`,role:id===selected?'current':id==='seed'?'seed':'previous',run_id:RUN,round_id:id,candidate_id:id,available:true,main_real:{candidate:mean(.4+i*.03),CopyKAT:mean(.53)},tables:tables(.4+i*.03),case_metrics:[],figures:clone(figures[id])}));
      items.push({id:'copykat',label:'CopyKAT 基线',role:'baseline',run_id:RUN,round_id:selected,available:true,main_real:{candidate:mean(.53),CopyKAT:mean(.53)},tables:tables(.53),case_metrics:[],figures:clone(figures[selected]).slice(0,1).map(f=>({...f,presentation:'shared_panel',baseline_only:false,caption:'组合图包含 CopyKAT；不是独立基线图片。'}))});
      return {items,scope:'UI 测试数据，分数不可解释为科学结论',current_id:selected};
    }
    if(input.action==='artifact')return images.has(input.path)?clone(images.get(input.path)):{path:input.path,text:'# UI test fixture only\ndef run():\n    return None\n'.repeat(10),bytes:500,verified:false,sha256:'a'.repeat(64)};
    throw new Error('Unknown fixture action '+input.action);
  }
  async function control(input) {
    calls.push({channel:'control',...clone(input)});
    if(controlOffline)throw new Error('UI fixture: control service offline');
    if(input.action==='model_catalog')return {profiles:[{id:'openai-relay',label:'OpenAI · 本地中转',default_model:'gpt-6-astra',models:['gpt-6-astra','test-model-b'],message:'fixture'}, {id:'tsinghua',label:'清华中转',default_model:'glm-5.3',models:['glm-5.3','test-model-c'],message:'fixture'}],default:{api_profile:'openai-relay',model:'gpt-6-astra'}};
    if(input.action==='status')return controlStatus();

    if(input.action==='command_status'){
      if(unknownRequest?.action==='stop')lifecycle='stopped';
      return {command_status:'succeeded',request_id:input.request_id,result:{status:'succeeded',invocation:invocation()}};
    }
    if(rejectNext){rejectNext=false;return {status:'rejected',error:{message:'UI fixture: refused'}};}
    if(commandUnknown){commandUnknown=false;unknownRequest=input;return {outcome:'unknown',request_id:input.request_id,action:input.action,invocation_id:GROUP,message:'UI fixture: response lost; query before retry'};}

    if(input.action==='stop')lifecycle='stopped';
    if(input.action==='resume'||input.action==='start')lifecycle='running';
    if(input.action==='reset')lifecycle='reset';
    return {...controlStatus(),status:'succeeded',reset_complete:input.action==='reset',invocation:lifecycle==='reset'?null:invocation(),invocation_id:GROUP,request_id:input.request_id};
  }
  return {request,control,calls,detail,controlStatus,images,setState:v=>{lifecycle=v;},setUnknown:()=>{commandUnknown=true;},setReject:()=>{rejectNext=true;},setReaderOffline:v=>{readerOffline=v;},setControlOffline:v=>{controlOffline=v;}};
}
module.exports={createFixture,GROUP,RUN};
