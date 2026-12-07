'use strict';
const pauseControl = window.bioalgoPauseControl;
const $ = (selector, parent = document) => parent.querySelector(selector);
const $$ = (selector, parent = document) => [...parent.querySelectorAll(selector)];
const state = { runs:[], group:null, lane:'denovo', runId:null, round:null, data:null, tab:'overview', table:'patients', artifact:null, artifactValue:null, artifactKey:null, figure:null, figureQuery:'', figureZoom:false, error:null, refreshing:false, refreshToken:0, cacheEpoch:0, detailCache:new Map(), detailReads:new Map(), comparisonCache:new Map(), detailRefreshAt:0, prefetching:false, prefetchTimer:null, detailToken:0, contentToken:0, loaded:false, follow:true, lastRead:0, pending:null, resultQueries:{}, codeQueries:{}, choices:new Map(), positions:new Map(), renderedKey:null, control:null, controlError:null, controlRead:0, controlBusy:false, dialogAction:null, dialogInvocation:null, comparisons:null, comparisonKey:null, comparisonRead:0, comparisonToken:0, comparisonLoading:false, comparisonError:null, pendingCommand:null, queryingCommand:false, commandQueryAt:0, controlRenderKey:null, comparatorIds:[], split:false, images:new Map(), figureGeneration:0 };
const names = { running:'Running', completed:'Completed', not_qualified:'Not qualified', blocked:'Blocked', qualified:'Qualified', failed:'Failed', unknown:'Unconfirmed', cancelled:'Stopped', stopped:'Stopped', paused:'Paused · resumable', ready:'Ready', in_progress:'In progress', pending:'Pending', starting:'Starting', stopping:'Pausing', resuming:'Resuming', resetting:'Resetting', reset:'Reset', unconfirmed:'State unconfirmed', idle:'Not started', result_ready:'Output ready · awaiting stage receipt' };
const kindNames = {code:'Candidate code',design:'Design',feedback:'Measurements',comparison:'Parent comparison',analysis:'Analysis report',review:'Code review',proposal:'Experiment plan'};
const tableNames = {patients:'Real patients',sections:'Real sections',simulation:'Simulation · supplied reference',reference_free:'Simulation · reference-free',supplemental:'Supplemental tissue',he:'H&E ablation',cases:'Case results',wgd:'WGD'};
const $content = $('#content');
function el(tag, cls, text) { const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined&&text!==null)n.textContent=String(text);return n; }
function append(parent,...children) {for(const x of children)if(x)parent.append(x);return parent;}
function button(label,cls,fn) {const b=el('button',cls,label);b.type='button';b.addEventListener('click',fn);return b;}
function value(x,digits=3) {return typeof x==='number'&&Number.isFinite(x)?x.toFixed(digits):'—';}
function delta(a,b) {return typeof a==='number'&&typeof b==='number'?a-b:null;}
function signed(x) {return x==null?'—':(x>0?'+':'')+value(x);}
function size(x) {return x==null?'—':x>=1048576?(x/1048576).toFixed(1)+' MB':(x/1024).toFixed(1)+' KB';}
function clock(x) {if(!x)return '—';const date=new Date(typeof x==='number'?x*1000:x);return Number.isNaN(date.getTime())?'—':date.toLocaleTimeString('en-US',{hour12:false});}
function day(x) {const date=new Date(typeof x==='number'?x*1000:x);return Number.isNaN(date.getTime())?'—':date.toLocaleDateString('en-US',{month:'2-digit',day:'2-digit'});}
function shortRun(id) {const m=id?.match(/(\d{8})-c(\d+)/);return m?'C'+m[2]:id?.replace(/^studio[-_]/,'')||'BioAlgo';}
function roundLabel(id) {return id==='seed'?'Initial parent':/^round-\d+$/.test(id||'')?'Round '+Number(id.split('-')[1])+' rounds':id||'No candidate yet';}
function statusLabel(s) {return names[s]||s||'Unconfirmed';}
function statTone(s) {return ['qualified','completed','running','resuming'].includes(s)?'good':['blocked','failed'].includes(s)?'bad':['not_qualified','stopped','paused','stopping'].includes(s)?'warn':'neutral';}
function badge(text,tone='neutral') {return el('span','badge '+tone,text);}
function empty(title,description) {return append(el('div','empty-state'),el('h2','',title),el('p','',description));}
function toast(text) {const n=$('#toast');n.textContent=text;n.hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>n.hidden=true,4200);}
function request(input) {return window.bioalgo.request(input);}
function artifactRequest(item) {return {action:'artifact',run_id:item.run_id||state.runId,path:item.path,expected_sha256:item.expected_sha256||null};}
function artifactKey(item) {return [item.run_id||state.runId,item.round_id||state.round,item.path,item.expected_sha256||''].join('|');}
function choiceKey() {return [state.runId,state.round].join('|');}
function rememberChoice() {if(state.data)state.choices.set(choiceKey(),{artifact:state.artifact,figure:state.figure,comparatorIds:[...state.comparatorIds]});while(state.choices.size>30)state.choices.delete(state.choices.keys().next().value);savePreferences();}
function restoreChoice() {const c=state.choices.get(choiceKey());state.artifact=c?.artifact||null;state.figure=c?.figure||null;state.comparatorIds=c?.comparatorIds||[];}
function savePreferences() {try{localStorage.setItem('bioalgo-studio-ui-v2',JSON.stringify({tab:state.tab,table:state.table,split:state.split,choices:[...state.choices]}));}catch{}}
try {const p=JSON.parse(localStorage.getItem('bioalgo-studio-ui-v2')||'{}');if(['overview','results','code','figures'].includes(p.tab))state.tab=p.tab;if(tableNames[p.table])state.table=p.table;state.split=p.split===true;state.choices=new Map(Array.isArray(p.choices)?p.choices:[]);}catch{}
function capturePosition() {if(!state.renderedKey)return;const p={content:$content.scrollTop};for(const selector of ['.code-frame','.figure-list','.figure-image-wrap','.table-container']){const n=$(selector);if(n)p[selector]={top:n.scrollTop,left:n.scrollLeft};}state.positions.set(state.renderedKey,p);while(state.positions.size>80)state.positions.delete(state.positions.keys().next().value);}
function restorePosition(key) {const p=state.positions.get(key);if(!p||state.renderedKey!==key)return;$content.scrollTop=p.content;for(const selector of ['.code-frame','.figure-list','.figure-image-wrap','.table-container']){const n=$(selector);if(n&&p[selector]){n.scrollTop=p[selector].top;n.scrollLeft=p[selector].left;}}}
function setError(message) {state.error=message;const n=$('#error-banner');n.hidden=!message;n.textContent=message?'Connection issue · '+message+'. Showing the last successful snapshot.':'';updateFreshness();}
function updateFreshness() {const stale=!!state.lastRead&&(Date.now()/1000-state.lastRead>30);const bad=!!state.error||stale;$('#server-dot').className='dot'+(bad?' failed':state.lastRead?' online':'');$('#footer-dot').className=$('#server-dot').className;$('#connection-label').textContent=bad?'Snapshot may be stale':state.lastRead?'Connected':'Connecting';$('#footer-status').textContent=bad?'Snapshot · reconnecting':'Server execution · 5s refresh';$('#last-update').textContent=state.lastRead?'Updated '+clock(state.lastRead)+(stale?' · older than 30s':' · 5s refresh'):'Refreshes every 5s';$('#last-update').classList.toggle('stale',bad);renderControls();}
function selectedRound() {return state.data?.rounds?.find(r=>r.id===state.round);}
function stageName(s) {if(s&&typeof s==='object')s=s[state.lane]||Object.values(s).find(Boolean);if(!s)return 'Waiting for stage record';const m=[['wgd-development-panel','Prepare WGD panel'],['wgd-qualification-panel','Prepare WGD qualification'],['wgd-final-evidence','Verify WGD evidence'],['wgd-qualification','WGD qualification'],['-wgd','WGD simulation'],['supplemental-real-inputs','Prepare supplemental data'],['real-inputs','Prepare real data'],['supplemental-real','Supplemental evaluation'],['reference-free','Reference-free evaluation'],['proposal-review','Proposal review'],['design-review','Design review'],['analysis-image-inputs','Prepare analysis images'],['analysis','Metrics & image analysis'],['visualization-fallback','Figure explanations'],['visualization','Generate figures & captions'],['figures','Generate figures'],['semantics','Semantic checks'],['ambiguity','Identifiability checks'],['development','CNA simulation'],['develop','Build candidate'],['qualification','Qualification'],['real','Real-data evaluation'],['plan','Research & planning'],['review','Code review'],['research','Literature research'],['ideas','Algorithm design'],['input','Input checks']];return (m.find(([key])=>s.includes(key))||[null,s])[1];}
function renderSidebar() {const query=$('#run-search').value.trim().toLowerCase(),list=$('#run-list');list.replaceChildren();for(const run of state.runs.filter(r=>(r.id+' '+(r.label||'')).toLowerCase().includes(query)||shortRun(r.id).toLowerCase().includes(query))){const b=button('','run-item'+(run.id===state.group?' selected':''),()=>chooseGroup(run.id,true));const main=el('span','run-main');append(main,el('b','',run.label||shortRun(run.id)),el('small','',day(run.updated)+' · '+(run.workflowState?'Workflow ':'')+statusLabel(run.status)));append(b,el('span','dot'+(['running','qualified'].includes(run.status)?' online':['failed','blocked'].includes(run.status)?' failed':'')),main,el('span','run-tag',(run.lanes?.length||0)+' tracks'));b.title=run.id;b.dataset.runId=run.id;let warmTimer;b.addEventListener('pointerenter',()=>{warmTimer=setTimeout(()=>warmRun(run.id),120);});b.addEventListener('pointerleave',()=>clearTimeout(warmTimer));b.addEventListener('focus',()=>warmRun(run.id));list.append(b);}if(!list.children.length)list.append(el('div','sidebar-empty',state.runs.length?'No matching runs':'No runs yet. Choose New run to begin.'));$('#run-count').textContent=String(state.runs.length);}

function detailKey(target) {return target.runId+'|'+(target.round||'latest');}
function rememberSnapshot(cache,key,value,limit=24) {cache.delete(key);cache.set(key,value);while(cache.size>limit)cache.delete(cache.keys().next().value);}
function fetchDetail(target) {
  const key=detailKey(target),epoch=state.cacheEpoch;
  if(state.detailReads.has(key))return state.detailReads.get(key);
  const promise=request({action:'run',run_id:target.runId,round_id:target.round}).then(data=>{
    if(data.run_id!==target.runId)throw new Error('Run identity mismatch');
    if(epoch===state.cacheEpoch){const snapshot={data,at:Date.now()};rememberSnapshot(state.detailCache,key,snapshot);if(data.selected_round)rememberSnapshot(state.detailCache,detailKey({...target,round:data.selected_round}),snapshot);}
    return data;
  }).finally(()=>{if(state.detailReads.get(key)===promise)state.detailReads.delete(key);});
  state.detailReads.set(key,promise);return promise;
}
function warmRun(groupId,route=state.lane) {
  const group=state.runs.find(r=>r.id===groupId),lane=group?.lanes?.find(l=>l.route===route)||group?.lanes?.[0];
  if(!lane||lane.controlOnly||lane.id===state.runId)return;
  const target={group:groupId,lane:lane.route,runId:lane.id,round:null};
  if(state.detailCache.has(detailKey(target))||state.prefetching)return;
  const epoch=state.cacheEpoch;state.prefetching=true;
  fetchDetail(target).catch(()=>{}).finally(()=>{if(epoch===state.cacheEpoch)state.prefetching=false;});
}
function warmNearby() {clearTimeout(state.prefetchTimer);const group=state.group,epoch=state.cacheEpoch;state.prefetchTimer=setTimeout(()=>{if(group!==state.group||epoch!==state.cacheEpoch||state.pending)return;const index=state.runs.findIndex(r=>r.id===group);const next=state.runs[index+1]||state.runs[index-1];if(next)warmRun(next.id);},900);}
function restoreComparisonSnapshot() {
  const key=[state.runId,state.round].join('|'),saved=state.comparisonCache.get(key);
  state.comparisons=saved?.data||null;state.comparisonKey=saved?key:null;state.comparisonRead=saved?.at||0;state.comparisonLoading=false;state.comparisonError=null;
}
async function navigateTo(target) {
  rememberChoice();capturePosition();++state.detailToken;++state.contentToken;++state.comparisonToken;++state.figureGeneration;
  const cached=state.detailCache.get(detailKey(target));
  Object.assign(state,{group:target.group,lane:target.lane,runId:target.runId,round:cached?.data.selected_round||target.round,data:cached?.data||null,pending:target,error:null,artifactValue:null,artifactKey:null,lastRead:cached?Date.parse(cached.data.checked_at)/1000||cached.data.checked_at||0:0});
  restoreChoice();restoreComparisonSnapshot();setError(null);renderSidebar();renderHeader();renderControls();renderContent();
  return refreshDetail();
}
async function chooseGroup(id,manual=false,route=state.lane) {
  if(manual){state.follow=false;$('#follow-latest').checked=false;}
  const group=state.runs.find(r=>r.id===id),lane=group?.lanes?.find(l=>l.route===route)||group?.lanes?.[0];if(!lane)return;
  if(state.pending?.runId===lane.id)return;
  await navigateTo({group:id,lane:lane.route,runId:lane.id,round:null});
}
async function refreshDetail({background=false,force=false}={}) {
  if(background&&state.pending)return;
  const target=state.pending||{group:state.group,lane:state.lane,runId:state.runId,round:state.follow?null:state.round};if(!target.runId)return;
  const record=state.runs.find(run=>run.id===target.group)?.lanes?.find(lane=>lane.id===target.runId);
  if(record?.controlOnly){
    ++state.detailToken;
    Object.assign(state,{data:null,pending:null,round:null,lastRead:state.controlRead/1000});
    setError(null);renderSidebar();renderHeader();renderContent();
    $content.removeAttribute('aria-busy');
    window.__monitorReady=true;
    return;
  }
  const active=state.data?.process_live||['running','starting','stopping','resuming'].includes(invocationState(selectedInvocation()));
  if(background&&!force&&!active&&Date.now()-state.detailRefreshAt<30000)return;
  const token=++state.detailToken;$content.setAttribute('aria-busy','true');
  try{
    const data=await fetchDetail(target);if(token!==state.detailToken)return;
    const changed=state.runId!==target.runId||state.round!==data.selected_round;if(changed)rememberChoice();
    Object.assign(state,{group:target.group,lane:target.lane,runId:target.runId,pending:null,data,round:data.selected_round,lastRead:typeof data.checked_at==='number'?data.checked_at:(Date.parse(data.checked_at)/1000||Date.now()/1000),detailRefreshAt:Date.now(),loaded:true});
    if(changed){++state.comparisonToken;restoreChoice();restoreComparisonSnapshot();}
    setError(null);renderSidebar();renderHeader();renderContent();window.__monitorReady=true;warmNearby();
  }catch(error){if(token!==state.detailToken)return;state.pending=null;setError(error.message);if(!state.data)$content.replaceChildren(empty('This run is temporarily unavailable',error.message+'. Select another run or refresh.'));window.__monitorReady=true;}
  finally{if(token===state.detailToken)$content.setAttribute('aria-busy','false');}
}
async function refreshControl() {if(typeof window.bioalgo.control!=='function'){state.controlError='Control is unavailable in this installation';renderControls();return;}try{const c=await window.bioalgo.control({action:'status'});if(c.ok===false||c.status==='rejected')throw new Error(c.error?.message||c.message||'Cannot read server control state');state.control=c;state.controlError=c.observation_warning||null;state.controlRead=Date.now();if(state.pendingCommand&&!state.controlBusy&&Date.now()-state.commandQueryAt>15000)await queryPendingCommand(false);}catch(error){state.controlError=error.message;}renderControls();renderLiveProgress();}
function mergeControlRuns(runs, controls) {
  const listMayBeTruncated = runs.length >= 80;
  for (const control of controls) {
    let group = runs.find(run => run.id === control.group_id);
    if (!group) {
      group = {id:control.group_id, updated:new Date(control.created_at).getTime()/1000, lanes:[]};
      runs.push(group);
    }
    group.workflowState = control.state;
    group.status = control.state;
    group.label = control.label || group.label;
    for (const id of Object.values(control.run_ids || {})) {
      if (group.lanes.some(lane => lane.id === id)) continue;
      const route = ['parent','denovo'].find(route => id === control.group_id+'-'+route);
      if (route) group.lanes.push({id,route,controlOnly:!listMayBeTruncated});
    }
  }
}

function laneResultLine(record, control, detail) {
  const route = record.route;
  const label = route === 'parent' ? 'Parent track' : 'De novo track';
  const lane = control?.lanes?.[route];
  const selected = detail?.run_id === record.id ? detail : null;
  const raw = record.status ? record : selected?.status || {};
  const archive = !record.controlOnly && (!raw.run_id || raw.run_id === record.id) ? raw : {};
  const status = archive.status && archive.status !== 'unknown' ? archive.status : lane?.result_status;
  const count = archive.measured_candidate_count;
  const hasCount = Number.isSafeInteger(count) && count >= 0;
  const stage = archive.failed_stage || control?.current_stage?.[route] || lane?.stage ||
    selected?.activity?.stage;
  const terminal = ['completed','failed'].includes(control?.state);
  const scientific = {
    qualified:'Qualified', not_qualified:'Not qualified', blocked:'Research blocked',
    interrupted:'Research interrupted', running: terminal ? 'Terminal record missing' : 'Research in progress'
  }[status] || 'Scientific result unconfirmed';
  let next = '';
  if (status === 'blocked') next = hasCount && count > 0 ? 'Review measurements and blocker' : 'Inspect blocked stage';
  else if (status === 'not_qualified') next = count === 0 ? 'Inspect submission or review' : 'Review results and failed checks';
  else if (status === 'qualified') next = 'View qualification artifacts';
  else if (terminal) next = 'Review terminal logs';
  const parts = [label+' · '+scientific, hasCount ? 'Measured '+count+' candidates' : 'Measured count unavailable'];
  if (stage) parts.push((archive.failed_stage ? 'Interrupted at ' : 'Last stage ')+stageName(stage));
  if (next) parts.push(next);
  return {text:parts.join(' ｜ '), detail:[stage,archive.category,archive.reason].filter(Boolean).join(' · ')};
}

async function refresh(force=false) {if(state.refreshing)return;const refreshToken=++state.refreshToken;state.refreshing=true;$('#refresh').disabled=true;try{if(!state.controlPolling&&Date.now()-(state.controlAttempt||0)>30000){state.controlPolling=true;state.controlAttempt=Date.now();refreshControl().finally(()=>state.controlPolling=false);}const [runsResult]=await Promise.allSettled([request({action:'runs'})]);if(refreshToken!==state.refreshToken)return;if(runsResult.status==='rejected')throw runsResult.reason;state.runs=runsResult.value.runs||[];mergeControlRuns(state.runs,invocations());state.runs.sort((a,b)=>(b.updated||0)-(a.updated||0));renderSidebar();renderControls();const selected=state.pending?.group||state.group;if(!selected||(state.follow&&state.runs[0]?.id!==selected))await chooseGroup(state.runs[0]?.id);else await refreshDetail({background:true,force});if(!state.runs.length&&!state.data){setError(null);$content.replaceChildren(empty('Start your next experiment','Choose New run, a route and a round limit. Results remain available when the run ends.'));window.__monitorReady=true;}}catch(error){setError(error.message);if(!state.data)$content.replaceChildren(empty('Cannot connect to server','Check SSH and network access, then refresh.'));window.__monitorReady=true;}finally{state.refreshing=false;$('#refresh').disabled=false;}}
function invocations() {const c=state.control||{};return c.invocations||c.sessions||(c.current&&typeof c.current==='object'?[c.current]:[]);}
function invocationId(i) {return i?.invocation_id||i?.id;}
function invocationState(i) {return i?.state||i?.status||'unknown';}
function selectedInvocation() {const all=invocations();return all.find(i=>i.group_id===(state.pending?.group||state.group)||i.run_id===state.runId||(Array.isArray(i.run_ids)?i.run_ids:Object.values(i.run_ids||{})).includes(state.runId))||(!state.group?(all.find(i=>invocationId(i)===(state.control?.current_id||state.control?.current))||all.find(i=>['running','starting','paused','stopped','stopping','resuming'].includes(invocationState(i)))||all[0]):null);}
function controlAvailable() {return !!state.control&&!state.controlError&&Date.now()-state.controlRead<180000&&!state.controlBusy&&!state.pendingCommand;}
function can(i,action) {if(action==='resume'&&i&&(!pauseControl.info(i).valid||(!pauseControl.info(i).legacy&&pauseControl.info(i).hardBlockers.length)))return false;if(!i||!controlAvailable()||state.control.capabilities?.[action]!==true)return false;const declared=i['can_'+action]??i.capabilities?.[action]??i.actions?.includes?.(action);if(typeof declared==='boolean')return declared;const s=invocationState(i);return action==='stop'?['running','starting','resuming'].includes(s):action==='resume'?['paused','stopped'].includes(s)&&i.resumable===true:action==='reset'?['paused','stopped','completed','failed','cancelled','blocked'].includes(s):false;}
function renderControls() {const bar=$('#control-bar');if(!bar)return;const i=selectedInvocation(),s=invocationState(i),caps=state.control?.capabilities||{};const group=state.runs.find(run=>run.id===(i?.group_id||state.group));
  const summaries=(group?.lanes||[]).map(record=>laneResultLine(record,i,state.data));
  const key=JSON.stringify([summaries,i,caps,controlAvailable(),state.controlError,state.controlBusy,state.pendingCommand,state.queryingCommand,state.group]);if(key===state.controlRenderKey)return;state.controlRenderKey=key;const description=el('div','control-description');description.append(el('span','dot'+(['running','resuming'].includes(s)?' online':['failed','blocked'].includes(s)?' failed':'')));const text=el('div'),unavailable=!caps.start&&!caps.stop&&!caps.resume&&!caps.reset;append(text,el('b','',state.pendingCommand?'Command outcome unknown':state.controlBusy?'Submitting command…':state.controlError||unavailable?'Run controls unavailable':i?(pauseControl.describe(i).title||('Workflow '+statusLabel(s))):state.group?'Historical run · read only':'Ready for a new run'),el('small','',state.pendingCommand?'Confirm the command outcome before taking another action.':state.controlError||unavailable?(state.controlError||caps.message||caps.reason||'Reading server capabilities'):i?(i.label||invocationId(i))+' · '+(i.options?.max_rounds||i.max_rounds||'—')+' round limit · stops after this batch'+(i.model_config?' · '+i.model_config.api_profile+' / '+(i.model_config.secondary_model?'Primary '+i.model_config.model+' · max / Secondary '+i.model_config.secondary_model+' · max':i.model_config.model):''):'Stops after this batch; no automatic new batch.'));for(const summary of summaries){
    const line=el('small','lane-outcome',summary.text);
    if(summary.detail) line.title=summary.detail;
    text.append(line);
  }
  if(i&&!['completed','failed'].includes(s)&&pauseControl.describe(i).note)text.append(el('small','pause-reason',pauseControl.describe(i).note));description.append(text);const actions=el('div','control-actions');if(state.pendingCommand){const b=button('Check command outcome','primary subtle',()=>queryPendingCommand(true));b.id='control-command-status';b.disabled=state.queryingCommand||state.controlBusy;actions.append(b);}else if(i){for(const [action,label,cls]of [['stop','■ Pause',''],['resume','▶ Resume','primary subtle'],['reset','Reset','danger-quiet']]){const b=button(label,cls,()=>openControlDialog(action,i));b.id='control-'+action;b.disabled=!can(i,action);b.title=!can(i,action)?(caps[action]!==true?caps.message||caps.reason||'Server does not support this action':'Action unavailable in the current state'):action==='reset'?'Delete all results and history for this invocation':'';actions.append(b);}}else{const b=button('▶ New run','primary',()=>openControlDialog('start'));b.disabled=!controlAvailable()||caps.start!==true;actions.append(b);}bar.replaceChildren(description,actions);$('#new-invocation').disabled=!controlAvailable()||caps.start!==true;}
function field(label,node,help) {const wrapper=el('label','form-field');append(wrapper,el('span','',label),node,help?el('small','',help):null);return wrapper;}

function validModel(value) { return /^[A-Za-z0-9][A-Za-z0-9_./:+-]{0,199}$/.test(value.trim()); }

function mountModelSelection(body) {
  const box = el('div', 'model-selection'), api = el('select'), choices = el('datalist');
  const primary = el('input'), secondary = el('input'), note = el('p', 'note');
  api.id = 'start-api-profile';
  choices.id = 'start-model-list';
  primary.id = 'start-model';
  secondary.id = 'start-secondary-model';
  function update() {
    $('#dialog-submit').disabled = !api.value || !validModel(primary.value) || !validModel(secondary.value) || state.controlBusy;
  }
  for (const input of [primary, secondary]) {
    input.setAttribute('list', choices.id);
    input.maxLength = 200;
    input.addEventListener('input', update);
  }
  let generation = 0;
  async function refresh() {
    const token = ++generation;
    choices.replaceChildren();
    try {
      const catalog = await window.bioalgo.control({action:'model_catalog', api_profile:api.value});
      if (!box.isConnected || token !== generation) return;
      const row = catalog.profiles.find(p => p.id === api.value);
      for (const id of row.models) { const opt = el('option'); opt.value = id; choices.append(opt); }
      note.textContent = row.message;
    } catch { if (box.isConnected && token === generation) note.textContent = 'Enter a model ID manually if needed.'; }
  }
  api.addEventListener('change', refresh);
  append(box,field('API profile',api),field('Primary model · max',primary,'Research, plan and code review, metrics and image analysis'),
    field('Secondary model · max',secondary,'Code implementation and capability checks. Figures use deterministic rendering.'),choices,button('Refresh model list','subtle',refresh),note);
  body.append(box); api.disabled = true; update();
  window.bioalgo.control({action:'model_catalog'}).then(catalog => {
    if (!box.isConnected) return;
    for (const row of catalog.profiles) { const opt = el('option','',row.label); opt.value = row.id; api.append(opt); }
    api.value = catalog.default.api_profile;
    primary.value = catalog.default.model;
    secondary.value = catalog.default.secondary_model || '';
    api.disabled = false; update(); refresh();
  }).catch(() => { if (box.isConnected) note.textContent = 'Could not read the API profile. Reopen this dialog.'; });
}

function openControlDialog(action,i=null) {if(state.controlBusy)return;state.dialogAction=action;state.dialogInvocation=i?JSON.parse(JSON.stringify(i)):null;const body=$('#dialog-body');body.replaceChildren();$('#dialog-error').hidden=true;$('#dialog-submit').disabled=false;$('#dialog-submit').className=action==='reset'?'danger':'primary';const headings={start:'Start a new run',stop:'Pause this run',resume:'Resume this run',reset:'Reset this run'};body.append(el('h2','',headings[action]));body.firstChild.id='dialog-title';if(action==='start'){body.append(el('p','dialog-intro','Generate CNA and subclone WGD outputs. Joint or staged inference is supported. The run stops after this batch.'));const label=el('input');label.id='start-label';label.maxLength=80;label.placeholder='e.g. CNA + WGD research';const rounds=el('input');rounds.id='start-rounds';rounds.type='number';rounds.min='1';rounds.max=String(state.control?.limits?.max_rounds||5);rounds.value=String(state.control?.defaults?.max_rounds||5);const route=el('select');route.id='start-route';for(const [v,t]of [['dual','Dual · parent refinement + de novo design'],['parent','Parent refinement'],['denovo','De novo design']]){if(!(state.control?.capabilities?.supported_routes||state.control?.capabilities?.routes||['dual']).includes(v))continue;const o=el('option','',t);o.value=v;route.append(o);}append(body,field('Run name (optional)',label),field('Route',route),field('Round limit',rounds,'This limit applies to each route. Paused work can be resumed.'));const profile=state.control?.profile||state.control?.defaults?.profile;if(profile)body.append(el('p','note','Server configuration: '+(profile.label||profile.name||String(profile))));$('#dialog-submit').textContent='Start run';mountModelSelection(body);}else{body.append(el('p','dialog-identity',i.label||invocationId(i)),el('code','dialog-run-id',invocationId(i)));if(action==='reset'){body.append(el('p','dialog-intro','Permanently delete this invocation, its generated results and recovery history. This cannot be undone.'),el('p','dialog-scope','Only this invocation is deleted. Shared data, CopyKAT baselines and other runs are retained.'));const check=el('input');check.type='checkbox';check.id='reset-confirm';const label=el('label','reset-confirm');append(label,check,el('span','','I confirm permanent deletion of this invocation'));body.append(label);$('#dialog-submit').disabled=true;check.addEventListener('change',()=>$('#dialog-submit').disabled=!check.checked);$('#dialog-submit').textContent='Delete and reset';}else{body.append(el('p','dialog-intro',action==='stop'?'Pauses at a safe stage boundary. Work continues until that boundary. The process and results are retained; recovery requires the server process to remain alive.':'Continue the same route and round limit from the retained server state. Completed measurements and artifacts are preserved.'));$('#dialog-submit').textContent=action==='stop'?'Pause and retain progress':'Resume run';}}if(action==='resume')mountPauseResume(body,state.dialogInvocation);$('#control-dialog').showModal();}

const COMMAND_KEY='bioalgo-studio-pending-command-v2';

function mountPauseResume(body, invocation) {
  const p = pauseControl.info(invocation);
  if (p.legacy) { body.append(el('p','note',pauseControl.describe(invocation).note)); return; }
  if (!p.valid || p.hardBlockers.length) { body.append(el('p','dialog-error','Server has not confirmed a resumable state. Close and refresh.')); $('#dialog-submit').disabled=true; return; }
  body.append(el('p','note','Resume after the relay reconnects. Reconnection does not automatically resume work. Consumed requests remain charged.'));
  if (p.manual) body.append(el('p','note','Resuming also releases your manual pause.'));
  if (!p.unknownIds.length) return;
  body.append(el('p','dialog-intro','These requests may have reached the model service, but their outcomes are unknown. Resuming may repeat requests and incur additional charges.'));
  const list=el('ul','unknown-requests');
  for(const id of p.unknownIds) { const item=el('li'); item.append(el('code','',id)); list.append(item); }
  body.append(list);
  const check=el('input');check.type='checkbox';check.id='resume-unknown-confirm';
  const label=el('label','reset-confirm');append(label,check,el('span','','I acknowledge possible repeated requests and charges and want to resume.'));body.append(label);
  $('#dialog-submit').disabled=true;
  check.addEventListener('change',()=>$('#dialog-submit').disabled=!check.checked||state.controlBusy);
}

function savePendingCommand(input) {state.pendingCommand=input;try{if(input)localStorage.setItem(COMMAND_KEY,JSON.stringify(input));else localStorage.removeItem(COMMAND_KEY);}catch{}renderControls();}
try {const p=JSON.parse(localStorage.getItem(COMMAND_KEY)||'null');if(p?.request_id&&['start','stop','resume','reset'].includes(p.action))state.pendingCommand=p;} catch {}
function clearInvocationView() {++state.cacheEpoch;state.detailCache.clear();state.detailReads.clear();state.comparisonCache.clear();clearTimeout(state.prefetchTimer);state.prefetching=false;const oldGroup=state.group,oldId=invocationId(selectedInvocation());++state.refreshToken;state.runs=state.runs.filter(r=>r.id!==oldGroup);if(state.control?.invocations)state.control.invocations=state.control.invocations.filter(i=>invocationId(i)!==oldId);++state.detailToken;++state.comparisonToken;++state.contentToken;++state.figureGeneration;Object.assign(state,{data:null,runId:null,group:null,round:null,pending:null,comparisons:null,comparisonKey:null,comparisonLoading:false,artifact:null,artifactValue:null,artifactKey:null,figure:null,lastRead:0,comparatorIds:[]});state.images.clear();state.choices.clear();state.positions.clear();state.resultQueries={};state.codeQueries={};savePreferences();$content.replaceChildren(empty('Invocation reset','You can start a new run.'));}
async function acceptCommandResult(input,result) {
  if(result.status==='rejected'||result.ok===false){savePendingCommand(null);toast(result.error?.message||result.message||'Server rejected the command');return false;}
  const success=['succeeded','completed'].includes(result.status||result.outcome);
  if(!success||(input.action==='reset'&&result.reset_complete!==true)){toast(result.message||'Outcome unknown. Check command status first.');return false;}
  savePendingCommand(null);
  if(input.action==='reset')clearInvocationView();
  if(input.action==='start'){state.follow=true;$('#follow-latest').checked=true;state.group=null;state.pending=null;}
  toast(result.message||({start:'Server accepted the start request',stop:'Pause accepted; waiting for a safe boundary',resume:'Resume accepted',reset:'Invocation reset'}[input.action]));
  return true;
}
async function queryPendingCommand(showMessage=false) {
  const pending=state.pendingCommand;if(!pending||state.queryingCommand||state.controlBusy)return;
  state.queryingCommand=true;state.commandQueryAt=Date.now();renderControls();
  try{
    const result=await window.bioalgo.control({action:'command_status',request_id:pending.request_id});
    if(state.pendingCommand?.request_id!==pending.request_id)return;
    const status=result.command_status;
    if(status==='forgotten_after_reset'&&result.reset_complete===true){savePendingCommand(null);clearInvocationView();toast('Server confirmed the reset');}
    else if(status==='not_found'){savePendingCommand(null);toast('Server has no record of this command. It may be submitted again.');}
    else if(status==='succeeded'||status==='rejected'){await acceptCommandResult(pending,result.result||{status});}
    else if(showMessage)toast(result.error?.message||'Command outcome is not yet confirmed. Check again shortly.');
  }catch(error){if(showMessage)toast('Query failed: '+error.message);}
  finally{state.queryingCommand=false;renderControls();}
}
$('#control-form').addEventListener('submit',async e=>{
  e.preventDefault();if(state.controlBusy||state.pendingCommand)return;
  const action=state.dialogAction,input={action,request_id:crypto.randomUUID()};
  if(action==='start'){const rounds=Number($('#start-rounds').value),limit=Number($('#start-rounds').max);if(!Number.isInteger(rounds)||rounds<1||rounds>limit){$('#dialog-error').textContent='Round limit must be 1–'+limit+' (integer)';$('#dialog-error').hidden=false;return;}input.options={max_rounds:rounds,route:$('#start-route').value,label:$('#start-label').value.trim()};const model=$('#start-model').value.trim(),secondary_model=$('#start-secondary-model').value.trim();const api=$('#start-api-profile')?.value;if(!api||!validModel(model)||!validModel(secondary_model)){$('#dialog-error').textContent='Select an API profile and a valid model ID';$('#dialog-error').hidden=false;return;}Object.assign(input.options,{api_profile:api,model,secondary_model});}
  else{input.invocation_id=invocationId(state.dialogInvocation);if(action==='reset'&&!$('#reset-confirm').checked)return;}
  if(action==='resume') {
    try {
      const current=state.control?.invocations?.find(i=>invocationId(i)===input.invocation_id);
      Object.assign(input,pauseControl.resumeFields(state.dialogInvocation,current,$('#resume-unknown-confirm')?.checked===true));
    } catch(error) { $('#dialog-error').textContent=error.message;$('#dialog-error').hidden=false;return; }
  }
  state.controlBusy=true;savePendingCommand(input);$('#dialog-submit').disabled=true;$('#dialog-cancel').disabled=true;
  try{const result=await window.bioalgo.control(input);$('#control-dialog').close();await acceptCommandResult(input,result);}
  catch(error){$('#control-dialog').close();toast('Connection interrupted; outcome unknown: '+error.message);}
  finally{state.controlBusy=false;$('#dialog-submit').disabled=false;$('#dialog-cancel').disabled=false;renderControls();}
  await refresh();
});

$('#dialog-cancel').addEventListener('click',()=>$('#control-dialog').close());$('#control-dialog').addEventListener('cancel',e=>{if(state.controlBusy)e.preventDefault();});$('#new-invocation').addEventListener('click',()=>openControlDialog('start'));
function panel(title,sub) {const n=el('section','panel'),head=el('div','panel-heading'),body=el('div','panel-body');append(head,el('span','',title),el('small','',sub));append(n,head,body);return {node:n,body};}
function metricCard(label,number,foot,suffix) {const n=el('div','metric-card'),v=el('div','metric-value',number);if(suffix)v.append(el('small','',suffix));return append(n,el('div','metric-label',label),v,el('div','metric-foot',foot));}

function roleLabel(role) {return ({experiment_manager:'Research & planning',code_reviewer:'Plan / code review',developer:'Code development',performance_analyst:'Metrics & image analysis',visualization_agent:'Legacy figure analysis',researcher:'Legacy literature research',literature_researcher:'Legacy literature research',idea_generator:'Legacy design'})[role]||role;}
function renderResearchEvidence(d) {
 const area=panel('Round decision & evidence','Selection follows fixed measured criteria');area.node.classList.add('section-gap');
 const row=d.round_decision, v=d.vision_input, kb=d.knowledge_snapshot;
 if(row){
  const actions={retain_improved_version:'Retain improved version',retain_initial_version:'Retain initial valid version',retain_initial_for_repair:'Retain initial implementation for repair',keep_incumbent_unmeasured_attempt:'Incomplete measurement; retain incumbent',rollback_engineering_failure:'Engineering failure; roll back',rollback_lower_search_merit:'Lower search merit; roll back',keep_incumbent_no_strict_gain:'No strict gain; retain incumbent',qualified_delivery:'Qualified delivery'};
  const start=row.starting_point||{}, decision=row.decision||{}, measure=row.measurements||{}, hypothesis=row.hypothesis_assessment||{};
  for(const [label,text] of [
   ['Starting version',(start.selected_parent?.candidate_id||'No parent')+'; previous incumbent '+(start.pre_round_incumbent?.candidate_id||'Not established')],
   ['Change',row.change?.proposal_excerpt||'No change description recorded'],
   ['Observed effect',measure.status==='measured'?'Measured; engineering checks '+(measure.correctness||'Unknown'):'Unmeasured or incomplete'],
   ['Hypothesis',hypothesis.hypothesis||'No hypothesis recorded'],
   ['Retain / roll back',(actions[decision.action]||decision.action||'Not recorded')+'; retained version '+(decision.retained_version?.candidate_id||'Not established')],
   ['Next step',decision.continuation==='stop_qualified'?'Qualified; batch ends':decision.continuation==='stop_consumed_qualification'?'Qualification data consumed; batch ends':'Continue within the remaining rounds, with a specific repair or new evidence.']]) {
    const item=el('div','decision-row');append(item,el('b','',label),el('p','proposal-text',text));area.body.append(item);
  }
  area.body.append(el('p','note','Read the analysis report for the hypothesis assessment. Metrics need not improve each round. Full diffs and failure records are under Code & reports.'));
 }else area.body.append(el('p','note','No decision has been recorded for this round.'));
 const labels={submitted_with_response:'Images submitted; model response received',prepared:'Images prepared; no completion receipt',delivery_not_confirmed:'Image delivery unconfirmed',no_available_images:'No images available'};
 area.body.append(el('p','',v?(labels[v.status]||'Image status: '+v.status)+'; selected '+(v.images?.length||0)+' / '+(v.available_images??'—')+' images':'No image-input receipt; model image access is unconfirmed.'));
 area.body.append(el('p','note','Figures support diagnosis. Complete measured metrics determine selection and acceptance.'));
 area.body.append(el('p','',kb?'Knowledge snapshot sealed. Sources and integrity records are under Code & reports.':'No knowledge snapshot receipt was recorded.'));
 $content.append(area.node);
}

function renderOverview() {const d=state.data,r=selectedRound(),paused=invocationState(selectedInvocation())==='stopped',live=(selectedInvocation()?.lanes?.[state.lane]?.live??d.process_live)&&!paused,s=paused?'paused':d.status?.status||'unknown';const hero=el('div','hero '+(live?'running':''));const copy=el('div','hero-text');append(copy,el('h2','',live?'Research in progress':s==='not_qualified'?'This route did not qualify':s==='qualified'?'Candidate qualified':s==='completed'?'Batch completed':statusLabel(s)),el('p','',paused?(pauseControl.info(selectedInvocation()).legacy?'Paused at a stage boundary. Resume remaining work or reset the invocation.':'Paused at a safe checkpoint. Resume after reconnecting; completed artifacts are preserved.'):d.status?.reason||'Execution status and scientific acceptance are recorded separately. The batch stops at its round limit.'));append(hero,el('div','hero-symbol',live?'↗':'◈'),copy,badge(statusLabel(s),statTone(s)));$content.append(hero);const real=d.main_real||r?.main_real||{},cand=real.candidate||{},base=real.CopyKAT||{};const cards=el('div','metric-grid');append(cards,metricCard('Equal-patient PCC',value(cand.PCC),'CopyKAT '+value(base.PCC)+' · Δ '+signed(delta(cand.PCC,base.PCC))),metricCard('Macro AUC',value(cand.Macro_AUC),'CopyKAT '+value(base.Macro_AUC)+' · Δ '+signed(delta(cand.Macro_AUC,base.Macro_AUC))),metricCard('Acceptance checks',r?String(r.checks_passed):'—',r?.qualified?'Formal result: qualified':'Passed checks alone do not imply qualification',r?'/ '+r.checks_total:''),metricCard('Measured candidates',Number.isSafeInteger(d.status?.measured_candidate_count)&&d.status.measured_candidate_count>=0?String(d.status.measured_candidate_count):'—','Viewing: '+roundLabel(state.round),' candidates'));$content.append(cards);renderWgdOverview(d);renderResearchEvidence(d);const grid=el('div','overview-grid'),stages=panel('Activity & roles','Latest server records');stages.body.classList.add('timeline');for(const stage of (d.stages||[]).slice(-12).reverse()){const row=el('div','timeline-item'),text=el('div','timeline-copy');append(text,el('b','',stageName(stage.name)),el('small','',stage.subagent?roleLabel(stage.subagent)+' · '+stage.name:stage.name));if(stage.reason)text.append(el('small','stage-reason',stage.reason));append(row,el('span','timeline-marker '+stage.status,stage.status==='completed'?'✓':stage.status==='failed'?'!':'·'),text,el('span','timeline-time',clock(stage.updated||stage.started)));stages.body.append(row);}if(!d.stages?.length)stages.body.append(el('p','note','No stage records yet.'));const right=el('div'),rounds=panel('Candidate rounds','Select a round to inspect');for(const round of [...d.rounds].reverse().slice(0,8)){const b=button('','round-card'+(round.id===state.round?' selected':''),()=>selectRound(round.id));append(b,el('span','',roundLabel(round.id)),el('strong','',value(round.main_real?.candidate?.PCC)),badge(round.qualified?'Qualified':round.measured?'Measured':'Incomplete',round.qualified?'good':'neutral'));b.title='Equal-patient PCC; inspect this candidate';rounds.body.append(b);}const checks=panel('Checks still to pass',roundLabel(state.round));checks.node.classList.add('section-gap');const list=el('div','checks-list');for(const[k,v]of Object.entries(d.checks||{}).filter(([,v])=>v!==true)){append(list,append(el('div','check-row'),el('span','check-dot',v===false?'×':'?'),el('code','',k)));}if(!list.children.length)list.append(el('div','note',r?.checks_total?'All recorded checks passed. Refer to the formal qualification result.':'Checks appear after measurement.'));checks.body.append(list);append(right,rounds.node,checks.node);append(grid,stages.node,right);$content.append(grid);if(d.proposal){const p=panel('Experimental hypothesis','Parent candidate '+(r?.parent_id||'—'));p.node.classList.add('section-gap');append(p.body,el('div','proposal-title',d.proposal.action||'Experiment plan'),el('p','proposal-text',d.proposal.hypothesis||''),el('div','note','Expected observation: '+(d.proposal.expected_observation||'Not recorded')));$content.append(p.node);}const shortcuts=el('div','overview-shortcuts');append(shortcuts,button('Compare metrics →','',()=>setTab('results')),button('Explore figures →','',()=>setTab('figures')));$content.append(shortcuts,el('div','note','Metrics use the full scored domain; figures may be sampled. P2/P5/P9 FACETS references are provisional. Development data is not independent patient validation.'));}
function codeLine(text) {
  const line=el('div','code-line');if(text.trimStart().startsWith('#')){line.classList.add('comment');line.textContent=text||' ';return line;}
  const pattern=/("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|\b(?:def|class|return|import|from|as|if|elif|else|for|while|in|not|and|or|with|try|except|raise|assert|None|True|False|lambda|yield|pass|break|continue)\b|\b\d+(?:\.\d+)?\b)/g;
  let start=0;for(const match of text.matchAll(pattern)){line.append(document.createTextNode(text.slice(start,match.index)));const cls=/^["']/.test(match[0])?'syntax-string':/^\d/.test(match[0])?'syntax-number':'syntax-keyword';line.append(el('span',cls,match[0]));start=match.index+match[0].length;}line.append(document.createTextNode(text.slice(start)||(!text?' ':'')));return line;
}
function highlightCode(frame, query, scroll=false) {
  const q=query.toLowerCase();let first;for(const row of $$('.code-line',frame)){const found=!!q&&row.textContent.toLowerCase().includes(q);row.classList.toggle('found',found);if(found&&!first)first=row;}if(scroll)first?.scrollIntoView({block:'center'});
}
function displayCode(item, artifact, frame, meta, query) {
  const lines=el('div','code-lines');let text=artifact.text||'';if(item.path.endsWith('.json')){try{text=JSON.stringify(JSON.parse(text),null,2);}catch{}}
  for(const line of text.split('\n'))lines.append(codeLine(line));frame.replaceChildren(lines);meta.replaceChildren(el('span','',size(artifact.bytes)+' · SHA256 '+artifact.sha256.slice(0,20)),badge(artifact.verified?'SHA-256 verified':'Current file snapshot',artifact.verified?'good':'neutral'));highlightCode(frame,query);
}
async function loadCode(item, frame, meta, search, token) {
  const key=artifactKey(item),positionKey=state.renderedKey,cached=state.artifactKey===key?state.artifactValue:null;
  if(cached)displayCode(item,cached,frame,meta,search.value);else frame.replaceChildren(el('div','empty-state','Reading artifact…'));
  if(cached?.verified&&item.expected_sha256)return;
  window.__monitorBusy=true;
  try{const artifact=await request(artifactRequest(item));if(token!==state.contentToken||key!==artifactKey(item))return;state.artifactValue=artifact;state.artifactKey=key;displayCode(item,artifact,frame,meta,search.value);restorePosition(positionKey);}
  catch(error){if(token===state.contentToken){if(cached)meta.append(badge('Read failed; keeping last snapshot: '+error.message,'warn'));else frame.replaceChildren(empty('Artifact unavailable',error.message));}}
  finally{if(token===state.contentToken)window.__monitorBusy=false;}
}
function renderCode(token) {
  const artifacts=state.data.artifacts;if(!artifacts.length){$content.append(empty('No candidate artifacts yet','Candidate code, design and analysis reports will appear after development.'));return;}
  if(!artifacts.some(a=>a.path===state.artifact))state.artifact=artifacts.find(a=>a.kind==='code')?.path||artifacts[0].path;
  const chosen=artifacts.find(a=>a.path===state.artifact),toolbar=el('div','artifact-toolbar'),select=el('select');select.setAttribute('aria-label','Select code or report');
  for(const item of artifacts){const o=el('option','',(kindNames[item.kind]||item.kind)+' / '+item.name);o.value=item.path;select.append(o);}select.value=state.artifact;select.addEventListener('change',()=>{state.artifact=select.value;renderContent();});
  const key=artifactKey(chosen),search=el('input');search.placeholder='Search this file';search.setAttribute('aria-label','Search this file');search.id='code-search';search.value=state.codeQueries[key]||'';
  append(toolbar,select,search,button('Copy','',async()=>{try{if(state.artifactKey===key&&state.artifactValue?.text){await window.bioalgo.copy(state.artifactValue.text);toast('File content copied');}}catch(e){toast(e.message);}}),button('Save as…','',async()=>{try{if(await window.bioalgo.save(artifactRequest(chosen)))toast('Saved locally');}catch(e){toast(e.message);}}));
  const meta=el('div','artifact-meta');meta.append(el('span','',chosen.path));const frame=el('div','code-frame');search.addEventListener('input',()=>{state.codeQueries[key]=search.value;highlightCode(frame,search.value,true);});append($content,toolbar,meta,frame,el('div','note','Read-only server artifacts. Candidate code executes on the server.'));loadCode(chosen,frame,meta,search,token);
}

function localComparison() {const d=state.data;return {id:'current',role:'current',label:'Selected candidate · '+roundLabel(state.round),run_id:state.runId,round_id:state.round,candidate_id:state.round,main_real:d.main_real,wgd:d.wgd,wgd_real:d.wgd_real,cna_qualified:d.cna_qualified,tables:d.tables||{},case_metrics:d.case_metrics||[],figures:(d.figures||[]).map(f=>({...f,comparison_key:f.comparison_key||[state.runId,state.round,f.id||f.path].join('|')})),available:true};}
function comparisonItems() {return state.comparisons?.items?.length?state.comparisons.items:[localComparison()];}
function selectedComparators() {const all=comparisonItems();let selected=all.filter(x=>state.comparatorIds.includes(x.id));if(!selected.length){const first=all.find(x=>x.role==='current')||all[0];state.comparatorIds=first?[first.id]:[];selected=first?[first]:[];}return selected;}
async function loadComparisons() {const key=[state.runId,state.round].join('|');if(state.comparisonLoading||(state.comparisonKey===key&&Date.now()-state.comparisonRead<30000))return;const token=++state.comparisonToken,epoch=state.cacheEpoch;state.comparisonLoading=true;try{const result=await request({action:'comparisons',run_id:state.runId,round_id:state.round});if(epoch===state.cacheEpoch&&Array.isArray(result.items))rememberSnapshot(state.comparisonCache,key,{data:result,at:Date.now()},12);if(token!==state.comparisonToken)return;if(!Array.isArray(result.items))throw new Error('Comparison data is incomplete');state.comparisons=result;state.comparisonKey=key;state.comparisonRead=Date.now();state.comparisonError=null;selectedComparators();if(['results','figures'].includes(state.tab))renderContent();}catch(error){if(token!==state.comparisonToken)return;state.comparisonError=error.message;state.comparisonKey=key;state.comparisonRead=Date.now();if(['results','figures'].includes(state.tab))renderContent();}finally{if(token===state.comparisonToken)state.comparisonLoading=false;}}
function renderComparisonPicker() {const picker=el('section','comparison-picker');const top=el('div','comparison-heading');const title=el('div');append(title,el('strong','','Compare candidates'),el('span','',state.split?'Select up to 3 candidates to compare':'Select a candidate to view its metrics and figures'));const mode=el('label','compare-mode');const toggle=el('input');toggle.type='checkbox';toggle.id='comparison-split';toggle.checked=state.split;toggle.addEventListener('change',()=>{state.split=toggle.checked;if(!state.split)state.comparatorIds=state.comparatorIds.slice(0,1);rememberChoice();renderContent();});append(mode,toggle,el('span','',state.tab==='figures'?'Side by side':'Multiple selection'));append(top,title,mode);picker.append(top);const selected=selectedComparators().map(x=>x.id),chips=el('div','comparison-options');const roles={current:'Current',seed:'Initial parent',previous:'Previous',baseline:'Baseline'};for(const item of comparisonItems()){const checked=selected.includes(item.id),b=button('','comparator'+(checked?' selected':''),()=>{if(state.split){if(checked){if(state.comparatorIds.length>1)state.comparatorIds=state.comparatorIds.filter(x=>x!==item.id);}else{if(state.comparatorIds.length>=3){toast('Select at most 3 candidates.');return;}state.comparatorIds.push(item.id);}}else state.comparatorIds=[item.id];rememberChoice();renderContent();});b.dataset.comparator=item.id;b.setAttribute('aria-pressed',String(checked));b.title=[item.candidate_id,item.reason].filter(Boolean).join(' · ');append(b,el('span','comparator-role',roles[item.role]||'Candidate'),el('strong','',item.label||item.candidate_id||item.id),el('span','comparator-check',checked?'✓':'+'));if(item.available===false)b.classList.add('unavailable');chips.append(b);}picker.append(chips);if(state.comparisonError)picker.append(el('div','compare-warning','Comparison read failed: '+state.comparisonError+'. The selected candidate is still available.'));else if(state.comparisonLoading&&!state.comparisons)picker.append(el('div','note','Reading previous rounds and the fixed baseline…'));if(state.tab==='results'&&selectedComparators().length>1&&selectedComparators().some(x=>x.comparability==='unverified'))picker.append(el('div','scope-note','Each round retains its original evaluation scope. Cross-round comparability is unverified; no cross-round deltas are computed.'));$content.append(picker);return selectedComparators();}
function metricValue(source,metric) {const m=source.main_real||{};return source.role==='baseline'?(m.CopyKAT?.[metric]??m.candidate?.[metric]??m[metric]):(m.candidate?.[metric]??m[metric]);}
function sourceRows(source) {if(state.table==='cases')return (source.case_metrics||[]).map(x=>({id:x.id,scope:[x.kind,x.reference_mode,x.truth_scope].filter(Boolean).join(' · '),candidate:Object.fromEntries(['PCC','Macro_AUC','Gain_AUC','Loss_AUC'].map(m=>[m,{value:x.metrics?.candidate?.[m]}])),baseline:Object.fromEntries(['PCC','Macro_AUC','Gain_AUC','Loss_AUC'].map(m=>[m,{value:x.metrics?.CopyKAT?.[m]}])),status:x.measurement_status}));return source.tables?.[state.table]||[];}
function cellValue(source,row,metric) {const val=source.role==='baseline'?row?.baseline?.[metric]??row?.candidate?.[metric]:row?.candidate?.[metric];return typeof val==='number'?{value:val}:val;}
function renderResults() {const sources=renderComparisonPicker();const toolbar=el('div','results-toolbar');for(const[key,label]of Object.entries(tableNames))toolbar.append(button(label,'pill'+(state.table===key?' active':''),()=>{state.table=key;savePreferences();renderContent();}));const search=el('input');search.placeholder='Filter patients or scenarios';search.setAttribute('aria-label','Filter results');search.value=state.resultQueries[state.table]||'';toolbar.append(search);$content.append(toolbar);if(state.table==='wgd'){renderWgdResults(sources);return;}const notes={patients:'Sections are aggregated within each patient. P2/P5/P9 use provisional FACETS references; P6 uses public bulk DNA.',sections:'Full-domain section scores. Multiple sections from one patient are not independent patients.',simulation:'Supplied-reference simulations. Denominators show defined / planned.',reference_free:'Reference-free simulations infer normal references after supplied labels are hidden.',supplemental:'Regional aggregates for supplemental patients. Repeated regions are not independent patients.',he:'Paired H&E ablation for the same candidate and inputs. This is not a CopyKAT comparison.',cases:'Case metrics from the full scored domain, not estimated from sampled images.'};$content.append(el('div','scope-note',notes[state.table]));if(state.table==='patients'){const summary=el('div','compare-summary');for(const source of sources){const p=el('div','compare-summary-card');append(p,el('div','',source.label),el('strong','',value(metricValue(source,'PCC'))),el('small','','Equal-patient PCC'),el('span','','Macro AUC  '+value(metricValue(source,'Macro_AUC'))));summary.append(p);}$content.append(summary);}const container=el('div','table-container');$content.append(container);const render=()=>{container.replaceChildren();const bySource=sources.map(source=>({source,rows:sourceRows(source)})),keys=new Map();for(const {rows}of bySource)for(const row of rows){const key=[row.id,row.scope||''].join('|');if(!keys.has(key))keys.set(key,row);}const rows=[...keys.entries()].filter(([,r])=>(r.id+' '+(r.scope||'')).toLowerCase().includes(search.value.trim().toLowerCase()));if(!rows.length){container.append(empty('No comparable data in this scope',sources.map(s=>s.reason).filter(Boolean).join('；')||'Choose another candidate or wait for measurement.'));return;}const table=el('table','metric-table comparison-table'),thead=el('thead'),heading=el('tr');for(const t of ['Patient / scenario','Candidate','PCC','Macro AUC','Gain AUC','Loss AUC'])heading.append(el('th','',t));thead.append(heading);table.append(thead);const tbody=el('tbody');for(const [key,reference]of rows){for(let ix=0;ix<bySource.length;ix++){const {source,rows:sourceData}=bySource[ix],row=sourceData.find(r=>[r.id,r.scope||''].join('|')===key),tr=el('tr','source-row'+(ix===0?' group-start':''));const identity=el('td','',ix===0?reference.id:'');if(ix===0){if(reference.provisional)identity.append(el('span','mini-tag','Provisional reference'));identity.title=reference.scope||'';if(reference.scope)identity.append(el('small','',reference.scope));}const label=el('td','source-name',source.label);if(!row)label.append(el('small','','No matching scored domain'));else if(row.status)label.append(el('small','',row.status));append(tr,identity,label);for(const metric of ['PCC','Macro_AUC','Gain_AUC','Loss_AUC']){const c=cellValue(source,row,metric),td=el('td','',value(c?.value));if(c?.planned!=null)td.append(el('small','',c.defined+'/'+c.planned+' defined'));if(state.table==='he'&&source.role!=='baseline')td.append(el('small','','Without H&E '+value(row?.baseline?.[metric]?.value)));tr.append(td);}tbody.append(tr);}}table.append(tbody);container.append(table);};search.addEventListener('input',()=>{state.resultQueries[state.table]=search.value;render();});render();$content.append(el('div','table-legend','— means unmeasured, unavailable or undefined, never zero. Only matching cases and scopes are grouped.'));}
function figureIdentity(f) {return f.comparison_key||[f.run_id||state.runId,f.round_id||state.round,f.id||f.path].join('|');}
function figureCatalog() {const catalog=new Map();for(const source of comparisonItems())for(const f of source.figures||[]){const key=figureIdentity(f);if(!catalog.has(key))catalog.set(key,{...f,key});}return [...catalog.values()];}
async function loadComparisonImage(source,item,container,info,token,generation) {const descriptor={...item,run_id:item.run_id||source.run_id,round_id:item.round_id||source.round_id};const key=artifactKey(descriptor);let artifact=state.images.get(key);window.__monitorBusy=true;try{if(!artifact){artifact=await request(artifactRequest(descriptor));state.images.set(key,artifact);while(state.images.size>12)state.images.delete(state.images.keys().next().value);}if(token!==state.contentToken||generation!==state.figureGeneration)return;const img=el('img');img.alt=(source.label||source.id)+' · '+(item.title||item.id);img.src='data:'+artifact.mime+';base64,'+artifact.data;await img.decode();if(token!==state.contentToken||generation!==state.figureGeneration)return;container.replaceChildren(img);info.textContent=size(artifact.bytes)+' · '+(artifact.verified?'Image SHA-256 verified':'Server file snapshot');restorePosition(state.renderedKey);}catch(error){if(token===state.contentToken&&generation===state.figureGeneration){container.replaceChildren(empty('Image unavailable',error.message));info.textContent='Image read failed';}}finally{if(token===state.contentToken&&generation===state.figureGeneration)window.__monitorBusy=false;}}
function renderContent() {capturePosition();const key=[state.runId,state.round,state.tab].join('|'),active=document.activeElement;const focus=key===state.renderedKey&&$content.contains(active)?{label:active.getAttribute('aria-label'),start:active.selectionStart,end:active.selectionEnd}:null;const token=++state.contentToken;state.renderedKey=key;window.__monitorBusy=false;$content.replaceChildren();for(const b of $$('.tabs button')){b.classList.toggle('active',b.dataset.tab===state.tab);b.setAttribute('aria-selected',String(b.dataset.tab===state.tab));}if(!state.data&&state.runs.find(run=>run.id===state.group)?.lanes?.some(lane=>lane.id===state.runId&&lane.controlOnly)){
    $content.append(empty('Workflow record only','No scientific artifacts recorded for this route. See the latest recorded stage above.'));
    return;
  }
  if(!state.data){$content.append(empty(state.pending?'Reading run…':'Waiting for server data',state.pending?'First access requires a server read. Previously viewed records switch immediately.':'Data appears after connection.'));return;}if(state.tab==='overview')renderOverview();else if(state.tab==='results')renderResults();else if(state.tab==='code')renderCode(token);else renderFigures(token);if(['results','figures'].includes(state.tab))loadComparisons();if(focus?.label){const input=$$('[aria-label]',$content).find(n=>n.getAttribute('aria-label')===focus.label);if(input){input.focus({preventScroll:true});if(input.setSelectionRange&&focus.start!=null)input.setSelectionRange(focus.start,focus.end);}}restorePosition(key);requestAnimationFrame(()=>{if(token===state.contentToken)restorePosition(key);});}
function setTab(tab) {state.tab=tab;savePreferences();renderContent();}
function selectRound(id) {state.follow=false;$('#follow-latest').checked=false;navigateTo({group:state.group,lane:state.lane,runId:state.runId,round:id});}
for(const b of $$('.tabs button'))b.addEventListener('click',()=>setTab(b.dataset.tab));$('#refresh').addEventListener('click',()=>{state.comparisonKey=null;refresh(true);});$('#run-search').addEventListener('input',renderSidebar);$('#lane-select').addEventListener('change',()=>chooseGroup(state.group,false,$('#lane-select').value));$('#round-select').addEventListener('change',()=>selectRound($('#round-select').value));$('#follow-latest').addEventListener('change',()=>{state.follow=$('#follow-latest').checked;if(state.follow){state.pending={group:state.group,lane:state.lane,runId:state.runId,round:null};++state.contentToken;refresh();}});document.addEventListener('keydown',e=>{if(e.ctrlKey&&e.key.toLowerCase()==='f'&&state.tab==='code'){e.preventDefault();$('#code-search')?.focus();}});
window.__monitorTestState=()=>({runId:state.runId,round:state.round,tab:state.tab,table:state.table,follow:state.follow,error:state.error,pending:state.pending,artifact:state.artifact,figure:state.figure,lastRead:state.lastRead,roundCount:state.data?.rounds.length,figureCount:state.data?.figures.length,codeChars:state.artifactValue?.text?.length||0,imageLoaded:!!$('.figure-image-wrap img')?.complete&&($('.figure-image-wrap img')?.naturalWidth||0)>0,tableRows:$$('.metric-table tbody tr').length,bodyScrollWidth:document.body.scrollWidth,bodyClientWidth:document.body.clientWidth,comparators:state.comparatorIds,split:state.split,controlBusy:state.controlBusy,controlError:state.controlError,invocationId:invocationId(selectedInvocation()),pendingCommand:state.pendingCommand,comparisonLoading:state.comparisonLoading,comparisonError:state.comparisonError,comparisonCount:state.comparisons?.items?.length||0,detailCacheSize:state.detailCache.size});



