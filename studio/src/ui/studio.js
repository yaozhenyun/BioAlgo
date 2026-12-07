
'use strict';
// Presentation-only layer. Campaign state and scientific artifacts remain read-only.
const studioLive = { lanes: new Map(), busy: false, last: 0 };
const gallery = { open:false, index:0, items:[], zoom:1, x:0, y:0, token:0, previousFocus:null, native:false, filter:'', type:'all' };
const stageSteps = [
 ['plan','Research & plan'],['build','Build'],['review','Review'],['cna','CNA simulation'],
 ['reference','Reference-free'],['real','Real data'],['wgd','Subclone WGD'],['reflect','Analyze & decide']
];
function stepFor(name='') {
 if (/^wgd-development-panel$|inputs|^capability$|^evidence$|^knowledge$|^semantic-input$/.test(name)) return -1;
 if (/analysis|figures|visualization|fixed-result|decision/.test(name)) return 7;
 if (/wgd/.test(name)) return 6;
 if (/supplemental|(?:^|-)real(?:$|-)/.test(name)) return 5;
 if (/reference-free/.test(name)) return 4;
 if (/development|semantics|ambiguity/.test(name)) return 3;
 if (/proposal-review|design-review/.test(name)) return 0;
 if (/review/.test(name)) return 2;
 if (/develop/.test(name)) return 1;
 if (/plan|ideas|research/.test(name)) return 0;
 return -1;
}
function duration(s) {if(!Number.isFinite(s))return '—';return s<60?Math.round(s)+'s':s<3600?Math.floor(s/60)+'m '+Math.round(s%60)+'s':(s/3600).toFixed(1)+'h';}
function routeTitle(route) {return route==='parent'?'Parent refinement':'De novo design';}
function renderHeader() {
 const group=state.runs.find(x=>x.id===state.group);
 $('#breadcrumb-run').textContent=state.group?routeTitle(state.lane):'Workspace';
 $('#run-title').textContent=group?.label||'Research workspace';
 $('#run-subtitle').textContent=state.group?shortRun(state.group)+' · '+routeTitle(state.lane):'A complete view of your algorithm research.';
 $('#lane-select').value=state.lane;
 for(const o of $('#lane-select').options)o.disabled=!!group&&!group.lanes?.some(l=>l.route===o.value);
 const rounds=$('#round-select');rounds.replaceChildren();
 for(const r of [...(state.data?.rounds||[])].reverse()){
  const o=el('option','',roundLabel(r.id)+(r.qualified?' · Qualified':!r.measured?' · In progress':''));o.value=r.id;rounds.append(o);
 }
 if(!rounds.children.length)rounds.append(appendOption('','No candidate yet'));
 rounds.value=state.round||'';
 $('#footer-path').textContent=state.runId||'Server-side execution';
 updateFreshness();renderLiveProgress();
}
function appendOption(v,label){const o=el('option','',label);o.value=v;return o;}
function svgEl(tag,attrs={},text){const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,String(v));if(text!=null)e.textContent=text;return e;}
function circuit(a,route) {
 const svg=svgEl('svg',{viewBox:'0 0 660 218',role:'img','aria-label':routeTitle(route)+' workflow: '+stageName(a.stage)});
 const current=stepFor(a.stage),done=new Set();const activeColor=!a.process_live&&['not_qualified','blocked','failed','interrupted'].includes(a.status)?'#c88b39':'#007aff';
 for(const s of a.round_stages||[])if(s.status==='completed')done.add(stepFor(s.name));
 const points=[[65,48],[240,48],[415,48],[590,48],[590,170],[415,170],[240,170],[65,170]];
 const paths=['M65 48H240','M240 48H415','M415 48H590','M590 48C650 48 650 170 590 170','M590 170H415','M415 170H240','M240 170H65','M65 170C5 170 5 48 65 48'];
 const frac=a.jobs?.total?Math.min(1,a.jobs.completed/a.jobs.total):null;
 const defs=svgEl('defs');const marker=svgEl('marker',{id:'direction-'+route,viewBox:'0 0 10 10',refX:5,refY:5,markerWidth:4,markerHeight:4,orient:'auto'});marker.append(svgEl('path',{d:'M0 0L10 5L0 10Z',fill:'#bac8da'}));defs.append(marker);svg.append(defs);
 paths.forEach((d,j)=>{
  svg.append(svgEl('path',{d,fill:'none',stroke:'#d9e1eb','stroke-width':5,'stroke-linecap':'round'}));
  if(done.has(j)&&j!==current)svg.append(svgEl('path',{d,fill:'none',stroke:'#78a4ee','stroke-width':5,'stroke-linecap':'round'}));
  if(j===current&&frac!==null)svg.append(svgEl('path',{d,fill:'none',stroke:'#007aff','stroke-width':5,'stroke-linecap':'round',pathLength:100,'stroke-dasharray':(frac*100)+' 100'}));
 });
 [['M150 48H155'],['M325 48H330'],['M500 48H505'],['M505 170H500'],['M330 170H325'],['M155 170H150']].forEach(([d])=>svg.append(svgEl('path',{d,stroke:'#bac8da','stroke-width':1.5,'marker-end':'url(#direction-'+route+')'})));
 points.forEach(([x,y],j)=>{
  const active=j===current,finished=done.has(j)&&!active;
  const cls=active?'active':finished?'done':'waiting';
  const g=svgEl('g',{'class':'circuit-node '+cls,'data-step':stageSteps[j][0]});
  if(active)g.append(svgEl('circle',{cx:x,cy:y,r:19,fill:activeColor,opacity:.10}));
  g.append(svgEl('circle',{cx:x,cy:y,r:11,fill:active?activeColor:finished?'#78a4ee':'#fff',stroke:active?activeColor:finished?'#78a4ee':'#cbd5e1','stroke-width':2}));
  g.append(svgEl('text',{x,y:y+4,'text-anchor':'middle',fill:active||finished?'white':'#8391a5','font-size':11,'font-weight':600},finished?'✓':String(j+1)));
  g.append(svgEl('text',{x,y:y+(j<4?33:33),'text-anchor':'middle',fill:active?activeColor:'#65758b','font-size':16,'font-weight':active?650:500},stageSteps[j][1]));
  svg.append(g);
 });
 svg.append(svgEl('text',{x:330,y:103,'text-anchor':'middle',fill:'#8c99aa','font-size':10,'letter-spacing':2},current<0?'PREPARING INPUTS':'ITERATIVE RESEARCH'));
 svg.append(svgEl('text',{x:330,y:125,'text-anchor':'middle',fill:'#263448','font-size':15,'font-weight':600},a.round_id?roundLabel(a.round_id):'Preflight'));
 return svg;
}
function progressCard(a,route) {
 const card=el('section','workflow-card'+(route===state.lane?' selected':''));
 card.dataset.route=route;
 const top=el('div','workflow-card-top'),copy=el('div');
 append(copy,el('small','eyebrow',route==='parent'?'TRACK 01':'TRACK 02'),el('h2','',routeTitle(route)));
 append(top,copy,badge(statusLabel(a.status),statTone(a.status)));card.append(top);
 const current=el('div','workflow-current');append(current,el('span','stage-dot'),el('strong','',stageName(a.stage)));
 const jobs=a.jobs;
 if(jobs)current.append(el('span','case-count',jobs.completed+' / '+(jobs.total??'?')));
 card.append(current);
 const bar=el('div','execution-bar');bar.setAttribute('role','progressbar');bar.setAttribute('aria-label',stageName(a.stage)+' successful cases');
 if(jobs?.total){bar.setAttribute('aria-valuemin','0');bar.setAttribute('aria-valuemax',String(jobs.total));bar.setAttribute('aria-valuenow',String(jobs.completed));}
 const fill=el('div','execution-fill'+(!jobs?.total&&a.process_live?' indeterminate':''));fill.style.width=(!jobs?.total&&a.process_live?'24%':'0%');
 if(jobs?.total)fill.style.width=Math.min(100,100*jobs.completed/jobs.total)+'%';
 bar.append(fill);card.append(bar,circuit(a,route));
 const foot=el('div','workflow-foot');
 if(jobs)foot.append(el('span','',jobs.running+' running'+(jobs.failed?' · '+jobs.failed+' failed':'')+' · successful case count'));
 else foot.append(el('span','',a.request?.pending_count?a.request.pending_count+' model request in flight':'Stage progress · no fixed duration'));
 const u=a.usage;
 if(u?.available)foot.append(el('span','',u.requests+' calls · '+duration(u.latency_seconds)+' model time'+(u.unknown?' · '+u.unknown+' unknown':'')));
 card.append(foot);
 if(jobs?.failed)card.append(el('p','inline-error','Execution failures recorded. Open activity and reports for details.'));
 if(!a.process_live&&['interrupted','running'].includes(a.status))card.append(el('p','inline-error','Process is not live. Last recorded progress is shown.'));
 return card;
}
function renderLiveProgress() {
 const host=$('#live-progress'),d=state.data;
 if(!d){host.hidden=true;return;}
 host.hidden=false;host.replaceChildren();
 const title=el('div','progress-heading');append(title,el('div','', d.process_live?'LIVE WORKFLOW':'RECORDED WORKFLOW'),el('span','', 'Connected stages · each round loops back to research'));
 host.append(title);
 const grid=el('div','workflow-grid'),group=state.runs.find(g=>g.id===state.group);
 for(const lane of group?.lanes||[]){
  const cached=studioLive.lanes.get(lane.id);
  const a=lane.id===state.runId?d.activity:cached?.activity;
  if(a)grid.append(progressCard(a,lane.route));
  else grid.append(progressCard({status:lane.status||'unknown',stage:null},lane.route));
 }
 if(!grid.children.length)grid.append(progressCard(d.activity||{},state.lane));
 host.append(grid);
 if(d.activity?.round_id&&state.round!==d.activity.round_id)host.append(el('p','history-indicator','Viewing '+roundLabel(state.round)+'. Workflow above follows the latest server activity.'));
 if(state.error||Date.now()/1000-state.lastRead>30)host.append(el('p','inline-error','Connection is stale. This is the last verified progress snapshot.'));
}
async function pollSibling() {
 if(studioLive.busy||!state.group)return;
 const group=state.runs.find(g=>g.id===state.group),lanes=(group?.lanes||[]).filter(x=>x.id!==state.runId&&!x.controlOnly);
 studioLive.busy=true;
 try {await Promise.all(lanes.map(async lane=>{try{const activity=await request({action:'activity',run_id:lane.id});studioLive.lanes.set(lane.id,{activity,at:Date.now()});}catch{}}));renderLiveProgress();}
 finally{studioLive.busy=false;}
}
setInterval(pollSibling,5000);
function renderWgdOverview(d){
 const box=panel('Subclone WGD','Independent CNA and WGD acceptance'),w=d.wgd,m=w?.metrics||{};
 if(!w){box.body.append(el('p','note','No WGD measurements recorded for this candidate.'));$content.append(box.node);return;}
 const grid=el('div','metric-grid');
 append(grid,metricCard('WGD AUROC',value(m.auroc),'Simulation truth'),metricCard('Balanced accuracy',value(m.balanced_accuracy),'Coverage '+value(m.clone_coverage??m.world_coverage)),
 metricCard('Brier score',value(m.brier),'Lower is better'),metricCard('Scorable clones',m.clones_scored??'—','Of '+(m.clones_planned??'—')+' planned clones'));
 box.body.append(grid,el('p','note','Historical WGD is scored at the tumor-subclone level. Unmatched clones remain in the coverage denominator. Real tissue has no independent WGD ground truth.'));
 $content.append(box.node);
}
function renderWgdResults(sources){
 $content.append(el('div','scope-note','Subclone-level historical WGD. CopyKAT has no WGD output. Null probabilities are unavailable or abstentions, never zero.'));
 const wrap=el('div','table-container'),table=el('table','metric-table'),head=el('tr');
 for(const t of ['Candidate','AUROC','Balanced accuracy','Brier','Clone coverage','Scored / planned','WGD gate'])head.append(el('th','',t));
 table.append(append(el('thead'),head));const body=el('tbody');
 for(const s of sources){const w=s.role==='baseline'?null:s.wgd,m=w?.metrics||{},tr=el('tr');for(const t of [s.label,value(m.auroc),value(m.balanced_accuracy),value(m.brier),value(m.clone_coverage??m.world_coverage),m.clones_scored==null?'—':m.clones_scored+' / '+m.clones_planned,w?(w.passed?'Passed':'Not passed'):s.role==='baseline'?'Not applicable':'No record'])tr.append(el('td','',t));body.append(tr);}
 table.append(body);wrap.append(table);$content.append(wrap);
 for(const s of sources.filter(s=>s.role!=='baseline')){
  const p=panel(s.label+' · clone evidence','Fixed simulation cases'),table=el('table','metric-table'),h=el('tr');
  for(const t of ['Case / reference','Truth clone','True WGD','Matched clone','Probability','IoU'])h.append(el('th','',t));
  table.append(append(el('thead'),h));const body=el('tbody');
  for(const c of s.wgd?.cases||[])for(const cl of c.clones||[]){
   const row=el('tr');for(const t of [c.id,cl.truth_clone_id,cl.truth===true?'Yes':cl.truth===false?'No':'Unknown',cl.predicted_clone_id??'Unmatched',value(cl.probability),value(cl.match_iou)])row.append(el('td','',t));body.append(row);
  }
  if(body.children.length){table.append(body);const sc=el('div','table-container clone-table');sc.append(table);p.body.append(sc);}else p.body.append(el('p','note','No subclone-level measurements recorded.'));
  if ((s.figures || []).some(f => f.type === 'subclone_partition')) {
   const maps = button('View subclone partition maps', '', () => openPartitionMaps(s));
   p.body.append(maps);
  }
  p.body.append(el('h3','','Real tissue · predictions only'));
  const real=s.wgd_real?.sections||[];
  for(const r of real)p.body.append(el('p','note',r.section+' / '+r.mode+' · '+r.status+' · '+(r.clones?.length??0)+' inferred clones · no WGD truth'));
  if(!real.length)p.body.append(el('p','note','No real-tissue WGD output recorded.'));
  $content.append(p.node);
 }
}
function galleryEntries() {
 const entries=[];
 for(const s of selectedComparators())for(const f of s.figures||[])entries.push({source:s,figure:f,key:[s.run_id,s.round_id,f.path].join('|')});
 return entries;
}
function openPartitionMaps(source) {
 state.comparatorIds = [source.id];
 rememberChoice();
 gallery.type = 'subclone_partition';
 gallery.filter = '';
 gallery.items = [];
 const search = $('#viewer-search');
 if (search) search.value = '';
 renderContent();
 openGallery(0);
}
function renderPartitionAccess(selected) {
 const count = source => (source.figures || []).filter(f => f.type === 'subclone_partition').length;
 const available = comparisonItems().filter(source => source.role !== 'baseline' && count(source));
 const section = panel('Subclone partition maps · 亚克隆划分图', 'Ground truth / Candidate / Parent code');
 if (state.comparisonLoading && !state.comparisons) {
  section.body.append(el('p', 'note', 'Loading maps for this run…'));
 } else if (!selected.some(count)) {
  const names = selected.map(s => s.round_id || s.label).join(', ');
  section.body.append(el('p', 'note', available.length
   ? 'No partition maps for '+names+'. Open a round with saved maps below.'
   : 'No partition maps are available for these candidates.'));
 }
 const options = el('div','comparison-options');
 for (const s of available) {
  const b = button((s.round_id || s.label)+' · '+count(s)+' maps', selected.some(x=>x.id===s.id)?'primary':'', ()=>openPartitionMaps(s));
  b.dataset.partitionRound = s.round_id || s.id;
  options.append(b);
 }
 section.body.append(options);
 $content.append(section.node);
}
function renderFigures(token) {
 const sources=renderComparisonPicker(),entries=galleryEntries();
 renderPartitionAccess(sources);
 const intro=el('div','gallery-intro');append(intro,el('div','', 'A closer look at the evidence'),button('Open full-screen viewer','primary',()=>openGallery(0)));
 $content.append(intro);
 if(!entries.length){$content.append(empty('Figures are not ready yet','The report will appear after evaluation. Select a completed round to explore saved figures.'));return;}
 const list=el('div','gallery-cards');
 for(const entry of entries.slice(0,80)){
  const b=button('','gallery-tile',()=>openGallery(entries.findIndex(x=>x.key===entry.key)));
  append(b,el('div','figure-glyph',entry.figure.type?.includes('wgd')?'◉':'▥'),el('strong','',entry.figure.title||entry.figure.id),el('small','',entry.figure.case_id||entry.figure.type),el('span','',entry.source.label));
  list.append(b);
 }
 $content.append(list,el('p','note',entries.length+' available figures. Open the full-screen viewer to search every image.'));
 if(gallery.open)syncGallery();
}
function ensureGallery() {
 let modal=$('#figure-viewer');if(modal)return modal;
 modal=el('dialog','figure-viewer');modal.id='figure-viewer';modal.setAttribute('aria-label','Full-screen figure viewer');
 const header=el('header','viewer-header'),brand=el('div','viewer-brand');append(brand,el('span','viewer-mark','b°'),el('div','','Figure studio'));
 const select=el('select');select.id='viewer-source';select.setAttribute('aria-label','Figure source');
 select.addEventListener('change',()=>{state.comparatorIds=[select.value];gallery.index=0;syncGallery(true);});
 const close=button('Close  ×','viewer-close',closeGallery);close.id='viewer-close';
 append(header,brand,select,el('span','viewer-counter'),close);
 const body=el('div','viewer-body'),left=el('aside','viewer-library'),search=el('input');
 search.id='viewer-search';search.type='search';search.placeholder='Search figures, cases or patients';search.setAttribute('aria-label','Search figures');
 search.addEventListener('input',()=>{gallery.filter=search.value;syncGallery(true);});
 const types=el('select');types.id='viewer-type';types.setAttribute('aria-label','Figure type');types.addEventListener('change',()=>{gallery.type=types.value;syncGallery(true);});
 append(left,el('div','eyebrow','LIBRARY'),search,types,el('div','viewer-list'));
 const center=el('section','viewer-center'),title=el('div','viewer-title'),canvas=el('div','viewer-canvas');canvas.tabIndex=0;canvas.setAttribute('aria-label','Image canvas. Drag to pan. Use plus or minus to zoom.');
 const tools=el('div','viewer-toolbar');const prev=button('←','',()=>moveGallery(-1));prev.id='viewer-prev';prev.title='Previous image (Left arrow)';
 const next=button('→','',()=>moveGallery(1));next.id='viewer-next';next.title='Next image (Right arrow)';
 const minus=button('−','',()=>zoomGallery(gallery.zoom/1.25));minus.id='viewer-zoom-out';minus.title='Zoom out';
 const plus=button('+','',()=>zoomGallery(gallery.zoom*1.25));plus.id='viewer-zoom-in';plus.title='Zoom in';
 const fit=button('Fit','',resetGallery);fit.id='viewer-fit';
 const actual=button('100%','',()=>{const img=$('.viewer-image');if(img)zoomGallery(img.naturalWidth/img.clientWidth);});actual.title='Actual image pixels';
 const full=button('⤢','',async()=>{if(window.bioalgo.fullscreen){gallery.native=!gallery.native;await window.bioalgo.fullscreen(gallery.native);}else if(!document.fullscreenElement)await modal.requestFullscreen().catch(()=>{});else await document.exitFullscreen();});full.title='Toggle screen fullscreen';
 append(tools,prev,next,el('span','tool-divider'),minus,el('span','zoom-value','100%'),plus,fit,actual,el('span','tool-divider'),full,button('Save image', '',async()=>{const e=gallery.items[gallery.index];if(e)try{await window.bioalgo.save(artifactRequest({...e.figure,run_id:e.source.run_id}));}catch(err){toast(err.message);}}));
 append(center,title,canvas,tools);
 const info=el('aside','viewer-explanation');
 append(body,left,center,info);append(modal,header,body);document.body.append(modal);
 modal.addEventListener('cancel',e=>{e.preventDefault();closeGallery();});
 modal.addEventListener('keydown',e=>{
  if(e.target.matches('input,select,textarea'))return;
  if(e.key==='ArrowRight'){e.preventDefault();moveGallery(1);}
  if(e.key==='ArrowLeft'){e.preventDefault();moveGallery(-1);}
  if(e.key==='+'||e.key==='='){e.preventDefault();zoomGallery(gallery.zoom*1.25);}
  if(e.key==='-'){e.preventDefault();zoomGallery(gallery.zoom/1.25);}
  if(e.key==='0'){e.preventDefault();resetGallery();}
 });
 canvas.addEventListener('wheel',e=>{e.preventDefault();zoomGallery(gallery.zoom*(e.deltaY<0?1.12:1/1.12));},{passive:false});
 let drag=null;
 canvas.addEventListener('pointerdown',e=>{if(e.button!==0)return;drag={x:e.clientX,y:e.clientY,ox:gallery.x,oy:gallery.y};canvas.setPointerCapture(e.pointerId);canvas.classList.add('dragging');});
 canvas.addEventListener('pointermove',e=>{if(drag){gallery.x=drag.ox+e.clientX-drag.x;gallery.y=drag.oy+e.clientY-drag.y;applyGalleryTransform();}});
 const end=()=>{drag=null;canvas.classList.remove('dragging');};canvas.addEventListener('pointerup',end);canvas.addEventListener('pointercancel',end);
 canvas.addEventListener('dblclick',()=>gallery.zoom>1.01?resetGallery():zoomGallery(2));
 return modal;
}
async function openGallery(index=0){
 gallery.previousFocus=document.activeElement;gallery.open=true;gallery.index=index;
 const modal=ensureGallery();if(!modal.open)modal.showModal();document.body.classList.add('viewer-open');
 syncGallery(true);
 if(window.bioalgo.fullscreen){try{await window.bioalgo.fullscreen(true);gallery.native=true;}catch{}}
 else if(modal.requestFullscreen){try{await modal.requestFullscreen();gallery.native=true;}catch{}}
 $('#viewer-close').focus();
}
async function closeGallery(){
 gallery.open=false;++gallery.token;
 const modal=$('#figure-viewer');if(modal?.open)modal.close();document.body.classList.remove('viewer-open');
 if(window.bioalgo.fullscreen&&gallery.native)await window.bioalgo.fullscreen(false).catch(()=>{});
 else if(document.fullscreenElement)await document.exitFullscreen().catch(()=>{});
 gallery.native=false;gallery.previousFocus?.focus?.();
}
function syncGallery(force=false){
 if(!gallery.open)return;
 const source=$('#viewer-source'),old=source.value;source.replaceChildren();
 for(const s of comparisonItems())source.append(appendOption(s.id,s.label||s.id));
 source.value=state.comparatorIds[0]||old;
 const all=galleryEntries(),types=$('#viewer-type');types.replaceChildren(appendOption('all','All figure types'));
 for(const t of [...new Set(all.map(e=>e.figure.type||'figure'))])types.append(appendOption(t,t==='subclone_partition'?'Subclone partition maps':t.replaceAll('_',' ')));
 if(![...types.options].some(o=>o.value===gallery.type))gallery.type='all';types.value=gallery.type;
 const items=all.filter(e=>(gallery.type==='all'||e.figure.type===gallery.type)&&[e.figure.id,e.figure.title,e.figure.case_id,e.figure.caption].join(' ').toLowerCase().includes(gallery.filter.toLowerCase()));
 const oldKey=gallery.items[gallery.index]?.key;
 gallery.items=items;
 const same=items.findIndex(e=>e.key===oldKey);
 gallery.index=same>=0?same:Math.min(gallery.index,items.length-1);gallery.index=Math.max(0,gallery.index);
 const list=$('.viewer-list');list.replaceChildren();
 for(let i=0;i<items.length;i++){
  const e=items[i],b=button('','viewer-list-item'+(i===gallery.index?' selected':''),()=>{gallery.index=i;showGalleryImage();});
  b.dataset.index=i;append(b,el('span','',String(i+1).padStart(2,'0')),append(el('div'),el('strong','',e.figure.title||e.figure.id),el('small','',e.figure.case_id||e.figure.type)));list.append(b);
 }
 if(!items.length){$('.viewer-canvas').replaceChildren(empty('No matching figures','Change the source, type or search.'));$('.viewer-explanation').replaceChildren();$('.viewer-title').textContent='Figure library';$('.viewer-counter').textContent='0 images';return;}
 if(force||oldKey!==items[gallery.index]?.key||!$('.viewer-image'))showGalleryImage();
}
async function showGalleryImage(){
 const entry=gallery.items[gallery.index];if(!entry)return;
 const token=++gallery.token,f=entry.figure;
 $$('.viewer-list-item').forEach((n,i)=>n.classList.toggle('selected',i===gallery.index));
 $('.viewer-counter').textContent=(gallery.index+1)+' / '+gallery.items.length;
 $('#viewer-prev').disabled=gallery.index===0;$('#viewer-next').disabled=gallery.index===gallery.items.length-1;
 $('.viewer-title').replaceChildren(el('h2','',f.title||f.id),el('span','',[entry.source.label,f.case_id,f.reference_mode].filter(Boolean).join(' · ')));
 const info=$('.viewer-explanation'),ex=f.explanation||{};
 info.replaceChildren(el('div','eyebrow','READING THE EVIDENCE'),el('h3','',ex.title||'About this figure'),el('p','',ex.reading_guide||'Read the labelled axes and legend alongside the complete numerical results.'));
 append(info,el('h4','','Recorded explanation'),el('p','',ex.caption||f.caption||'No figure-specific caption was recorded.'));
 const facts=[['Case',f.case_id],['Reference',f.reference_mode],['Truth scope',f.truth_scope],['Candidate',entry.source.candidate_id],['Methods',f.methods?.join(', ')]];
 for(const[label,v]of facts)if(v)append(info,el('h4','',label),el('p','',v));
 if (f.type === 'subclone_partition') {
  info.append(el('h4', '', 'Map panels'));
  for (const [key, label] of [['ground_truth','Ground truth'], ['candidate','Candidate'], ['parent','Parent code']]) {
   const shown = f.panel_states?.[key] === 'rendered';
   const reason = f.panel_reasons?.[key];
   const identity = key === 'parent' && f.parent_id ? ' (' + f.parent_id + ')' : '';
   const detail = shown ? 'Shown' : typeof reason === 'string' && reason ? reason : 'Unavailable';
   info.append(el('p', '', label + identity + ' — ' + detail));
  }
 }
 if(ex.metrics?.candidate){info.append(el('h4','','Recorded full-domain metrics'));for(const[k,v]of Object.entries(ex.metrics.candidate))if(typeof v==='number')info.append(el('div','figure-metric',k+'   '+value(v)));}
 for(const w of ex.warnings||[])info.append(el('p','inline-error',typeof w==='string'?w:JSON.stringify(w)));
 info.append(el('p','note','Figure sampling does not change metric denominators. This caption is recorded evidence, not a new scientific interpretation.'));
 const canvas=$('.viewer-canvas');canvas.replaceChildren(el('div','viewer-loading','Loading original image…'));
 resetGallery();
 const descriptor={...f,run_id:f.run_id||entry.source.run_id,round_id:entry.source.round_id},key=artifactKey(descriptor);
 try{
  let a=state.images.get(key);if(!a){a=await request(artifactRequest(descriptor));state.images.set(key,a);while(state.images.size>12)state.images.delete(state.images.keys().next().value);}
  if(!gallery.open||token!==gallery.token)return;
  const img=el('img','viewer-image');img.alt=f.title||f.id;img.draggable=false;img.src='data:'+a.mime+';base64,'+a.data;await img.decode();
  if(!gallery.open||token!==gallery.token)return;
  canvas.replaceChildren(img);applyGalleryTransform();
  info.append(el('div','image-identity',(a.verified?'SHA-256 verified':'Server snapshot')+' · '+size(a.bytes)),el('code','hash-line',a.sha256));
 }catch(e){if(gallery.open&&token===gallery.token)canvas.replaceChildren(empty('Image unavailable',e.message));}
}
function moveGallery(offset){const i=Math.max(0,Math.min(gallery.items.length-1,gallery.index+offset));if(i!==gallery.index){gallery.index=i;showGalleryImage();}}
function zoomGallery(z){gallery.zoom=Math.max(.25,Math.min(12,z));applyGalleryTransform();}
function resetGallery(){gallery.zoom=1;gallery.x=0;gallery.y=0;applyGalleryTransform();}
function applyGalleryTransform(){const img=$('.viewer-image');if(img)img.style.transform='translate('+gallery.x+'px,'+gallery.y+'px) scale('+gallery.zoom+')';const v=$('.zoom-value');if(v)v.textContent=Math.round(gallery.zoom*100)+'%';}
// Entering Visualizations is a deliberate full-screen viewing action.
const originalSetTab=setTab;
setTab=function(tab){originalSetTab(tab);if(tab==='figures')openGallery(0);else if(gallery.open)closeGallery();};

function roundLabel(id){return id==='seed'?'Initial parent':/^round-\d+$/.test(id||'')?'Round '+Number(id.split('-')[1]):id||'No candidate yet';}
function shortRun(id){const m=id?.match(/studio-(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z/);if(m){const d=new Date(m[1]+'-'+m[2]+'-'+m[3]+'T'+m[4]+':'+m[5]+':'+m[6]+'Z');return d.toLocaleString('en-US',{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit',hour12:false});}return id?.replace(/^cluster-dual-bin25-/,'')||'BioAlgo';}
refresh();setInterval(()=>refresh(),5000);setInterval(updateFreshness,1000);
