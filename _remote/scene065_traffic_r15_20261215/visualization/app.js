(() => {
'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('payload').textContent);
const cases = new Map(data.cases.map(c => [c.id, c]));
const sides = ['A','B'];
const tag = {a3:'a3 · 右侧黑色轿车',a9:'a9 · 白色 Mazda',ego:'ego · 自车'};
const ink = {a3:'#d0a3ff',a9:'#ddeaff',ego:'#6cead0'};
$('sceneInfo').textContent = 'Waymo · raw'+String(data.meta.raw ?? 5).padStart(3,'0');
const accent = {A:'#76c7ff',B:'#ffb36e'};
const num = (n,d=2) => Number.isFinite(n) ? (Math.abs(n)<.5*10**-d ? 0 : n).toFixed(d) : '—';
const ts = t => (t*10===Math.round(t*10)?t.toFixed(1):t.toFixed(3)) + ' s';
const group = new Map();
const cid = s => $('case'+s).value;
const run = s => cases.get(cid(s));
const end = c => c.frames[c.frames.length-1].t;
let idx = 0, times = [], frames = {}, plotLimits = {}, raf = 0, mark = 0, presets = [];
let allRange, followSpan, midY, spanY;
const time = () => times[idx];
const frame = s => frames[s][idx];
const actor = () => $('pick').value;
const pairIds = () => [cid('A'),cid('B')];
const make = (parent,type,content,cls) => {
 const node = document.createElement(type);
 if (content !== undefined) node.textContent = content;
 if (cls) node.className = cls;
 parent.appendChild(node);
 return node;
};
for (const c of data.cases) {
 const key = c.group || '实验';
 if (!group.has(key)) group.set(key,[]);
 group.get(key).push(c);
}
for (const s of sides) {
 $('side'+s).innerHTML = `<div class="case-top"><span class="tag">${s}</span>
 <select aria-label="${s} 组工况" id="case${s}"></select>
 <span class="state" id="state${s}"></span><span class="signal" id="signal${s}">a3 左转灯</span></div>
 <canvas id="bev${s}" aria-label="${s} 组鸟瞰轨迹"></canvas>
 <div class="intent">
  <span class="label">a3<b id="phase${s}"></b></span>
  <span class="rail" aria-hidden="true"><i id="bar${s}"></i></span>
  <span class="pct" id="pct${s}" title="a3 横向并线进度"></span>
  <span class="label">自车<b id="egoMode${s}"></b></span>
 </div>
 <div class="metrics">
  <div title="a3 与 a9 的纵向投影净距"><span>a3 前距 · a9</span><b id="front${s}"></b><small>m</small></div>
  <div title="a3 与自车的纵向投影净距"><span>a3 后距 · ego</span><b id="rear${s}"></b><small>m</small></div>
  <div><span>自车速度</span><b id="vel${s}"></b><small>m/s</small></div>
 </div>`;
 for (const [name,rows] of group) {
  const g = make($('case'+s),'optgroup'); g.label = name;
  for (const c of rows) g.appendChild(new Option(c.label,c.id));
 }
 $('case'+s).onchange = () => sync(time());
}
function preset(label, l, r, focus, cursor) {
 if (!(cases.has(l) && cases.has(r))) return;
 const b = make($('presets'),'button',label);
 presets.push({l,r,b});
 b.onclick = () => choose(l,r,cursor,focus);
}
const crossing=cases.get('yield')?.events.find(e=>e.kind==='越线')?.t ?? 4.8;
preset('让行与保持','yield','keep','a3',crossing);
preset('后方间隙','open_keep','keep','a3',4.5);
preset('前方间隙','yield','tight','a3',crossing);
preset('并线请求','yield','silent','ego',2.5);
preset('信号可见性','yield','mask','ego',3);
preset('禁止横移','yield','veto','ego',5.5);
preset('锁定自车','yield','freeze','a3',crossing);
preset('预见时长','yield','rolling','ego',4.2);
preset('响应延迟','d0','d6','ego',3.5);
function choose(l,r,t,focus) {
 $('caseA').value = l; $('caseB').value = r;
 sync(t,focus);
}
function nearest(t) {
 let i = 0;
 while (i+1<times.length && Math.abs(times[i+1]-t)<Math.abs(times[i]-t)) i++;
 return i;
}
function sync(t,focus=actor()) {
 stop();
 const rs = sides.map(run);
 times = [...new Set(rs.flatMap(c=>c.frames.map(f=>f.t)))].sort((a,b)=>a-b);
 // Use the last actual sample at or before the joint cursor. Never extend a terminated branch.
 for (const s of sides) {
  const c = run(s);
  let i = 0;
  frames[s] = times.map(t => {
   while (i+1<c.frames.length && c.frames[i+1].t<=t+1e-8) i++;
   return t>end(c)+1e-8 ? null : c.frames[i];
  });
 }
 const list = new Set(rs.flatMap(c=>c.actors));
 $('pick').replaceChildren(...[...list].map(n => new Option(tag[n]||n,n)));
 $('pick').value = list.has(focus) ? focus : 'ego';
 for (const {l,r,b} of presets) b.setAttribute('aria-pressed',String(l===cid('A')&&r===cid('B')));
 $('seek').max = times.length-1;
 $('duration').textContent = '/ '+ts(times[times.length-1]);
 $('ticks').replaceChildren();
 for(let tick=0;tick<=4;tick++){
  const i=Math.round(tick*(times.length-1)/4);
  const item=make($('ticks'),'span',String(+times[i].toFixed(1)));
  item.style.left=(i/(times.length-1)*100)+'%';
 }
 // Always share one scale and origin across A and B at every cursor.
 const all = rs.flatMap(c=>c.frames.flatMap(f=>Object.values(f.cars)));
 const xs = all.map(v=>v.x), ys = all.map(v=>v.y);
 allRange=[Math.min(...xs)-5,Math.max(...xs)+5];
 midY=(Math.min(...ys)+Math.max(...ys))/2;
 spanY=Math.max(3.42, Math.max(...ys)-Math.min(...ys));
 // Follow both cases without changing zoom as cars accelerate or make room.
 followSpan = Math.max(31, ...times.map((_,i)=>{
  const xx = sides.flatMap(s=>frames[s][i]?Object.values(frames[s][i].cars).map(v=>v.x):[]);
  return Math.max(...xx)-Math.min(...xx)+11;
 }));
 for(const s of sides) log(s);
 setLimits(); seek(nearest(t));
}
function log(s) {
 const c=run(s), parent=$('events'+s);
 $('name'+s).textContent = s+' 组 · '+c.label;
 parent.replaceChildren();
 const ev = [...c.events];
 if(c.contact && !ev.some(e=>e.kind==='接触')) ev.push({kind:'接触',t:c.contact.t,actor:c.contact.pair.join(' / '),detail:'首次接触，分支终止'});
 ev.sort((a,b)=>a.t-b.t);
 for(const e of ev) {
  const button=make(parent,'button',undefined,e.kind==='接触'?'danger':'');
  const i=nearest(e.t);
  button.dataset.step=i;
  button.dataset.time=e.t;
  make(button,'time',ts(e.t)); make(button,'span',e.actor||''); make(button,'b',e.kind);
  if (e.detail) make(button,'small',e.detail);
  button.onclick=()=>{ stop(); seek(i); };
 }
 if (!ev.length) make(parent,'p','本分支无事件');
}
// Record the last available evaluation separately for a3 and ego. Never look ahead.
const evidence=new WeakMap();
for(const entry of data.cases){
 let criterion=null, options=null;
 for(const f of entry.frames){
  if(f.decision?.a3?.test)criterion=f;
  if(f.decision?.ego?.options?.length)options=f;
  evidence.set(f,{criterion,options});
 }
}
function evidenceBlock(parent,cls,title,source,f) {
 const section=make(parent,'section',undefined,cls);
 const latest=source!==f;
 section.dataset.time=source.t;
 section.dataset.latest=String(latest);
 const head=make(section,'div',undefined,'evidence-head');
 make(head,'b',title);
 make(head,'time',(latest?'最近一次评估 ':'本次评估 ')+ts(source.t));
 return section;
}
function commandView(parent,f) {
 const d=f?.decision;
 const line=make(parent,'div',undefined,'command');
 if(!d){
  make(line,'span',f?'已到末帧，无下一步指令':'分支已终止');
  return;
 }
 const a=d.a3,e=d.ego;
 Object.assign(line.dataset,{phase:a.phase,mode:e.mode,accel:e.accel});
 make(line,'span','下一步');
 make(line,'b','a3 '+a.phase,'action-a3');
 make(line,'b','自车 '+e.mode,'action-ego');
 make(line,'span',(e.accel>0?'+':'')+num(e.accel)+' m/s²','accel');
}
function decisionView(side) {
 const parent=$('decision'+side), f=frame(side), last=evidence.get(f);
 parent.replaceChildren();
 make(parent,'h3',side+' 组 · '+run(side).label);
 commandView(parent,f);
 if(last?.criterion){
  const r=last.criterion.decision.a3.test;
  const box=evidenceBlock(parent,'criterion','a3 间隙判据',last.criterion,f);
  Object.assign(box.dataset,{front:r.front_lower,rear:r.rear_lower,threshold:r.threshold,accept:r.accept});
  const v=make(box,'div',undefined,'testline');
  for(const [label,n] of [['前距下界',r.front_lower],['后距下界',r.rear_lower],['各需达到',r.threshold]]){
   const item=make(v,'div');
   make(item,'small',label);
   make(item,'b',num(n,3)+' m');
  }
  make(v,'strong',r.accept?'通过':'未通过',r.accept?'accept':'reject');
 }
 if(last?.options){
  const e=last.options.decision.ego;
  const title='自车候选动作'+(Number.isFinite(e.preview)?' · 预测 '+num(e.preview,1)+' s':'');
  const box=evidenceBlock(parent,'options',title,last.options,f);
  const table=make(box,'table'), head=make(make(table,'thead'),'tr');
  for(const label of ['加速度 m/s²','预计前距 / 后距 m','a3 预计响应','效用','选择'])make(head,'th',label);
  const body=make(table,'tbody');
  for(const o of e.options){
   const selected=o.accel===e.accel, proposed=o.accel===(e.proposed??e.accel);
   const row=make(body,'tr');
   Object.assign(row.dataset,{accel:o.accel,accept:o.reply.accept,utility:o.utility,selected,proposed});
   make(row,'td',num(o.accel,1));
   make(row,'td',num(o.reply.front_lower)+' / '+num(o.reply.rear_lower));
   make(row,'td',o.reply.accept?'接受':'拒绝',o.reply.accept?'accept':'');
   make(row,'td',num(o.utility,3));
   make(row,'td',selected?(e.proposed!=null?'锁定':'选中'):(proposed?'建议':'—'));
  }
 }
}
function updateDecision() {
 $('decisionTime').textContent=ts(time());
 if($('decision').open)for(const side of sides)decisionView(side);
}
$('decision').ontoggle=updateDecision;
function seek(i) {
 idx=Math.max(0,Math.min(times.length-1,i));
 $('seek').value=idx;
 $('time').textContent=ts(time());
 updateDecision();
 $('seek').setAttribute('aria-valuetext',ts(time()));
 $('prev').disabled = $('reset').disabled = idx===0;
 $('next').disabled = idx===times.length-1;
 for(const s of sides) {
  const c=run(s), f=frame(s), ego=f?.cars.ego;
  const hit=c.contact && time()>=c.contact.t-1e-7;
  const state=$('state'+s);
  state.textContent=hit?'接触 '+ts(c.contact.t):!f?'已终止':'';
  const signal=$('signal'+s);
  signal.dataset.on=String(!!f?.signal);
  signal.hidden=!!state.textContent;
  signal.textContent=f?.signal?'a3 左转灯亮':'a3 左转灯灭';
  $('vel'+s).textContent=num(ego?.v);
  $('front'+s).textContent=num(f?.front);
  $('rear'+s).textContent=num(f?.rear);
  $('phase'+s).textContent=f?.phase ?? '—';
  $('egoMode'+s).textContent=f?.ego_mode ?? '—';
  const pc=f ? Math.round(f.progress*100)+'%' : '—';
  $('pct'+s).textContent=pc;
  $('bar'+s).style.width=f?pc:'0%';
  for (const b of $('events'+s).children) b.classList.toggle('active',+b.dataset.step===idx);
 }
 draw();
}
function stop() {
 if(raf) cancelAnimationFrame(raf);
 raf=0; $('play').classList.remove('playing'); $('play').setAttribute('aria-label','播放');
}
function play() {
 if (raf) {stop();return;}
 if (idx===times.length-1) seek(0);
 $('play').classList.add('playing'); $('play').setAttribute('aria-label','暂停');
 mark=performance.now();
 const update=now=>{
  const stepMs=1000/+$('speed').value;
  let next=idx;
  while(next+1<times.length && now-mark+1e-4>=(times[next+1]-times[next])*stepMs){
   mark+=(times[next+1]-times[next])*stepMs;next++;
  }
  if(next!==idx) seek(next);
  if(idx===times.length-1) return stop();
  raf=requestAnimationFrame(update);
 };
 raf=requestAnimationFrame(update);
}
$('seek').oninput=()=>{stop();seek(+$('seek').value);};
$('prev').onclick=()=>{stop();seek(idx-1);};
$('next').onclick=()=>{stop();seek(idx+1);};
$('play').onclick=play;
$('reset').onclick=()=>{stop();seek(0);};
$('swap').onclick=()=>choose(cid('B'),cid('A'),time(),actor());
$('pick').onchange=()=>{setLimits();draw();};
$('trace').onchange=$('gaps').onchange=$('follow').onchange=()=>draw();
window.addEventListener('keydown',e=>{
 if(e.altKey||e.metaKey||e.ctrlKey||e.target.closest('select,input,button'))return;
 if(e.code==='Space'){e.preventDefault();play();}
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();stop();seek(idx+(e.key==='ArrowLeft'?-1:1));}
});
const ctx=(canvas)=>{
 const rect=canvas.getBoundingClientRect();
 const w=rect.width,h=canvas.clientHeight,dpr=Math.min(window.devicePixelRatio||1,3);
 const W=Math.round(w*dpr),H=Math.round(h*dpr);
 if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H;}
 const c=canvas.getContext('2d');
 c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h);
 c.lineJoin='round'; c.lineCap='round';
 return {c,w,h};
};
function box(c,x,y,w,h,r,fill,stroke,sw=1) {
 c.beginPath();
 if (c.roundRect)c.roundRect(x,y,w,h,r);else c.rect(x,y,w,h);
 if(fill){c.fillStyle=fill;c.fill();}
 if(stroke){c.strokeStyle=stroke;c.lineWidth=sw;c.stroke();}
}
function path(c,points,col,sw=1,dash=[],fill=''){
 c.beginPath(); c.setLineDash(dash);
 for (let i=0;i<points.length;i++) i?c.lineTo(...points[i]):c.moveTo(...points[i]);
 if(fill){c.closePath();c.fillStyle=fill;c.fill();}
 if(col){c.strokeStyle=col;c.lineWidth=sw;c.stroke();}
 c.setLineDash([]);
}
function text(c,str,x,y,color,size=12,align='center',weight='500'){
 c.textBaseline='middle';c.textAlign=align;c.fillStyle=color;
 c.font=weight+' '+size+'px "Microsoft YaHei UI","Noto Sans CJK SC",system-ui,sans-serif';
 c.save();c.lineWidth=2.8;c.strokeStyle='#101923e6';
 if(color!=='#0e1e25')c.strokeText(str,x,y);
 c.restore();c.fillText(str,x,y);
}
function dot(c,x,y,r,fill){
 c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fillStyle=fill;c.fill();
}
function bev(side) {
 const {c,w,h}=ctx($('bev'+side)), f=frame(side), result=run(side);
 const span=$('follow').checked ? followSpan : allRange[1]-allRange[0];
 const xs = sides.flatMap(s=>frame(s)?Object.values(frame(s).cars).map(v=>v.x):[]);
 const center=$('follow').checked ? (Math.min(...xs)+Math.max(...xs))/2 : (allRange[0]+allRange[1])/2;
 const compact=w<450;
 const k=Math.min(w/span, (h-(compact?95:126))/(spanY+2.9));
 const X=x=>w/2+(x-center)*k, Y=y=>h*.49-(y-midY)*k;
 const scaleX=[center-w/(2*k),center+w/(2*k)];
 const px=([x,y])=>[X(x),Y(y)];
 const fs=compact?10:12;
 c.fillStyle='#101a25'; c.fillRect(0,0,w,h);
 // Map polyline coordinates are measured in the same local metre frame as vehicle centres.
 for (const line of data.lines) {
  const points=line.points.map(px);
  if(line.kind==='route') path(c,points,'#163239',k*3.42);
  if(line.kind==='source') path(c,points,'#24263c',k*3.42);
  if(line.kind==='edge') path(c,points,'#536579',1.6);
  if(line.kind==='lane') path(c,points,'#253442',1,[3,5]);
  if(line.kind==='cross')path(c,points,'#42586a',1.2);
 }
 // In scene 065 each north-south crosswalk is clipped to its two longitudinal edges.
 const edges=data.lines.filter(l=>l.kind==='cross'&&l.points.length===2&&
  l.points.some(p=>p[1]===-10)&&l.points.some(p=>p[1]===13)).map(l=>l.points.slice().sort((a,b)=>a[1]-b[1]))
  .sort((a,b)=>a[0][0]-b[0][0]);
 for(let j=1;j<edges.length;j+=2){
  const a=edges[j-1], b=edges[j];
  if(a.some((p,i)=>b[i][0]-p[0]>5||b[i][0]-p[0]<2))continue;
  c.save();path(c,[a[0],a[1],b[1],b[0]].map(px),'#435c6b',1,[],'#29384766');c.clip();
  for(let y=0;y<h;y+=Math.max(4,.67*k))path(c,[[0,y],[w,y]],'#70849955',Math.max(1.5,k*.3));
  c.restore();
 }
 for(const line of data.lines) {
  const points=line.points.map(px);
  if(line.kind==='route'||line.kind==='source')path(c,points,line.kind==='route'?'#39756f':'#584d71',1.1,[k*.25,k*.4]);
  if(line.kind==='dash')path(c,points,'#637284',1.1,[k*2.1,k*2.4]);
  if(line.kind==='white'||line.kind==='yellow') path(c,points,line.kind==='white'?'#617081':'#938257',1.2);
 }
 for(let x=Math.ceil(scaleX[0]/5)*5;x<=scaleX[1];x+=5){
  if(X(x)<17||X(x)>w-17)continue;
  if(x%10===0) path(c,[[X(x),0],[X(x),h-22]],'#65819825',1);
  path(c,[[X(x),h-24],[X(x),h-20]],'#788ea3',1);
  if(x%10===0||k>9) text(c,String(x),X(x),h-10,'#9bb3c7',10);
 }
 text(c,'m',w-6,h-10,'#a0b6ce',10,'right');
 const bar=5*k;
 path(c,[[14,13],[14,18],[14+bar,18],[14+bar,13]],'#99b7c9',1.5);
 text(c,'5 m',20+bar,15,'#b2c6d7',10,'left');
 text(c,'行驶方向 →',w-13,16,'#a8c5d7',11,'right');
 if(!f){
  box(c,0,0,w,h,0,'#07111dc9');
  text(c,(result.contact?'首次接触，':'')+'分支已于 '+ts(end(result))+' 终止',w/2,h/2,'#ffb6b6',14);
  return;
 }
 const names=result.actors.slice();
 if($('trace').checked){
  const history=result.frames.filter(p=>p.t<=f.t);
  for(const id of names){
   const hist=history.map(p=>p.cars[id]);
   if(Math.abs(hist.at(-1).x-hist[0].x)<.02) continue;
   const pts=hist.map(a=>[X(a.x),Y(a.y)]);
   path(c,pts,ink[id]+'aa',id==='a3'?3:1.8);
   for(let i=0;i<hist.length;i+=5)dot(c,...pts[i],1.6,ink[id]);
   const a=hist[0];
   c.save();c.translate(X(a.x),Y(a.y));c.rotate(-a.yaw);
   c.setLineDash([3,3]);box(c,-a.length*k/2,-a.width*k/2,a.length*k,a.width*k,2,null,ink[id]+'75');c.restore();
  }
 }
 // Top row for occupants of the target lane; a3 stays labelled below throughout the merge.
 const topY=compact?32:41, lowerY=h-(compact?42:46);
 const targets=[];
 const labelX=id=>Math.max(22,Math.min(w-22,X(f.cars[id].x)));
 // Reserve each label before placing optional text, even in full-route view.
 const topLabels=names.filter(id=>id!=='a3').map(id=>[labelX(id)-23,labelX(id)+23]);
 const lowerLabels=[[labelX('a3')-23,labelX('a3')+23]];
 if ($('gaps').checked) {
  for(const [id,lead,dist] of [['ego','a3',f.rear],['a3','a9',f.front]]){
   const rear=f.cars[id],front=f.cars[lead];
   const hLength=q=>k*(q.length*Math.abs(Math.cos(q.yaw))+q.width*Math.abs(Math.sin(q.yaw)))/2;
   const a=X(rear.x)+hLength(rear), b=X(front.x)-hLength(front);
   const x=(a+b)/2, y=topY+(compact?15:19);
   const col=dist<0?'#ff8c97':'#a7c2d9';
   path(c,[[a,y-3],[a,y+4],[b,y+4],[b,y-3]],col,1.05);
   const label=num(dist)+' m';
   if(Math.abs(a-b)>=(label.length+.5)*fs*.53)text(c,label,x,y-4,dist<0?col:'#d5e6f1',fs);
  }
 }
 for(const id of names) {
  const a=f.cars[id],x=X(a.x),y=Y(a.y),L=a.length*k,W=a.width*k;
  const col=ink[id], selected=id===actor();
  const hit=result.contact&&f.t>=result.contact.t-1e-7&&result.contact.pair.includes(id);
  c.save();c.translate(x,y);c.rotate(-a.yaw);
  if(selected||hit)box(c,-L*.5-3.3,-W*.5-3.3,L+6.6,W+6.6,5,null,hit?'#ff7282':col,1.5);
  box(c,-L*.5,-W*.5,L,W,W*.18,col,'#101d25',1.2);
  box(c,-L*.29,-W*.4,L*.56,W*.8,W*.12,'#162733');
  box(c,-L*.17,-W*.34,L*.32,W*.68,W*.08,col);
  for(const side of [-1,1]){
   box(c,L*.40,W*side*.28-W*.08,L*.085,W*.16,1,'#f7ffff');
   box(c,-L*.48,W*side*.27-W*.105,Math.max(1.5,L*.085),W*.21,1,(a.ax??a.a)<-.05?'#ff4056':'#774354');
  }
  if(id==='a3'&&f.signal){
   box(c,-L*.45,-W*.54,L*.23,Math.max(2.2,W*.14),1,'#ffb944');
   box(c,L*.27,-W*.54,L*.18,Math.max(2.2,W*.14),1,'#ffb944');
  }
  c.restore();
  const ly=id==='a3'?lowerY:topY, lx=labelX(id);
  const pad=compact?16:20;
  const d=id==='a3'?-1:1;
  path(c,[[lx,ly+10*d],[x,y-d*(W/2+3)]],col+'b0',1);
  box(c,lx-pad,ly-10,pad*2,20,5,selected?col:'#101c29',selected?null:col+'8d');
  text(c,id,lx,ly,selected?'#0e1e25':col,fs,'center','650');
  if(!compact){
   const occupied=id==='a3'?lowerLabels:topLabels;
   const label=num(a.v,1)+' m/s';
   for(const dir of (lx>w*.5?[-1,1]:[1,-1])){
    const sx=lx+dir*(pad+5);
    const lo=dir>0?sx:sx-55, hi=lo+55;
    if(lo<5||hi>w-5||occupied.some(([a,b])=>hi>a&&lo<b))continue;
    occupied.push([lo,hi]);
    text(c,label,sx,ly,'#d2dfeb',11,dir===1?'left':'right');
    break;
   }
  }
  targets.push({id,x,y,ly,lx,L,W,theta:a.yaw});
 }
 const el=$('bev'+side);
 el.title='点击车辆切换响应曲线。虚线车框为初始位置，横坐标相对 a3 的初始位置。';
 el.onclick=e=>{
  if(frame(side)!==f)return;
  const r=el.getBoundingClientRect();
  const px=e.clientX-r.left, py=e.clientY-r.top;
  const target=targets.find(q=>{
   const dx=px-q.x,dy=py-q.y;
   const along=dx*Math.cos(q.theta)-dy*Math.sin(q.theta);
   const across=dx*Math.sin(q.theta)+dy*Math.cos(q.theta);
   return (Math.abs(px-q.lx)<=20 && Math.abs(py-q.ly)<=10) ||
    (Math.abs(along)<q.L/2+2 && Math.abs(across)<q.W/2+2);
  });
  if(target){$('pick').value=target.id;setLimits();draw();}
 };
}
const plots=[['v','plotV'],['a','plotA'],['front','plotF'],['rear','plotR']];
const value=(f,key)=>key==='front'||key==='rear'?f?.[key]:f?.cars[actor()]?.[key];
function setLimits(){
 plotLimits={};
 for (const [key] of plots){
  const vs=sides.flatMap(s=>run(s).frames.map(f=>value(f,key))).filter(Number.isFinite);
  if(!vs.length) continue;
  // Joint axes for both cases. Small lateral changes also affect speed and projected gaps.
  const min=Math.min(...vs), max=Math.max(...vs);
  const pad=key==='a'?0:Math.max(.03,(max-min)*.06);
  const low=key==='a'?Math.min(min,0):min-pad;
  const high=key==='a'?Math.max(max,0):max+pad;
  const range=Math.max(high-low,.2);
  const step=[.05,.1,.2,.25,.5,1,2,2.5,5,10,20,50,100].find(x=>x*4>=range)||range/4;
  let lo=Math.floor(low/step)*step,hi=Math.ceil(high/step)*step;
  if(hi<=lo)hi=lo+step*2;
  plotLimits[key]={lo,hi,step};
 }
}
function plot(key,id) {
 const canvas=$(id),{c,w,h}=ctx(canvas);
 const limit=plotLimits[key], left=36,top=14, right=w-15, bottom=h-24;
 const X=t=>left+t/times[times.length-1]*(right-left);
 for(const s of sides) canvas.parentElement.querySelector('.'+s).textContent=s+' '+num(value(frame(s),key));
 if(!limit){
  text(c,'无数据',w/2,h/2,'#9eb2c4',12);
  return;
 }
 const {lo,hi,step}=limit;
 const Y=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
 for(let y=lo;y<=hi+1e-8;y+=step){
  path(c,[[left,Y(y)],[right,Y(y)]],Math.abs(y)<1e-9?'#405266':'#213445');
  text(c,String(+y.toFixed(2)),left-6,Y(y),'#8da6bd',10,'right');
 }
 for (let i=0;i<=4;i++){
  const t=times[times.length-1]*i/4;
  text(c,String(+t.toFixed(1))+(i===4?'s':''),X(t),bottom+14,'#8da6bd',10);
 }
 for(const s of sides){
  const pts=[];
  for(const f of run(s).frames){
   const v=value(f,key);
   if(Number.isFinite(v))pts.push([X(f.t),Y(v)]);
  }
  if(pts.length)path(c,pts,accent[s],s==='A'?2.25:1.85,s==='A'?[]:[5,4]);
 }
 path(c,[[X(time()),top-4],[X(time()),bottom+2]],'#d0dfe8b0',1.1);
 for(const s of sides) {
  const f=frame(s),v=value(f,key);
  if(Number.isFinite(v)){
   dot(c,X(f.t),Y(v),s==='A'?4.5:3.2,'#0f1b27');
   dot(c,X(f.t),Y(v),s==='A'?3.7:2.4,accent[s]);
  }
 }
}
for (const [,id] of plots) {
 const canvas=$(id);
 const jump=e=>{
  const rect=canvas.getBoundingClientRect(),ratio=(e.clientX-rect.left-36)/(rect.width-51);
  stop();seek(nearest(ratio*times[times.length-1]));
 };
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);jump(e);};
 canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId))jump(e);};
}
function draw(){for(const s of sides)bev(s);for(const item of plots)plot(...item);}
window.addEventListener('resize',draw);
window.viewer=Object.freeze({inspect:()=>({index:idx,A:frame('A'),B:frame('B'),car:actor(),ids:pairIds(),t:time()})});
const initial=presets[0];
choose(initial?.l||data.cases[0].id, initial?.r||data.cases[data.cases.length-1].id, crossing,'a3');
if(document.fonts?.ready)document.fonts.ready.then(draw);
})();
