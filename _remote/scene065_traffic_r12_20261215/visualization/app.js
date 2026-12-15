(() => {
'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('payload').textContent);
const cases = new Map(data.cases.map(c => [c.id, c]));
const sides = ['A','B'];
const tag = {a20:'a20 · 黑色皮卡',a9:'a9 · 白色 Mazda',ego:'ego · 自车',a0:'a0 · 后车'};
const ink = {a20:'#dab1ff',a9:'#dbeafe',ego:'#6cead0',a0:'#f7cf75'};
const accent = {A:'#76c7ff',B:'#ffb36e'};
const num = (n,d=2) => Number.isFinite(n) ? (Math.abs(n)<.5*10**-d ? 0 : n).toFixed(d) : '—';
const ts = t => (t*10===Math.round(t*10)?t.toFixed(1):t.toFixed(3)) + ' s';
const group = new Map();
const cid = s => $('case'+s).value;
const run = s => cases.get(cid(s));
const end = c => c.frames[c.frames.length-1].t;
let idx = 0, times = [], frames = {}, plotLimits = {}, raf = 0, mark = 0, scaleX = [-15,43], presets = [];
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
 $('side'+s).innerHTML = `<div class="case-top"><span class="tag">${s}</span><select aria-label="${s} 组工况" id="case${s}"></select><span class="state" id="state${s}"></span></div>
 <canvas id="bev${s}" aria-label="${s} 组鸟瞰轨迹"></canvas>
 <div class="metrics"><div><span>自车位移</span><b id="dist${s}"></b><small>m</small></div><div><span>自车速度</span><b id="vel${s}"></b><small>m/s</small></div><div><span>自车前向净距</span><b id="gap${s}"></b><small>m</small></div></div>`;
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
preset('制动传播','R12-C-3','R12-D-3','ego',10.5);
preset('起步速度','R12-B-3','R12-C-3','ego',4);
preset('静止对照','R12-A-3','R12-C-3','a9',3);
preset('反应延迟','R12-D-0','R12-D-6','ego',8.5);
const blocked = data.cases.filter(c=>c.group==='阻断');
if (blocked.length>=2) preset('阻断响应',blocked[0].id,blocked[1].id,'ego',8);
preset('后车响应','R17-C-3','R17-D-3','a0',11.5);
preset('后车回放','R17-D-fixed','R17-D-3','a0',11.5);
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
 const xs = rs.flatMap(c=>c.frames.flatMap(f=>Object.values(f.cars).map(a=>a.x)));
 scaleX = [Math.floor(Math.min(...xs)-6.2),Math.ceil(Math.max(...xs)+6.3)];
 if(scaleX[1]-scaleX[0]<40) scaleX[1]=scaleX[0]+40;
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
function seek(i) {
 idx=Math.max(0,Math.min(times.length-1,i));
 $('seek').value=idx;
 $('time').textContent=ts(time());
 $('seek').setAttribute('aria-valuetext',ts(time()));
 $('prev').disabled = $('reset').disabled = idx===0;
 $('next').disabled = idx===times.length-1;
 for(const s of sides) {
  const c=run(s), f=frame(s), ego=f?.cars.ego;
  const hit=c.contact && time()>=c.contact.t-1e-7;
  const state=$('state'+s);
  state.classList.toggle('danger',!!hit);
  state.textContent=hit?'接触 '+ts(c.contact.t):!f?'已终止':f.t===end(c)?'已结束':c.actors.length+' 辆车';
  $('dist'+s).textContent=num(ego?.s);
  $('vel'+s).textContent=num(ego?.v);
  $('gap'+s).textContent=num(ego?.gap);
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
$('trace').onchange=$('gaps').onchange=()=>draw();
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
 const k=w/(scaleX[1]-scaleX[0]);
 const X=x=>(x-scaleX[0])*k,Y=y=>h*.50-y*k;
 const px=([x,y])=>[X(x),Y(y)];
 const compact=w<450;
 const fs=compact?10:12;
 c.fillStyle='#101a25'; c.fillRect(0,0,w,h);
 // Map polyline coordinates are measured in the same local metre frame as vehicle centres.
 for (const line of data.lines) {
  const points=line.points.map(px);
  if(line.kind==='route') path(c,points,'#163239',k*3.42);
  if(line.kind==='edge') path(c,points,'#536579',1.6);
  if(line.kind==='lane') path(c,points,'#253442',1,[3,5]);
  if(line.kind==='cross')path(c,points,'#42586a',1.2);
 }
 // In scene 065 each north-south crosswalk is clipped to its two longitudinal edges.
 const edges=data.lines.filter(l=>l.kind==='cross'&&l.points.length===2&&
  l.points.every(p=>Math.abs(p[1])===13)).map(l=>l.points.slice().sort((a,b)=>a[1]-b[1]))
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
  if(line.kind==='route')path(c,points,'#39756f',1.1,[k*.25,k*.4]);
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
 const names=result.actors.slice().sort((a,b)=>f.cars[a].x-f.cars[b].x);
 if($('trace').checked){
  const history=result.frames.filter(p=>p.t<=f.t);
  for(const id of names){
   const hist=history.map(p=>p.cars[id]);
   if(f.cars[id].s<.02) continue;
   const pts=hist.map(a=>[X(a.x),Y(a.y)]);
   path(c,pts,ink[id]+'8c',2.1);
   for(let i=0;i<hist.length;i+=5)dot(c,...pts[i],1.6,ink[id]);
   const a=hist[0];
   c.save();c.translate(X(a.x),Y(a.y));c.rotate(-a.yaw);
   c.setLineDash([3,3]);box(c,-a.length*k/2,-a.width*k/2,a.length*k,a.width*k,2,null,ink[id]+'75');c.restore();
  }
 }
 // Include velocity and identity in fixed-size labels. Labels move, car footprints retain metric scale.
 const labelY=Y(0)-Math.min(h*.245,Math.max(34,k*3.8));
 const gapY=Y(0)+Math.min(h*.255,Math.max(34,k*3.5));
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
   box(c,-L*.48,W*side*.27-W*.105,Math.max(1.5,L*.085),W*.21,1,a.a<-.05?'#ff4056':'#774354');
  }
  c.restore();
  const pad=compact?16:21;
  path(c,[[x,labelY+10],[x,y-W*.5-5]],col+'a6',1.1);
  box(c,x-pad,labelY-10,pad*2,20,5,selected?col:'#101c29',selected?null:col+'7d');
  text(c,id,x,labelY,selected?'#0e1e25':col,fs,'center','650');
  if(w>=470)text(c,num(a.v,1)+' m/s',x,labelY-20,'#deebf4',11);
  if($('gaps').checked&&a.gap!=null) {
   const ahead=f.cars[names[names.indexOf(id)+1]];
   if(!ahead)continue;
   const x1=x+L/2,x2=X(ahead.x)-ahead.length*k/2,mid=(x1+x2)/2;
   const color=a.gap<.5?'#ff8d93':'#c5d9e8';
   path(c,[[x1,gapY-7],[x1,gapY+1],[x2,gapY+1],[x2,gapY-7]],'#87a0b4',1.2);
   text(c,num(a.gap,2)+(compact?'':' m'),mid,gapY+12,color,fs);
  }
 }
 const el=$('bev'+side);
 el.title='点击车辆查看曲线。横坐标原点为初始自车位置，虚线框为起始车位。';
 el.onclick=e=>{
  if(frame(side)!==f)return;
  const r=el.getBoundingClientRect();
  const id=names.find(id=>{
   const a=f.cars[id];
   return Math.abs(e.clientX-r.left-X(a.x))<Math.max(18,a.length*k/2)&&
          e.clientY-r.top>labelY-12&&e.clientY-r.top<Y(a.y)+Math.max(15,a.width*k/2);
  });
  if(id){$('pick').value=id;setLimits();draw();}
 };
}
const plots=[['v','plotV'],['a','plotA'],['gap','plotG']];
function setLimits(){
 plotLimits={};
 for (const [key] of plots){
  const vs=sides.flatMap(s=>run(s).frames.map(f=>f.cars[actor()]?.[key])).filter(Number.isFinite);
  if(!vs.length) continue;
  const low=Math.min(...vs,key==='gap'?Infinity:0),high=Math.max(...vs,0);
  const range=Math.max(high-low,.6);
  const step=[.2,.25,.5,1,2,2.5,5,10,20,50,100].find(x=>x*4>=range)||range/4;
  let lo=Math.floor(low/step)*step,hi=Math.ceil(high/step)*step;
  if(hi<=lo)hi=lo+step*2;
  plotLimits[key]={lo,hi,step};
 }
}
function plot(key,id) {
 const canvas=$(id),{c,w,h}=ctx(canvas);
 const limit=plotLimits[key], left=36,top=14, right=w-15, bottom=h-24;
 const X=t=>left+t/times[times.length-1]*(right-left);
 for(const s of sides) canvas.parentElement.querySelector('.'+s).textContent=s+' '+num(frame(s)?.cars[actor()]?.[key]);
 if(!limit){
  text(c,key==='gap'?'头车无前车':'无数据',w/2,h/2,'#9eb2c4',12);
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
   const v=f.cars[actor()]?.[key];
   if(Number.isFinite(v))pts.push([X(f.t),Y(v)]);
  }
  if(pts.length)path(c,pts,accent[s],s==='A'?2.25:1.85,s==='A'?[]:[5,4]);
 }
 path(c,[[X(time()),top-4],[X(time()),bottom+2]],'#d0dfe8b0',1.1);
 for(const s of sides) {
  const f=frame(s),v=f?.cars[actor()]?.[key];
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
choose(initial?.l||data.cases[0].id, initial?.r||data.cases[data.cases.length-1].id, 10.5,'ego');
if(document.fonts?.ready)document.fonts.ready.then(draw);
})();
