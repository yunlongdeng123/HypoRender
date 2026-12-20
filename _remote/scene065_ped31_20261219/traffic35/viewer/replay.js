'use strict';
(() => {
const $ = id => document.getElementById(id);
const D = JSON.parse($('payload').textContent);
const branches = {plain:'仅跟车',yield:'跟车 + 行人预测'};
const labels = {bev:'BEV 轨迹',left:'左前视',front:'正前视',right:'右前视',observer:'固定观察位'};
const views = ['left','front','right'];
const n = Object.values(D.counts).reduce((s,v)=>s+views.reduce((x,k)=>x+v[k],0),0);
const hasSide = D.counts.plain.observer + D.counts.yield.observer;
const hasMeta = !!Object.keys(D.items).length;
if(hasMeta)document.documentElement.style.setProperty('--ratio',D.width+'/'+D.height);
const clamp = (v,lo,hi)=>Math.max(lo,Math.min(v,hi));
const icon = name => '<svg aria-hidden="true"><use href="#'+name+'"/></svg>';
const el = (tag,cls,parent) => {
  const e = document.createElement(tag);
  e.className=cls;
  if(parent)parent.appendChild(e);
  return e;
};
let tick=D.contact, playing=false, timer, mark=hasMeta, zoomView=null, scale=1, point=null;
const tiles=[], enlarged=[];
const pad = v=>'raw'+String(v+70).padStart(3,'0');

function map(canvas,branch) {
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if(!w||!h)return;
  const dpr=Math.min(devicePixelRatio||1,3);
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  }
  const c=canvas.getContext('2d');
  c.setTransform(dpr,0,0,dpr,0,0);
  const z=Math.min(w/32,h/18.7), P=([x,y])=>[w*.5+(x-26.4)*z,h*.5-(y-4.15)*z];
  const line=(points,stroke,width=1,fill='',dash=[])=>{
    if(!points.length)return;
    c.beginPath();c.moveTo(...points[0]);for(const p of points.slice(1))c.lineTo(...p);
    if(fill){c.closePath();c.fillStyle=fill;c.fill()}
    if(stroke){c.lineWidth=width;c.strokeStyle=stroke;c.setLineDash(dash);c.stroke();c.setLineDash([])}
  };
  const disk=(x,y,r,fill,stroke='')=>{
    c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fillStyle=fill;c.fill();
    if(stroke){c.strokeStyle=stroke;c.lineWidth=1.5;c.stroke()}
  };
  const font=clamp(w*.032,9,15);
  c.font='bold '+font+'px Consolas,"Microsoft YaHei",sans-serif';
  c.textAlign='center';c.textBaseline='middle';c.lineJoin='round';
  const badge=(x,y,label,color)=>{
    const s=c.measureText(label).width+7;x=clamp(x,s/2+2,w-s/2-2);y=clamp(y,font*.8+2,h-font*.8-2);
    c.fillStyle='#050e1bed';c.beginPath();c.roundRect(x-s/2,y-font*.78,s,font*1.56,3);c.fill();
    c.fillStyle=color;c.fillText(label,x,y+.3);
  };
  c.fillStyle='#09192a';c.fillRect(0,0,w,h);
  for(const poly of D.geometry.road)line(poly.map(P),'',0,'#182f43');
  for(const poly of D.geometry.median)line(poly.map(P),'#3d5367',1,'#253a4c');
  c.fillStyle='#94adc313';
  for(let x=P([0,0])[0]%(5*z);x<w;x+=5*z)c.fillRect(x,0,1,h);
  for(let y=P([0,0])[1]%(5*z);y<h;y+=5*z)c.fillRect(0,y,w,1);
  for(const poly of D.geometry.cross){
    const pts=poly.map(P);line(pts,'#466079',.7,'#708ba418');c.save();c.clip();
    const [x1,y1]=pts[0],[x2,y2]=pts[1];
    c.translate(x1,y1);c.rotate(Math.atan2(y2-y1,x2-x1));
    c.fillStyle='#97b2ca42';
    for(let x=-z;x<Math.hypot(y2-y1,x2-x1)+z;x+=z*1.1)c.fillRect(x,-6*z,.5*z,12*z);
    c.restore();
  }
  for(const k of ['edge','white','yellow','dash']){
    for(const pts of D.geometry[k])line(pts.map(P),k==='yellow'?'#c7ae70':'#718da9',
      clamp(z*.1,.65,2.1),'',k==='dash'?[z*2.2,z*2.8]:[]);
  }
  const records=D.tracks[branch],hot=branch==='plain'&&tick>=D.contact;
  const colors=['#ffbc67',hot?'#ff8c74':'#f790bc','#64ebc0'];
  for(let j=0;j<3;j++){
    const path=records.map(f=>P(f[j]));
    line(path.slice(tick),colors[j]+'95',1.5,'',[4,4]);
    line(path.slice(0,tick+1),colors[j],clamp(z*.15,1.2,3));
  }
  for(let j=0;j<2;j++){
    const actor=records[tick][j],[x,y]=P(actor),[length,width]=D.dims[j];
    const a=length*z/2,b=width*z/2;
    c.save();c.translate(x,y);c.rotate(-actor[2]);
    c.fillStyle=colors[j];c.strokeStyle='#0c2031';c.lineWidth=1;
    c.beginPath();c.roundRect(-a,-b,2*a,2*b,Math.min(4,b*.25));c.fill();c.stroke();
    c.fillStyle='#102032b0';
    c.fillRect(a*.36,-b*.86,a*.28,1.72*b);
    c.fillRect(-a*.89,-b*.86,a*(j===1?.74:.29),1.72*b);
    c.fillStyle='#ffecc6';for(const d of [-.82,.51])c.fillRect(.86*a,b*d,.09*a,.31*b);
    c.restore();
    badge(x,y-b-font,'a'+(j===0?9:20),colors[j]);
  }
  const [px,py]=P(records[tick][2]);
  if(hot)disk(px,py,z*1.15,'#ff736b30','#ff947c');
  disk(px,py,.86*z,'#64ebc039');disk(px,py,.47*z,'#64ebc0');disk(px,py,.16*z,'#053846');
  badge(px+Math.max(2.65*z,font*2.2),py,'行人','#64ebc0');
  const x=font,y=h-font*1.08;
  line([[x,y-3],[x,y],[x+5*z,y],[x+5*z,y-3]],'#aac2d8',1);
  c.fillStyle='#aac2d8';c.fillText('5 m',x+5*z+1.6*font,y-2);
}

function tile(parent,b,v,big=false){
  const root=el(big?'div':'button','tile '+v,parent);
  const stage=el('div','stage',root), caption=el('div','caption',root);
  el('span','',caption).textContent=big?branches[b]:labels[v];
  const info=el('small','',caption);
  const data={root,b,v,big,stage,info};
  if(!big){
    root.setAttribute('aria-label',branches[b]+' · 放大'+labels[v]);
    root.addEventListener('click',()=>open(v));
  }else if(v!=='bev')stage.addEventListener('click',event=>{
    const r=stage.getBoundingClientRect();
    if(!data.image||!r.width)return;
    const [ox,oy]=data.offset||[0,0];
    point=[((event.clientX-r.left)/r.width-ox)/scale,((event.clientY-r.top)/r.height-oy)/scale];
    if(scale===1)scale=2;
    drawEnlarged();
  });
  if(v==='bev'){
    data.canvas=el('canvas','',stage);
    data.canvas.setAttribute('aria-label',branches[b]+'的车辆与行人轨迹');
  }else{
    data.overlay=el('div','projected',stage);data.overlay.hidden=true;
    data.empty=el('div','empty-card',stage);
    data.empty.innerHTML=icon('camera')+'<span></span>';
    data.placeholder=data.empty.lastChild;
  }
  return data;
}

function visibility(m){
  if(!m)return hasMeta?'待渲染':'媒体保留在优云';
  if(!m.box)return '行人在画外';
  if(m.fraction===null)return '无有效投影';
  if(m.fraction===0)return '行人不可见';
  return '行人 '+(m.fraction<.01?'&lt;1':m.fraction>.99&&m.fraction<1?'&gt;99':Math.round(m.fraction*100))+'%';
}

function paint(t){
  const {b,v,big,info,stage}=t;
  const expand=big?'':icon('expand');
  if(v==='bev'){
    map(t.canvas,b);info.innerHTML='实线已行驶 · 虚线后续'+expand;return;
  }
  const m=D.items[b+'/'+tick]?.[v];
  info.innerHTML=visibility(m)+expand;
  info.title=m&&m.fraction!==null?'行人可见率 '+(m.fraction*100).toFixed(2)+'% · '+m.pixels+' 个可见像素':'';
  if(!m?.src){
    t.image?.remove();t.image=null;t.src=null;t.overlay.hidden=true;t.empty.hidden=false;
    t.placeholder.textContent=m?'本地图像未载入':hasMeta?'此时刻待渲染':D.pending;
    return;
  }
  stage.style.setProperty('--ratio',m.width+'/'+m.height);
  if(t.src!==m.src){
    t.image?.remove();t.empty.hidden=true;t.overlay.hidden=true;
    const image=new Image();t.image=image;t.src=m.src;
    image.alt=branches[b]+' '+labels[v]+' '+pad(tick);
    image.onerror=()=>{if(t.image===image){t.placeholder.textContent='图像读取失败';t.empty.hidden=false;t.overlay.hidden=true}};
    stage.prepend(image);image.src=m.src;
  }
  const a=big?scale:1, box=m.box;
  const center=point&&big?point:box?[(box[0]+box[2])/(2*m.width),(box[1]+box[3])/(2*m.height)]:[.5,.5];
  const [ox,oy]=t.offset=center.map(x=>clamp(.5-x*a,1-a,0));
  t.image.style.width=(a*100)+'%';t.image.style.height=(a*100)+'%';
  t.image.style.left=(ox*100)+'%';t.image.style.top=(oy*100)+'%';
  t.overlay.hidden=!mark||!box;
  if(!t.overlay.hidden)Object.assign(t.overlay.style,{
    left:(100*(ox+a*box[0]/m.width))+'%',top:(100*(oy+a*box[1]/m.height))+'%',
    width:(100*a*(box[2]-box[0])/m.width)+'%',height:(100*a*(box[3]-box[1])/m.height)+'%'});
}

function drawEnlarged(){
  for(const t of enlarged)paint(t);
  $('zstamp').textContent=(tick/10).toFixed(1)+' s · '+pad(tick);
  for(const btn of $('levels').children)btn.setAttribute('aria-pressed',Number(btn.dataset.scale)===scale);
}
function open(v){
  zoomView=v;scale=1;point=null;
  $('zoomTitle').textContent=labels[v]+'对照';$('levels').hidden=v==='bev';
  $('zoom').querySelector('p').hidden=v==='bev';
  $('enlarged').replaceChildren();enlarged.length=0;
  for(const b in branches)enlarged.push(tile($('enlarged'),b,v,true));
  $('zoom').showModal();drawEnlarged();
}
function draw(){
  for(const slider of [$('time'),$('ztime')]){
    slider.value=tick;slider.style.setProperty('--fill',tick/80*100+'%');
    slider.setAttribute('aria-valuetext',(tick/10).toFixed(1)+' 秒');
  }
  $('seconds').textContent=(tick/10).toFixed(1)+' s';$('raw').textContent=pad(tick);
  for(const b in branches){
    const speed=D.tracks[b][tick][1][3],state=b==='plain'?
      tick<D.contact?'尚未接触':tick===D.contact?'首次接触':'已发生接触':
      tick>=50&&speed===0?'停车让行':tick>=49?'减速让行':'未接触';
    const tone=b==='plain'?(tick>=D.contact?'bad':''):'good';
    $(b+'Speed').innerHTML='皮卡 '+speed.toFixed(2)+' m/s · 已行驶 '+D.tracks[b][tick][1][4].toFixed(2)+' m<b class="'+tone+'">'+state+'</b>';
  }
  for(const t of tiles)if(t.root.offsetWidth)paint(t);
  for(const btn of $('samples').children)btn.setAttribute('aria-pressed',Number(btn.dataset.tick)===tick);
  $('details').textContent='raw070–150 · 81 个时刻 · 10 Hz'+(D.reused?.[tick]?' · 行人姿态取自 raw'+D.reused[tick]:'');
  if(zoomView)drawEnlarged();
}
function setPlaying(on){
  clearInterval(timer);playing=on;
  for(const b of [$('toggle'),$('zplay')]){
    b.innerHTML=icon(on?'pause':'play');b.setAttribute('aria-label',on?'暂停':'播放');
  }
  if(!on)return;
  if(tick===80){tick=0;draw()}
  timer=setInterval(()=>{tick++;draw();if(tick>=80)setPlaying(false)},100);
}
function seek(i){setPlaying(false);tick=clamp(i,0,80);draw()}
function mode(m){
  $('panels').dataset.mode=m;
  for(const btn of $('modes').children)btn.setAttribute('aria-pressed',btn.dataset.mode===m);
  draw();
}
for(const [b,label] of Object.entries(branches)){
  const panel=el('article','panel '+b,$('panels'));
  const header=el('div','panel-top',panel);
  el('h2','',header).textContent=label;
  el('div','metric',header).id=b+'Speed';
  const grid=el('div','grid',panel);
  for(const v in labels)tiles.push(tile(grid,b,v));
}
$('progress').innerHTML=hasMeta?Number(D.step)/1000+'K 原生 · 本地三目 <b>'+n+' / 486</b> 张'+(hasSide?' · 固定观察位 '+hasSide+' / 162':''):'<span class="empty">轨迹就绪 · 三目待生成</span>';
if(!hasMeta)$('progress').firstChild.textContent='轨迹就绪 · '+D.pending;
if(hasMeta && D.stage!=='full'){
  const sample=$('samples');
  sample.hidden=false;
  sample.textContent=D.stage==='four'?'独立时刻':'连续片段';
  const times=Object.keys(D.items).filter(k=>k.startsWith('plain/')).map(k=>Number(k.split('/')[1]));
  for(const i of times.filter((_,j)=>times.length<=6||j%4===0||j===times.length-1)){
    const btn=el('button','',sample);btn.textContent=pad(i);btn.dataset.tick=i;
  }
}
if(D.reused&&Object.keys(D.reused).length){
  $('limits').hidden=false;
  $('limits').textContent='免责声明　此处用原策略的世界状态重渲染，策略未读取新图像。raw145–150 复用了同一行人 raw135–140 的骨架姿态，世界位置和朝向仍取自仿真。原生渲染中仍可见近车拖影、路面暗痕和横向车辆偏色。';
}
$('locate').hidden=!hasMeta;
$('locate').setAttribute('aria-pressed',mark);
if(!hasMeta){
  for(const btn of $('modes').children)btn.hidden=btn.dataset.mode!=='bev';
}
$('locate').onclick=()=>{mark=!mark;$('locate').setAttribute('aria-pressed',mark);draw()};
$('modes').querySelector('[data-mode=observer]').hidden=!hasSide;
for(const btn of $('modes').children)btn.onclick=()=>mode(btn.dataset.mode);
for(const btn of $('levels').children)btn.onclick=()=>{scale=Number(btn.dataset.scale);point=null;drawEnlarged()};
$('close').onclick=()=>$('zoom').close();
$('zoom').onclose=()=>{zoomView=null;enlarged.length=0;$('enlarged').replaceChildren()};
$('zoom').onclick=e=>{if(e.target===$('zoom')&&e.clientY<$('zoom').getBoundingClientRect().top)$('zoom').close()};
for(const btn of document.querySelectorAll('[data-tick]'))btn.onclick=()=>seek(Number(btn.dataset.tick));
for(const bar of [$('time'),$('ztime')])bar.oninput=()=>seek(Number(bar.value));
$('toggle').onclick=$('zplay').onclick=()=>setPlaying(!playing);
$('next').onclick=()=>seek(tick+1);$('back').onclick=()=>seek(tick-1);
document.addEventListener('keydown',e=>{
  if(e.ctrlKey||e.altKey||e.metaKey)return;
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();seek(tick+(e.key==='ArrowLeft'?-1:1))}
  else if(e.code==='Space'){e.preventDefault();if(!e.repeat)setPlaying(!playing)}
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)setPlaying(false)});
window.addEventListener('resize',draw);
$('checks').textContent=Object.keys(branches).map(b=>branches[b]+'    '+Object.entries(D.counts[b]).map(([v,n])=>labels[v]+' '+n+'/81').join('    ')).join('\n')+
  '\n轨迹 SHA-256   '+D.pair+(D.manifest?'\n渲染清单 SHA-256   '+D.manifest:'')+
  (D.checkpoint?'\n训练状态 SHA-256   '+D.checkpoint:'')+(D.projection?'\n投影清单 SHA-256   '+D.projection:'');
mode(n?'all':hasSide?'observer':'bev');
})();
