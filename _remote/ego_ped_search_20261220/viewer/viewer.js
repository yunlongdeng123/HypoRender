(() => {
'use strict';
const $=s=>document.getElementById(s), D=JSON.parse($('data').textContent), F=D.frames;
const h=F.findIndex(f=>f.raw===D.hit_raw), last=F.length-1;
const labels={log:'原轨迹',coast:'保持起始速度',brake:'自车制动'};
const colors={log:'#68b3ff',coast:'#ff8a79',brake:'#5ce2bd',ped:'#ffda83'};
const modes=Object.keys(labels), pad=r=>'raw'+String(r).padStart(3,'0');
const fmt=n=>n.toFixed(2), gap=n=>n<=0?'相交':n<.01?'<0.01 m':fmt(n)+' m';
const clamp=(x,min,max)=>Math.max(min,Math.min(max,x));
let i=h, running=false, timer, focus='all', solo=null, z=1, mark=true, anchor=null, current=null;
$('scene').textContent=D.scene;
$('range').textContent=pad(F[0].raw)+' – '+pad(F[last].raw)+' · '+F.length+' 帧';
$('step').max=last;
$('end').textContent=fmt(F[last].t)+' s';
$('hit').textContent=D.hit_s.toFixed(3)+' s · 匀速首次相交';
if(D.stop){
  $('stopTest').hidden=false;
  const trials=D.stop.trials;
  for(const dt of [...new Set(trials.map(t=>t.ped_delay))]){
    const tr=$('stopRows').insertRow();
    tr.insertCell().textContent=dt===0?'原时序':'推迟 '+dt.toFixed(1)+' 秒';
    for(const w of [0,1]){
      const row=tr.insertCell(),v=trials.find(r=>r.ped_delay===dt&&r.extra_wait===w);
      const hit=v.hit_after_stop_s!==null;
      row.textContent=hit?fmt(v.hit_after_stop_s)+' 秒相交':fmt(v.min_gap_m)+' m';
      row.style.color=hit?colors.coast:colors.brake;
    }
  }
}
$('mark').style.left='calc('+(100*h/last)+'% + '+(7.5-15*h/last)+'px)';
const noMedia=!D.available;
document.body.classList.toggle('trajectory',noMedia);
document.querySelector('.photo').hidden=noMedia;
if(noMedia)document.querySelector('.plan h2').textContent='俯视轨迹 · 几何推演';
$('provenance').textContent=[
  'Waymo  '+D.context,'行人轨迹 ID  '+D.actor,
  '首个相交显示帧  '+pad(D.hit_raw)+' · '+fmt(F[h].t)+' s',
  '实拍图片  '+D.available+' / '+F.length,
  '输入 JSON SHA-256  '+D.input_sha256
].join('\n');
$('disclaimer').textContent='免责声明　'+(noMedia?'轻量版只展示俯视轨迹，实拍图单独保留。':'正前视来自 Waymo 实拍。')+
  '实拍日志未发生碰撞。匀速、制动与停车后起步均为几何推演，相交指有向框重叠。标注框不代表完整轮廓。过街延迟和起步参数由本场景探索得到，未运行 UniAD 或生成反事实相机图像。';
for(const text of D.notes||[]){
  const item=document.createElement('li');item.textContent=text;
  $('notes').hidden=false;$('notes').append(item);
}
for(const s of D.sources||[]){
  const a=document.createElement('a');a.textContent=s.label+' ↗';a.href=s.url;
  a.target='_blank';a.rel='noopener noreferrer';
  $('links').hidden=false;$('links').append(a);
}
const legend=document.querySelector('.legend');
if(F.some(f=>f.peers?.length)){
  const tag=document.createElement('span');
  tag.style.color='#a2d7b4';tag.textContent='其他行人';legend.insertBefore(tag,legend.lastChild);
}
const variants={
  log:'实测自车位姿',
  coast:'初速 '+fmt(D.speed)+' m/s',
  brake:'延迟 '+fmt(D.delay)+' s · 减速度 '+fmt(D.brake)+' m/s²'
};
const cards={};
for(const k of modes){
  const card=document.createElement('button');
  card.style.setProperty('--tone',colors[k]);
  card.dataset.key=k;
  card.innerHTML='<b><i class="dot"></i>'+labels[k]+'</b><strong></strong><span>'+variants[k]+'</span><small>全程最小 '+gap(D.gaps[k])+'</small>';
  card.onclick=()=>{solo=solo===k?null:k;render()};
  cards[k]=card;document.querySelector('.results').append(card);
}

function camera(f){
  if(noMedia)return;
  const b=f.bbox;
  const box=$('box'),error=$('fallback');
  $('imageTag').textContent=b?'原图框高 '+Math.round(b[3]-b[1])+' px':'无行人标注框';
  if(current?.name!==f.image){
    $('imageLayer').replaceChildren();
    current={name:f.image,img:null};
    error.hidden=!!f.image;
    if(!f.image)error.textContent='该帧未提供实拍图';
    else{
      const img=new Image();current.img=img;
      img.alt='Waymo 正前视 '+pad(f.raw);
      img.onerror=()=>{
        if(img===current.img){
          box.hidden=true;img.hidden=true;error.textContent='实拍图读取失败';error.hidden=false;
        }
      };
      $('imageLayer').append(img);img.src=f.image;
    }
  }
  box.hidden=!mark||!b||!f.image||!error.hidden;
  if(!current.img)return;
  const [cx,cy]=anchor||(b?[(b[0]+b[2])/3840,(b[1]+b[3])/2560]:[.5,.5]);
  const x=clamp(.5-cx*z,1-z,0),y=clamp(.5-cy*z,1-z,0);
  const pct=v=>(100*v)+'%';
  Object.assign(current.img.style,{width:pct(z),height:pct(z),left:pct(x),top:pct(y)});
  if(!box.hidden)Object.assign(box.style,{left:pct(x+b[0]/1920*z),top:pct(y+b[1]/1280*z),
    width:pct((b[2]-b[0])/1920*z),height:pct((b[3]-b[1])/1280*z)});
  current.offset=[x,y];
}
$('viewport').onclick=e=>{
  if(!current?.img)return;
  const [x,y]=current.offset, r=$('viewport').getBoundingClientRect();
  anchor=[((e.clientX-r.left)/r.width-x)/z,((e.clientY-r.top)/r.height-y)/z];
  zoom(z===1?2:z);
};
function zoom(value){
  z=value;
  for(const b of $('zoom').children)b.setAttribute('aria-pressed',Number(b.dataset.z)===z);
  $('viewport').classList.toggle('zoomed',z>1);
  camera(F[i]);
}
for(const b of $('zoom').children)b.onclick=()=>{anchor=null;zoom(Number(b.dataset.z))};
$('annotate').onclick=()=>{mark=!mark;$('annotate').setAttribute('aria-pressed',mark);camera(F[i])};
for(const b of $('view').children)b.onclick=()=>{
  focus=b.dataset.focus;
  for(const t of $('view').children)t.setAttribute('aria-pressed',t===b);
  map();
};

const canvas=$('bev'), c=canvas.getContext('2d');
const tracks=[...modes,'ped'];
function bounds(points){
  const values=axis=>points.map(p=>p[axis]);
  const xs=values(0),ys=values(1);
  return [Math.min(...xs),Math.max(...xs),Math.min(...ys),Math.max(...ys)];
}
const all=bounds(F.flatMap(f=>tracks.map(k=>f[k])));
function map(){
  const frame=F[i], w=canvas.clientWidth, height=canvas.clientHeight;
  if(!w||!height)return;
  const ratio=Math.max(1,window.devicePixelRatio||1);
  if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(height*ratio)){
    canvas.width=Math.round(w*ratio);canvas.height=Math.round(height*ratio);
  }
  c.setTransform(ratio,0,0,ratio,0,0);
  c.clearRect(0,0,w,height);
  const selected=solo?[solo]:modes;
  const [x0,x1,y0,y1]=focus==='all'?all:bounds([frame.ped,...selected.map(k=>frame[k])]);
  const m=Math.min((w-28)/(x1-x0+10),(height-48)/(y1-y0+7));
  const ox=w/2-(x0+x1)*.5*m, oy=height/2+(y0+y1)*.5*m;
  const X=x=>ox+x*m,Y=y=>oy-y*m;
  c.lineCap='round';c.lineJoin='round';
  function path(points,color,width,dash=[]){
    if(points.length<2)return;
    c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.beginPath();
    points.forEach(([x,y],j)=>j?c.lineTo(X(x),Y(y)):c.moveTo(X(x),Y(y)));
    c.stroke();c.setLineDash([]);
  }
  const unit=m>23?1:m>11?2:m>4?5:10;
  c.strokeStyle='#263c4e';c.lineWidth=.75;
  c.beginPath();
  for(let x=ox%(m*unit);x<w;x+=m*unit){c.moveTo(x,0);c.lineTo(x,height)}
  for(let y=oy%(m*unit);y<height;y+=m*unit){c.moveTo(0,y);c.lineTo(w,y)}
  c.stroke();
  function body([x,y,yaw,l,b],color,fill,weight=1,pattern=[]){
    c.save();c.translate(X(x),Y(y));c.rotate(-yaw);
    c.strokeStyle=color;c.fillStyle=fill;c.lineWidth=weight;c.setLineDash(pattern);
    c.fillRect(-l*m/2,-b*m/2,l*m,b*m);
    c.strokeRect(-l*m/2,-b*m/2,l*m,b*m);
    c.setLineDash([]);c.fillStyle=color;
    if(l>2)c.fillRect(.27*l*m,-.34*b*m,Math.max(1.25,.06*l*m),.68*b*m);
    c.restore();
  }
  for(const a of frame.others)body(a,'#5d7385','#354c5f9e');
  for(const p of frame.peers||[])body(p,'#a2d7b4','#84c99b9b');
  for(const k of [...selected,'ped']){
    const line=F.map(f=>f[k]);
    path(line.slice(i),colors[k]+'be',1.6,[5,5]);
    path(line.slice(0,i+1),colors[k],k==='ped'?2:2.4);
  }
  // Identical poses may belong to several policies. Never shift the footprint.
  for(const k of selected){
    body(frame[k],colors[k],colors[k]+'3d',2);
  }
  const p=frame.ped, px=X(p[0]),py=Y(p[1]);
  const hit=selected.includes('coast')&&frame.gaps.coast<=0;
  const radius=Math.max(7,.68*m);
  c.strokeStyle=hit?colors.coast:colors.ped+'8f';c.lineWidth=2;
  c.beginPath();c.arc(px,py,radius,0,2*Math.PI);c.stroke();
  body(p,colors.ped,colors.ped+'b9',1.5);
  function label(x,y,text,color){
    c.font='600 12px "Segoe UI","Microsoft YaHei UI",sans-serif';
    const l=c.measureText(text).width+14;
    const left=clamp(x-l/2,5,w-l-5),top=clamp(y-11,4,height-26);
    c.fillStyle='#07121ef2';c.fillRect(left,top,l,22);
    c.textAlign='left';c.textBaseline='middle';c.fillStyle=color;
    c.fillText(text,left+7,top+11);
  }
  label(px,py-radius-18,hit?'匀速 · 相交':'目标行人',hit?colors.coast:colors.ped);
  // The origin can fall outside the frame in local mode.
  if(X(0)>16&&X(0)<w-10&&Y(0)>8&&Y(0)<height-50){
    label(X(0),Y(0)+1.25*m+17,'起点','#b6cada');
  }
  label(w-56,20,'起始前方 →','#bcd3e6');
  const scale=[1,2,5,10,20,50].filter(n=>n*m<=w*.19).pop()||1;
  const y=height-19;
  c.strokeStyle='#c4d6e7';c.lineWidth=1.5;c.beginPath();
  for(const x of [16,16+scale*m]){c.moveTo(x,y-4);c.lineTo(x,y+4)}
  c.moveTo(16,y);c.lineTo(16+scale*m,y);c.stroke();
  c.textAlign='left';c.fillStyle='#c4d6e7';c.fillText(scale+' m',24+scale*m,y);
}
function render(){
  const f=F[i];
  $('time').textContent=fmt(f.t)+' s';
  $('raw').textContent=pad(f.raw);
  $('step').value=i;
  $('step').style.setProperty('--played',(100*i/last)+'%');
  $('step').setAttribute('aria-valuetext',fmt(f.t)+' 秒 · '+pad(f.raw));
  $('prev').disabled=i===0;$('next').disabled=i===last;
  for(const k of modes){
    cards[k].setAttribute('aria-pressed',solo===k);
    cards[k].querySelector('strong').textContent=gap(f.gaps[k]);
  }
  camera(f);map();
}
function play(value){
  clearTimeout(timer);running=value;
  $('play').setAttribute('aria-label',running?'暂停':'播放');
  $('playPath').setAttribute('d',running?'M6 4H10V20H6ZM14 4H18V20H14Z':'M7 4L21 12L7 20Z');
  if(!running)return;
  if(i===last){i=0;render()}
  const step=()=>{
    if(i>=last)return play(false);
    timer=setTimeout(()=>{i++;render();step()},(F[i+1].t-F[i].t)*1000);
  };
  step();
}
function seek(value){play(false);i=clamp(value,0,last);render()}
$('play').onclick=()=>play(!running);
$('step').oninput=e=>seek(Number(e.target.value));
$('prev').onclick=()=>seek(i-1);$('next').onclick=()=>seek(i+1);
$('begin').onclick=()=>seek(0);$('end').onclick=()=>seek(last);
$('hit').onclick=()=>{solo=null;anchor=null;seek(h)};
document.addEventListener('keydown',e=>{
  if(e.metaKey||e.altKey||e.ctrlKey)return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();seek(i+(e.key==='ArrowLeft'?-1:1))}
  if(e.code==='Space'){e.preventDefault();if(!e.repeat)play(!running)}
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)play(false)});
new ResizeObserver(map).observe(canvas);
render();
})();
