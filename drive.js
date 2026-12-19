'use strict';
(() => {
  const $=id=>document.getElementById(id), all=q=>Array.from(document.querySelectorAll(q));
  const {geometry,episodes,paired}=window.DRIVING;
  const {abs,max,min,hypot,PI}=Math;
  const reduced=matchMedia('(prefers-reduced-motion:reduce)').matches;
  const ink={ego:'#48f4eb',9:'#ffbd72',20:'#fd92bd',3:'#7eacff',rear:'#9dc6ff',ped:'#69f1bc'};
  const neutral='#839ab5', bound=(n,a,b)=>min(b,max(a,n));
  const pos=(el,n)=>{el.value=n;el.style.setProperty('--pos',100*n/Number(el.max)+'%')};
  function toggle(el,on,label){
    el.classList.toggle('is-on',on);
    el.title=(on?'暂停':'播放')+label;
    el.setAttribute('aria-label',el.title);
  }
  function view(el){
    const w=el.clientWidth,h=el.clientHeight,d=bound(window.devicePixelRatio,1.5,3);
    if(el.width!==Math.round(w*d)||el.height!==Math.round(h*d)){
      el.width=Math.round(w*d);el.height=Math.round(h*d);
    }
    const ctx=el.getContext('2d');
    ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h);
    return {ctx,w,h};
  }
  function path(c,pts,stroke,width,fill,dash=[]){
    if(pts.length<2)return;
    c.beginPath();c.moveTo(...pts[0]);
    for(let i=1;i<pts.length;i++)c.lineTo(...pts[i]);
    if(fill){c.fillStyle=fill;c.fill()}
    if(stroke){c.strokeStyle=stroke;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([])}
  }
  function dot(c,x,y,r,fill){
    c.beginPath();c.arc(x,y,r,0,PI*2);c.fillStyle=fill;c.fill();
  }
  function label(c,x,y,str,color,size=11){
    c.font='600 '+size+'px Consolas,monospace';
    c.textAlign='center';c.textBaseline='middle';
    const w=c.measureText(str).width+10;
    c.fillStyle='#040e1cee';c.beginPath();c.roundRect(x-w/2,y-size*.8,w,size*1.6,3);c.fill();
    c.fillStyle=color;c.fillText(str,x,y+.5);
  }
  // P maps local metric XY to screen pixels. Both demos share the same road geometry.
  function street(c,w,h,P,z){
    c.fillStyle='#081322';c.fillRect(0,0,w,h);
    c.lineJoin='round';
    for(const points of geometry.road)path(c,points.map(P),null,0,'#172a3d');
    for(const points of geometry.median)path(c,points.map(P),'#435367',1,'#233341');
    const [x0,y0]=P([0,0]),step=5*z;
    c.fillStyle='#a7d6ea0a';
    for(let x=x0%step;x<w;x+=step)c.fillRect(x,0,1,h);
    for(let y=y0%step;y<h;y+=step)c.fillRect(0,y,w,1);
    for(const ar of geometry.cross){
      const poly=ar.map(P);
      path(c,poly,'#7694a475',.75,'#758b9f16');
      c.save();c.clip();
      let pair=[poly[0],poly[1]],n=0;
      for(let j=1;j<poly.length;j++){
        const a=poly[j-1],b=poly[j],d=hypot(a[0]-b[0],a[1]-b[1]);
        if(d>n){pair=[a,b];n=d}
      }
      const [a,b]=pair;
      c.translate(...a);c.rotate(Math.atan2(b[1]-a[1],b[0]-a[0]));
      c.fillStyle='#849aae48';
      for(let x=-z;x<n+z;x+=z*1.1)c.fillRect(x,-z*5,z*.48,z*10);
      c.restore();
    }
    for(const [kind,color,thick,dash] of [['edge','#6b899d',.17],['white','#5a7289',.105],['yellow','#d7b466',.145],['dash','#7990a5',.115,[z*2.2,z*2.8]]]){
      for(const line of geometry[kind])path(c,line.map(P),color,bound(z*thick,.8,2.2),null,dash);
    }
  }
  function vehicle(c,x,y,angle,length,width,paint,focus){
    c.save();c.translate(x,y);c.rotate(angle);
    const l=length/2,w=width/2,r=min(w*.45,3);
    if(focus){
      c.fillStyle=paint+'32';c.beginPath();c.roundRect(-l-3,-w-3,length+6,width+6,4);c.fill();
    }
    c.fillStyle=paint+(focus?'ef':'94');c.strokeStyle=paint;c.lineWidth=focus?1.4:1;
    c.beginPath();c.roundRect(-l,-w,length,width,[r*.5,r,r,r*.5]);c.fill();c.stroke();
    c.fillStyle='#091c31b0';
    c.fillRect(l*.24,-w*.76,l*.32,w*1.52);c.fillRect(-l*.69,-w*.73,l*.18,w*1.46);
    if(focus){c.fillStyle='#efffff';c.fillRect(l-1.7,-w*.65,1.35,w*1.3)}
    c.restore();
  }
  function journey(c,arr,i,paint,wide){
    const pts=arr.slice(0,i+1).filter(Boolean);
    path(c,pts,'#071422b8',wide+2);
    path(c,pts,paint,wide);
    path(c,arr.slice(i).filter(Boolean),paint+'b8',wide*.68,null,[3,4]);
  }

  const names=['左前视','正前视','右前视'];
  const modes={
    approach:['实测轨迹','俯视图中，实线为已走轨迹，虚线为后续轨迹。','查看跟车起点',70],
    follow:['闭环','自车根据三目前视跟随白色前车，停车后保持约 5.15 米净距。','对照制动干预',15],
    brake:['闭环','自车从 1.5 秒开始制动，后车在 1.6 秒调整加速度。相对自然跟车，后车纵向位置最多相差 0.83 米。','查看最大差值',52]
  };
  const rear=episodes.brake.frames.map((f,j)=>abs(f.p.rear[0]-episodes.follow.frames[j].p.rear[0]));
  const selects=all('[data-car]'),cams=all('[data-camera]'),seek=$('seek'),dialog=$('loupe'),bigSeek=dialog.querySelector('input');
  let key='approach',data=episodes[key],at=0,id='9',show=true,wide=false,activeCam=1,spots={};
  let frames=data.frames;
  const getSelected=()=>show?id:null;
  function drawMap(){
    const {ctx:c,w,h}=view($('street'));
    if(!w||!h)return;
    const p=frames[at].p,car=p.ego;
    const forward=wide?75:max(41,(p['20']?.[0]??p['9'][0]+17)-car[0]+8);
    const back=wide?66:key==='brake'?max(16,car[0]-p.rear[0]+8):13;
    const z=h/(forward+back);
    const x0=wide?4:car[0],y0=car[1];
    const P=([x,y])=>[w/2+(y0-y)*z,h-(x-x0+back)*z];
    street(c,w,h,P,z);
    const target=getSelected();
    for(const a of ['rear','9','3','20','ego']){
      if(!p[a])continue;
      const points=frames.map(f=>f.p[a]&&P(f.p[a]));
      journey(c,points,at,ink[a],a==='ego'?3:1.6);
    }
    spots={};
    const tags=[];
    for(const [a,pt] of Object.entries(p)){
      const [x,y]=P(pt);
      if(x<-25||y<-25||x>w+25||y>h+25)continue;
      const [kind,L,W]=data.actors[a];
      if(kind===2){
        dot(c,x,y,4,ink.ped+'50');dot(c,x,y,2.3,ink.ped);continue;
      }
      const selected=a===target||a==='ego',paint=ink[a]||neutral;
      vehicle(c,x,y,-PI/2-pt[2],max(L*z,6),max(W*z,3.5),paint,selected);
      if(['9','3','20'].includes(a))spots[a]=[x,y,max(11,W*z/2),max(13,L*z/2)];
      if(a==='ego'||a===target||a==='rear'&&key==='brake'){
        const dir=a==='3'?1:-1;
        const tx=bound(x+dir*(W*z/2+25),17,w-17);
        if(y>24&&y<h-21)tags.push([x,y,tx,a==='ego'?'EGO':a==='rear'?'后车':'a'+a,paint]);
      }
    }
    for(const [x,y,tx,name,color] of tags){
      path(c,[[x,y],[tx,y]],color,.85);
      label(c,tx,y,name,color,w<180?10:11);
    }
    const l=z*5<23?10:5,xx=w-12-l*z;
    path(c,[[xx,h-16],[xx,h-11],[w-12,h-11],[w-12,h-16]],'#e2effc',1.4);
    label(c,xx+l*z*.5,h-24,l+' m','#c6d9ee',10);
  }
  function plot(){
    const {ctx:c,w,h}=view($('speedChart'));
    if(!w||!h)return;
    const delta=key==='brake';
    const values=delta?rear:frames.map(f=>f.v*3.6);
    const xx=i=>6+(w-12)*i/(frames.length-1);
    const top=max(...values);
    const points=values.map((v,j)=>[xx(j),h-6-v/top*(h-14)]);
    if(delta){c.fillStyle='#6098f228';c.fillRect(xx(15),0,xx(30)-xx(15),h-5)}
    for(let j=0;j<=4;j++)path(c,[[xx(j*(frames.length-1)/4),6],[xx(j*(frames.length-1)/4),h-6]],'#233c52',1);
    const g=c.createLinearGradient(0,5,0,h);
    g.addColorStop(0,'#4fe6df50');g.addColorStop(1,'#4fe6df04');
    path(c,[...points,[w-6,h-5],[6,h-5]],null,0,g);
    path(c,points,'#63dedd',1.7);
    const [x,y]=points[at];
    path(c,[[x,3],[x,h-3]],'#b9f4ff',1);
    dot(c,x,y,6,'#69fbf533');dot(c,x,y,3.2,'#9ffefa');
    $('plotLabel').textContent=delta?'后车纵向位置差':'自车速度曲线';
    $('plotStatus').textContent=delta?rear[at].toFixed(2)+' m':(at/10).toFixed(1)+' s';
  }
  const strip=document.createElement('canvas');
  const ctx=strip.getContext('2d',{alpha:false});
  let buffered=false;
  function lens(canvas,k){
    const c=canvas.getContext('2d',{alpha:false}),w=canvas.width,h=canvas.height,W=strip.width/3;
    c.drawImage(strip,k*W,0,W,strip.height,0,0,w,h);
    if(!show)return;
    const box=frames[at].b[id]?.find(b=>b[0]===k);
    if(!box)return;
    const [,x,y,X,Y]=box;
    const scale=w/416,sz=min(10,(X-x)*.33,(Y-y)*.33);
    c.save();c.scale(scale,scale);
    c.lineWidth=1.6;c.strokeStyle=ink[id];c.shadowColor='#000e';c.shadowBlur=3;
    for(const [a,b,dx,dy] of [[x,y,1,1],[x,Y,1,-1],[X,y,-1,1],[X,Y,-1,-1]]){
      c.beginPath();c.moveTo(a+dx*sz,b);c.lineTo(a,b);c.lineTo(a,b+dy*sz);c.stroke();
    }
    c.shadowBlur=0;
    label(c,bound((x+X)/2,18,398),max(y-11,10),'a'+id,ink[id],11);
    c.restore();
  }
  function paint(){
    drawMap();plot();
    if(buffered){
      cams.forEach((btn,k)=>lens(btn.querySelector('canvas'),k));
      if(dialog.open)lens(dialog.querySelector('canvas'),activeCam);
    }
    const r=frames[at];
    const absent=show&&!r.b[id]?.length;
    $('description').textContent=absent?'该帧没有所选车辆的投影标注。':modes[key][1];
    $('velocity').textContent=(r.v*3.6).toFixed(1);
    $('distance').textContent=r.g.toFixed(2);
    for(const range of [seek,bigSeek]){
      pos(range,at);
      range.setAttribute('aria-valuetext','第 '+at+' 帧，'+(at/10).toFixed(1)+' 秒');
    }
    $('timer').textContent=(at/10).toFixed(1)+' / '+((frames.length-1)/10).toFixed(1)+' s';
    dialog.querySelector('output').textContent=(at/10).toFixed(1)+' s';
    $('drive').dataset.frame=at;
  }
  function highlight(chosen,yes){
    id=chosen;show=yes;
    for(const btn of selects)btn.setAttribute('aria-pressed',String(btn.dataset.car===id&&show));
    $('clean').textContent=show?'隐藏框':'显示框';
    $('clean').setAttribute('aria-pressed',String(!show));
    paint();
  }
  selects.forEach(btn=>btn.onclick=()=>highlight(btn.dataset.car,true));
  $('clean').onclick=()=>highlight(id,!show);
  $('wide').onclick=()=>{
    wide=!wide;$('wide').setAttribute('aria-pressed',String(wide));
    $('wide').textContent=wide?'跟随':'全景';drawMap();
  };
  function hit(e){
    return Object.keys(spots).find(a=>{
      const [x,y,w,h]=spots[a];
      return abs(x-e.offsetX)<w&&abs(y-e.offsetY)<h;
    });
  }
  $('street').onclick=e=>{const a=hit(e);if(a)highlight(a,true)};
  $('street').onpointermove=e=>{$('street').style.cursor=hit(e)?'pointer':''};
  cams.forEach((btn,k)=>btn.onclick=()=>{
    activeCam=k;dialog.querySelector('span').textContent=names[k];
    dialog.showModal();paint();
  });
  dialog.querySelector(':scope > button').onclick=()=>dialog.close();
  dialog.onclick=e=>{if(e.target===dialog)dialog.close()};
  dialog.onclose=()=>sync();

  // One packed video. The same decoded frame drives all views, poses and plots.
  let stream=null,wanted=!reduced,onscreen=true,rate=1,ready=false,serial=0;
  const sources=new Map(),notice=document.querySelector('.notice');
  function buttons(){
    for(const el of [$('go'),dialog.querySelector('.toggle')])toggle(el,!!stream&&!stream.paused,'回合');
  }
  function sync(){
    if(!stream)return;
    if(wanted&&(onscreen||dialog.open)&&!document.hidden){
      stream.play().catch(buttons);
    }else stream.pause();
    buttons();
  }
  function jump(j){
    if(!ready)return;
    const n=bound(j,0,frames.length-1);
    wanted=false;sync();
    stream.currentTime=(n+.25)/10;
  }
  function action(){wanted=!stream||stream.paused;sync()}
  $('go').onclick=dialog.querySelector('.toggle').onclick=action;
  $('prev').onclick=()=>jump(at-1);$('next').onclick=()=>jump(at+1);
  seek.oninput=bigSeek.oninput=e=>jump(Number(e.target.value));
  $('speedChart').onclick=e=>jump(Math.round((frames.length-1)*bound((e.offsetX-6)/(e.target.clientWidth-12),0,1)));
  $('pace').onclick=()=>{
    rate=rate===1?.5:rate===.5?2:1;$('pace').textContent=rate+'×';
    if(stream)stream.playbackRate=rate;
  };
  function src(name){
    const url='assets/drive/'+name+'.mp4';
    if(location.protocol==='file:')return Promise.resolve(url);
    if(!sources.has(name))sources.set(name,fetch(url).then(r=>{
      if(!r.ok)throw Error('HTTP '+r.status);
      return r.blob();
    }).then(blob=>URL.createObjectURL(blob)).catch(()=>{sources.delete(name);return url}));
    return sources.get(name);
  }
  async function load(name,start=0){
    const version=++serial;
    if(stream){stream.pause();stream.removeAttribute('src');stream.load();stream.remove()}
    key=name;data=episodes[name];frames=data.frames;at=0;buffered=ready=false;
    notice.hidden=true;seek.disabled=bigSeek.disabled=true;
    $('drive').dataset.trip=key;
    for(const el of all('[data-trip]'))el.setAttribute('aria-pressed',String(el.dataset.trip===name));
    $('source').textContent=modes[key][0];$('description').textContent=modes[key][1];
    $('cameraMethod').textContent=key==='approach'
      ? '三目画面 · 3DGS 重建 + 扩散后处理'
      : '三目画面 · 3DGS 在线渲染 + 离线扩散外观';
    $('cue').textContent=modes[key][2]+' ↗';
    seek.max=bigSeek.max=frames.length-1;
    const vid=document.createElement('video');stream=vid;
    vid.playsInline=vid.muted=vid.loop=true;vid.preload='auto';
    vid.hidden=true;$('drive').append(vid);
    vid.onplay=vid.onpause=()=>{if(vid===stream)buttons()};
    vid.onerror=()=>{if(vid===stream){notice.hidden=false;buttons()}};
    function stamp(el,i){
      if(version!==serial)return;
      if(el===vid&&(vid.seeking||vid.readyState<2))return;
      if((el===vid&&strip.width!==el.videoWidth)||!buffered){
        strip.width=el.videoWidth||el.naturalWidth;strip.height=el.videoHeight||el.naturalHeight;
      }
      ctx.drawImage(el,0,0);at=bound(i,0,frames.length-1);buffered=true;paint();
    }
    cams.forEach(btn=>btn.querySelector('canvas').getContext('2d').clearRect(0,0,624,360));
    paint();buttons();
    const poster=new Image();
    poster.onload=()=>{if(!ready&&version===serial)stamp(poster,0)};
    poster.src='assets/drive/'+name+'.webp';
    const initial=bound(start,0,frames.length-1);
    vid.onloadeddata=()=>{
      if(version!==serial)return;
      ready=true;seek.disabled=bigSeek.disabled=false;vid.playbackRate=rate;
      if(initial)vid.currentTime=(initial+.25)/10;
      else stamp(vid,0);
      sync();
    };
    let lastSeek=-1;
    vid.onseeked=()=>{
      if(vid.seeking||version!==serial)return;
      lastSeek=Math.floor(vid.currentTime*10+.0001);
      stamp(vid,lastSeek);
    };
    if(vid.requestVideoFrameCallback){
      vid.requestVideoFrameCallback(function onframe(_,meta){
        if(version!==serial)return;
        const n=Math.round(meta.mediaTime*10);
        if(!vid.paused||lastSeek===n||lastSeek===-1)stamp(vid,n);
        vid.requestVideoFrameCallback(onframe);
      });
    }else{
      vid.addEventListener('play',function step(){
        if(version!==serial||vid.paused)return;
        const n=Math.floor(vid.currentTime*10+.0001);
        if(at!==n)stamp(vid,n);
        requestAnimationFrame(step);
      });
    }
    const url=await src(name);if(version!==serial)return;
    vid.src=url;vid.load();
  }
  for(const btn of all('[data-trip]'))btn.onclick=()=>{
    const next=btn.dataset.trip;
    if(next===key)return;
    const n=next==='approach'?0:key==='approach'?0:at;
    if(key==='approach'||next==='approach')wanted=!reduced;
    load(next,n);
  };
  $('cue').onclick=()=>{
    if(key==='follow'){wanted=false;load('brake',15)}
    else jump(modes[key][3]);
  };
  $('again').onclick=()=>load(key,at);
  const visible=(el,callback)=>{
    if('IntersectionObserver' in window)new IntersectionObserver(([v])=>callback(v.isIntersecting)).observe(el);
  };
  visible(document.querySelector('.rig'),v=>{onscreen=v;sync()});
  document.addEventListener('visibilitychange',sync);
  const query=new URLSearchParams(location.search);
  const first=query.get('trip');
  const start=Number(query.get('frame'));
  if(query.has('frame')&&Number.isInteger(start))wanted=false;
  if(['3','9','20'].includes(query.get('car')))highlight(query.get('car'),true);
  // Deep links into a later section should not compete with a full driving clip.
  function startDrive(){
    if(!stream)load(Object.hasOwn(modes,first)?first:'approach',Number.isInteger(start)?start:0);
  }
  if(['#editing','#recam','#comparison','#feedback','#benchmarks','#research'].includes(location.hash)&&window.IntersectionObserver){
    const rig=document.querySelector('.rig');
    const observer=new IntersectionObserver(([entry])=>{
      if(entry.isIntersecting){observer.disconnect();startDrive()}
    });
    window.addEventListener('load',()=>{
      // The browser may still be scrolling to the requested anchor.
      setTimeout(()=>observer.observe(rig),650);
    },{once:true});
    $('drive').addEventListener('pointerdown',startDrive,{once:true});
    $('drive').addEventListener('focusin',startDrive,{once:true});
  }else startDrive();

  // Paired, already-scored simulations. Both share the very same pedestrian track.
  const pair=$('pairTime');
  let tick=68,running=!reduced,visiblePair=false,clock=0,token=0;
  function side(on){
    const f=paired[on].frames;
    const {ctx:c,w,h}=view($(on?'yield':'plain'));
    if(!w||!h)return;
    const z=min(w/29,h/13.5),P=([x,y])=>[w*.43+(x-25)*z,h*.59-y*z];
    street(c,w,h,P,z);
    const hot=!on&&tick>=paired[0].first;
    for(let j=0;j<3;j++){
      const a=f[tick][j],paint=[ink[9],hot?'#ff785e':ink[20],ink.ped][j];
      const [x,y]=P(a);
      journey(c,f.map(r=>P(r[j])),tick,paint,2.2);
      if(j===2){
        dot(c,x,y,z*.8,paint+'33');dot(c,x,y,z*.42,paint);dot(c,x,y,z*.17,'#053846');
        if(y>15)label(c,min(w-22,x+32),y,'行人',paint);
      }else{
        vehicle(c,x,y,-a[2],paired.dims[j][0]*z,paired.dims[j][1]*z,paint,j===1);
        label(c,x,y-z*1.85,j?'a20':'a9',paint);
      }
    }
    if(hot){
      const [x,y]=P(f[tick][2]);
      c.strokeStyle='#ff896c';c.lineWidth=1.8;c.beginPath();c.arc(x,y,1.4*z,0,2*PI);c.stroke();
    }
    const state=tick<30?'等待起步':tick<36?'皮卡起步':hot?'发生接触':on&&tick>=65?'停车让行':on&&tick>=51?'减速让行':'车队起步';
    label(c,44,19,state,hot?'#ff907e':on?'#85f7d6':'#dae8fc',12);
  }
  function paintPair(){
    side(0);side(1);pos(pair,tick);$('pairLabel').textContent=(tick/10).toFixed(1)+' / 8.0 s';
    toggle($('pairPlay'),running,'让行对照');
  }
  function cycle(){
    clearTimeout(token);paintPair();
    if(!visiblePair||!running||document.hidden)return;
    token=setTimeout(()=>{tick=tick===80?0:tick+1;cycle()},tick===80?1400:100);
  }
  pair.oninput=()=>{running=false;tick=Number(pair.value);cycle()};
  $('pairPlay').onclick=()=>{running=!running;cycle()};
  $('impact').onclick=()=>{running=false;tick=paired[0].first;cycle()};
  visible(document.querySelector('.pairs'),v=>{
    if(v&&running&&!clock++){tick=28}
    visiblePair=v;cycle();
  });
  document.addEventListener('visibilitychange',cycle);
  if(window.ResizeObserver){
    const ro=new ResizeObserver(()=>{paint();paintPair()});
    ro.observe($('map'));ro.observe(document.querySelector('.pairs'));
  }else addEventListener('resize',()=>{paint();paintPair()});
  paintPair();
})();
