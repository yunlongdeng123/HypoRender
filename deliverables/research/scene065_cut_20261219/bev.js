'use strict';
const $=id=>document.getElementById(id), sec=n=>'raw'+String(n).padStart(3,'0'), M=BEV;
const groups=[
 ['原规划','plan','SparseDrive · 原控制器','左侧 a17 保持原轨，右侧向左加塞。两组均重算 10 Hz 控制，并与原回合逐帧核对。',50],
 ['日志轨迹','log','自车按日志运动','只修改 a17。正常行驶全段最小间距 1.30 米，固定加塞后原自车轨迹在 raw054 与 a17 相交。',45],
 ['日志跟踪','teacher','原控制器跟踪日志路径','用日志后轴路径校准控制器，按 2 Hz 更新地图目标。接管后只重算自车动作，a17 轨迹独立。',45],
 ['更换控制器','ilqr_local','冻结规划 · iLQR','更换控制器，保留局部相对规划。固定世界目标的另一组 iLQR 对照也在相同帧接触。',50],
 ['取消横向规划','no_lateral','横向规划置零','保留纵向规划，观察到最后一份规划执行完首个 0.5 秒。未加塞组避开原接触，加塞组仍撞。',50],
 ['单独改转向','lat10','地图车道控制','从 raw010 起替换转向，保留 SparseDrive 回合的纵向动作。只比到各自原接触帧。',50],
 ['单独改制动','long10','真值跟驰 · 原转向','从 raw010 起替换纵向指令，保留原转向序列。只比到原接触帧，后续看完整接管实验。',50],
 ['接管时刻','at40_5','两种接管时刻','两组都让 a17 加塞。沿用原动作到指定帧，切换至 2 Hz 物体跟驰及 10 Hz 车道控制。a0、a4 同时响应。',45],
 ['追尾传递','rear1','后车响应','自车均从 raw010 开始根据物体跟驰。后车按日志回放时 a0 追尾自车，单独接管 a0 后 a4 追尾 a0。',108],
 ['双后车响应','rear2','后车响应','只改变 a4 的响应。两组自车在首次接触前的轨迹相同。两辆后车均跟驰时，至 raw198 未发现相关接触。',142],
 ['物体级基准','both','IDM 跟驰 · 双后车响应','自车从 raw010 起读取当前和过去的物体状态。后车使用延迟 0.5 秒的观测。加塞组与 a17 全程最小车框间距 2.05 米。',50]
];
let frame=50,timer=null,active,views,baseTime=0,baseFrame=0;
const col={ego:'#6ee5cd',a17:'#ffbb69',a0:'#8ccaff',a4:'#8ccaff'};
const display=n=>n==='ego'?'自车':n;
const eventText=c=>c.hit?sec(c.end)+'　'+c.hit.pair.map(display).join(' × '):'至 '+sec(c.end)+' 无接触';
const button=(name,func)=>{const e=document.createElement('button');e.textContent=name;e.onclick=func;return e};
function select(mode,jump,swap){
 stop();
 const g=groups.find(a=>a[1]===mode);
 active=mode;
 views=['base_'+mode,'L1_'+mode];
 let captions=['未加塞','a17 加塞'];
 if(mode==='at40_5'){
  const t=swap||40,comp=t===50?45:t+5;
  views=['L1_at'+Math.min(comp,t)+'_5','L1_at'+Math.max(comp,t)+'_5'];
  captions=views.map(v=>'固定加塞 · '+sec(+v.split('at')[1].split('_')[0])+' 接管');
 }
 if(mode==='rear1'||mode==='rear2'){
  views=mode==='rear1'?['L1_follow','L1_rear1']:['L1_rear1','L1_rear2'];
  captions=mode==='rear1'?['后车按日志运动','a0 响应']:['a0 响应','a0 与 a4 响应'];
 }
 if(mode==='both') views=['base_rear2','L1_rear2'];
 $('desc').textContent=g[3];
 [...$('groups').children].forEach((e,i)=>e.setAttribute('aria-pressed',groups[i][1]===mode));
 const end=Math.max(...views.map(k=>M.cases[k].end));
 $('seek').max=end;
 $('keys').replaceChildren();
 const list=new Set([10,25,40,45,50,...views.map(k=>M.cases[k].end)]);
 if(end>105) [110,149].forEach(x=>list.add(x));
 [...list].sort((a,b)=>a-b).filter(x=>x<=end).forEach(x=>$('keys').append(button(sec(x),()=>{stop();draw(x)})));
 views.forEach((k,i)=>{
   $('head'+i).textContent=captions[i];
   $('sub'+i).textContent=g[2];
   let e=$('end'+i);
   e.className=M.cases[k].hit?'bad':'good';e.textContent=eventText(M.cases[k]);
 });
 draw(jump===undefined?g[4]:jump);
}
function draw(t){
 frame=Math.max(0,Math.min(t,+$('seek').max));$('seek').value=frame;$('stamp').textContent=sec(frame);
 [...$('keys').children].forEach(b=>b.setAttribute('aria-pressed',b.textContent===sec(frame)));
 views.forEach((k,i)=>{
  const c=M.cases[k],tr=M.traces[k],n=Math.min(frame,c.end),e=tr.ego[n];
  const arr=[sec(n)+(n<frame?' 已停':'')+'','速度 '+e[3].toFixed(2)+' m/s',(e[4]<0?'左偏 ':'右偏 ')+Math.abs(e[4]).toFixed(2)+' m',e[6]==null?'指令 —':'加速度 '+e[6].toFixed(2)+' m/s²'];
  $('m'+i).innerHTML=arr.map(x=>'<span>'+x+'</span>').join('');
  paint($('map'+i),k,n);
 });
}
function paint(canvas,key,n){
 const stage=M.cases[key],tr=M.traces[key],cut=key.startsWith('L1_'),own=tr.ego[n],hit=n===stage.end&&stage.hit,scale=window.devicePixelRatio||1;
 const W=canvas.clientWidth,H=canvas.clientHeight;
 canvas.width=W*scale;canvas.height=H*scale;
 const c=canvas.getContext('2d');c.scale(scale,scale);
 const chart=W>=465,side=chart?Math.min(W*.54,350):W;
 const rear=(active==='rear1'||active==='rear2')&&n>=85, near=(!rear&&n>=42&&n<76);
 const span=rear?46:near?24:(active==='plan'&&n<30?42:35),unit=H/span;
 const cx=side*.5-1.5*unit,cy=H*(rear?.28:near?.67:.78);
 const coord=p=>[cx+p[1]*unit,cy-(p[0]-own[0])*unit];
 function line(points,color,width=1,dash=[]){
  if(!points.length)return;
  c.beginPath();points.forEach((v,i)=>i?c.lineTo(...v):c.moveTo(...v));c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([]);
 }
 function label(x,y,t,colour='#a7bfd0',align='left',sz=12){
  c.fillStyle=colour;c.font='500 '+sz+'px system-ui, sans-serif';c.textAlign=align;c.fillText(t,x,y);
 }
 c.save();c.beginPath();c.rect(0,0,side,H);c.clip();
 c.fillStyle='#142a3b';c.fillRect(cx-unit*1.8,0,unit*6.85,H);
 for(let j=-10;j<=10;j++)line([[cx+unit*j*2,0],[cx+unit*j*2,H]],'#1c3141');
 const tick=cy+own[0]*unit;
 for(let j=tick%(unit*5);j<H;j+=unit*5)line([[0,j],[side,j]],'#223b4b');
 for(const id of ['182','186','46']){
  let path=M.lanes[id].map(coord);
  line(path,id==='46'?'#a6c0ce':'#486375',id==='46'?1.5:1,id==='46'?[10,8]:[3,5]);
 }
 const paths={...M.motion,...tr};if(cut)paths.a17=M.motion.cut;
 for(const who of ['ego','a17','a0','a4']){
  let p=paths[who].slice(Math.max(0,n-40),n+1).filter(Boolean);
  if(p.length)line(p.map(coord),col[who]+'8c',2);
 }
 if(active==='plan'&&n>=10&&n<stage.end){
   const point=M.plans[cut?'L1':'base'][Math.min(8,Math.floor((n-10)/5))];
   line(point.path.map(coord),'#c5a5ff',2.4,[5,3]);
   const secs=point.contact_s.physical;
   if(secs!==null&&n<stage.end){
    const interp=(path,t)=>{let idx=Math.floor(t),frac=t-idx;return path[idx].slice(0,3).map((v,k)=>v+(path[idx+1][k]-v)*frac)};
    const g=interp(point.path,secs*2),p=interp(paths.a17,point.raw+secs*10);
    for(const [pt,id] of [[g,'ego'],[p,'a17']]){
     const [x,y]=coord(pt),[l,w]=M.dims[id].map(z=>z*unit);
     c.save();c.translate(x,y);c.rotate(-pt[2]);c.strokeStyle='#ff9182';c.setLineDash([4,4]);
     c.lineWidth=1.5;c.strokeRect(-w/2,-l/2,w,l);c.restore();
    }
    c.fillStyle='#241c23';c.fillRect(side-136,5,130,48);
    label(side-70,23,'规划 '+sec(point.raw),'#ffccbd','center',12);
    label(side-70,42,'相交 +'+secs.toFixed(2)+' s','#ff927f','center',13);
   }
   point.path.slice(1).forEach(p=>{let [x,y]=coord(p);c.fillStyle='#c5a5ff';c.beginPath();c.arc(x,y,3,0,Math.PI*2);c.fill()});
 }
 for(let name of ['a20','a9','a3','a28','a4','a0','a17','ego']){
  const p=paths[name][n]; if(!p)continue;
  const [x,y]=coord(p),[l,w]=M.dims[name].map(z=>z*unit),cl=col[name]||'#7495aa',contact=hit&&hit.pair.includes(name);
  c.save();c.translate(x,y);c.rotate(-p[2]);
  c.fillStyle=cl+'44';c.fillRect(-w/2,-l/2,w,l);
  c.strokeStyle=contact?'#ff7565':cl;c.lineWidth=contact?2.8:1.6;c.strokeRect(-w/2,-l/2,w,l);
  c.fillStyle=cl;c.fillRect(-w*.44,-l*.45,w*.88,3);
  c.fillStyle=cl+'a0';c.fillRect(-w*.40,-l*.29,w*.80,l*.12);c.fillRect(-w*.40,l*.24,w*.8,l*.10);
  c.restore();
  const right=['a17','a28','a3'].includes(name);
  const xx=right?cx+unit*5.8:cx-unit*2.4;
  line([[x+(right?1:-1)*w/2,y],[xx,y]],cl+'99',1);
  label(xx+(right?3:-3),y+4,display(name),contact?'#ff927f':cl,right?'left':'right',13);
 }
 c.fillStyle='#0a1520dc';c.fillRect(0,0,63,29);label(10,20,'↑  前方');
 line([[12,H-18],[12+unit*5,H-18]],'#adcadd',2);label(14,H-24,'5 m');
 if(n===stage.end){c.fillStyle='#0b1724eb';c.fillRect(side-103,5,98,27);label(side-54,24,stage.hit?'首次接触':'观察结束',stage.hit?'#ff927f':'#84dfce','center',13)}
 c.restore();
 if(!chart)return;
 line([[side,0],[side,H]],'#2a4252');
 let start=side+20,stop=W-19,bound=+$('seek').max;
 const chartSeries=(q,title,y,h,low,high,tint)=>{
  label(start,y+12,title,'#b6cadd','left',13);
  label(stop,y+12,own[q].toFixed(2),tint,'right',15);
  let py=v=>y+26+(high-v)/(high-low)*(h-48),px=i=>start+(stop-start)*i/bound;
  for(let t of [low,(low+high)/2,high])line([[start,py(t)],[stop,py(t)]],'#233a4d');
  if(low<0)line([[start,py(0)],[stop,py(0)]],'#618698',1,[3,4]);
  line(tr.ego.map((p,i)=>[px(i),py(p[q])]),tint,2.2);
  line([[px(n),py(low)],[px(n),py(high)]],'#a4c7d3',1,[3,3]);
  c.fillStyle=tint;c.beginPath();c.arc(px(n),py(own[q]),4,0,Math.PI*2);c.fill();
  label(start,y+h-4,'0 s');label(stop,y+h-4,(bound/10).toFixed(1)+' s',undefined,'right');
 };
 chartSeries(3,'速度 · m/s',16,(H-32)/2,0,13,'#73e2cf');
 chartSeries(4,'车道右偏 · m',H/2+4,(H-32)/2,-.55,2.2,'#87bfff');
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='播放'}
function toggle(){
 if(timer){stop();return}
 if(frame>=+$('seek').max)draw(0);
 $('play').textContent='暂停';baseTime=performance.now();baseFrame=frame;
 timer=setInterval(()=>{draw(baseFrame+Math.floor((performance.now()-baseTime)/100));if(frame>=+$('seek').max)stop()},50);
}
$('groups').replaceChildren(...groups.map(g=>button(g[0],()=>select(g[1]))));
$('panes').innerHTML=[0,1].map(i=>'<article><div class="cap"><div><b id="head'+i+'"></b>　<small id="sub'+i+'"></small></div><span id="end'+i+'"></span></div><canvas role="img" aria-label="车辆位置与自车轨迹" id="map'+i+'"></canvas><div class="metrics" id="m'+i+'"></div></article>').join('');
$('play').onclick=toggle;$('prev').onclick=()=>{stop();draw(frame-1)};$('next').onclick=()=>{stop();draw(frame+1)};
$('seek').oninput=e=>{stop();draw(+e.target.value)};
function row(id,cells,heads=false){
 const r=$(id).insertRow();
 for(let v of cells){const el=document.createElement(heads?'th':'td');if(typeof v==='string')el.textContent=v;else el.append(v);r.append(el)}
}
row('matrix',['决策时刻',...M.plans.base.map(p=>sec(p.raw))],true);
for(const prefix of ['base','L1'])row('matrix',[prefix==='base'?'未加塞':'固定加塞',...M.plans[prefix].map(p=>{
 let t=p.contact_s.physical,b=button(t?t.toFixed(2):'无',()=>{select('plan',p.raw);$('groups').scrollIntoView()});
 b.className='heat '+(t?'hit':'ok');return b})]);
row('compare',['自车 / 周车','未加塞','固定加塞'],true);
for(const [title,mode] of [['日志轨迹','log'],['日志路径跟踪','teacher'],['原规划','plan'],['iLQR · 局部','ilqr_local'],['横向规划置零','no_lateral'],['仅改转向','lat10'],['仅改纵向','long10'],['真值跟驰 · 双后车','both']]){
 const cells=['base','L1'].map(k=>{const t=M.cases[k+'_'+(mode==='both'?'rear2':mode)],span=document.createElement('span');span.textContent=t.hit?sec(t.end)+' 碰撞':'至 '+sec(t.end)+' 无';span.className=t.hit?'bad':'good';return span});
 row('compare',[button(title,()=>{select(mode);$('groups').scrollIntoView()}),...cells])
}
row('response',['接管','未加塞 · 2 Hz','加塞 · 2 Hz','加塞 · 10 Hz'],true);
for(let t=10;t<=50;t+=5){
 const outcomes=['base_at'+t+'_5','L1_at'+t+'_5','L1_at'+t+'_1'].map(id=>{let c=M.cases[id],e=document.createElement('span');e.className=c.hit?'bad':'good';e.textContent=c.hit?sec(c.end)+' 碰撞':c.min_a17_m.toFixed(2)+' m';return e});
 row('response',[t<25?sec(t):button(sec(t),()=>{select('at40_5',t,t);$('groups').scrollIntoView()}),...outcomes]);
}
window.addEventListener('resize',()=>draw(frame));
window.addEventListener('keydown',e=>{if(['INPUT','BUTTON','SELECT','SUMMARY','A'].includes(e.target.tagName))return;if(e.key==='ArrowLeft')$('prev').click();else if(e.key==='ArrowRight')$('next').click();else if(e.code==='Space'){e.preventDefault();toggle()}});
select('plan');