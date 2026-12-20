'use strict';
const $=id=>document.getElementById(id), tag=n=>'raw'+String(n).padStart(3,'0');
const names=['35K · 固定加塞','35K · 未加塞','清路面 · 加塞','清路面 + 正前 ReCam · 加塞','零转角 · 固定加塞','零转角 · 未加塞'];
const pairs=[
 ['加塞与未加塞',0,1,'两组都由 SparseDrive 控制。观察未加塞组自车向右偏移，以及右侧 a17 在三前视中的变化。'],
 ['正前 ReCam 与清路面',3,2,'共用 raw020 之前的模型历史。金色按钮定位到 ReCam 决策点，其余时刻显示三目几何渲染。'],
 ['未加塞 · 关闭转向',5,1,'上排将实际转角固定为零，保留纵向闭环。下排在 raw054 结束，上排继续至 raw104。'],
 ['加塞 · 关闭转向',4,0,'同样的 a17 加塞轨迹。上排仅关闭转向，两组都生成新的视觉观测和纵向动作。'],
 ['零转角 · 是否加塞',4,5,'相同零转角约束下，对照 a17 的切入和原始运动。单组结束后仅展示仍在运行的画面。']
];
const line=a=>'<tr>'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
const fmt=(n,d=2)=>Number(n).toFixed(d);
const partner=t=>t.hits[0].slice(0,2).find(x=>x!=='ego');
$('results').innerHTML=GPU.cases.map((s,i)=>line([names[i],s.metrics.hits+'/'+s.metrics.n,fmt(s.metrics.mean_error_m,3)+' m',tag(s.termination.raw),partner(s.termination),fmt(s.termination.speed)+' m/s',fmt(s.final_ego_to_lane_m)+' m'])).join('');
$('split').innerHTML=Object.entries({actual:['普通 ReCam',7.4882],nine:['Qwen 引导 ReCam',11.2311],clean:['清路面 35K',11.5325],native:['原生 35K · 同换正前和右前',11.4341]}).map(([k,[n,f]])=>{
 const [e,s,y]=GPU.single_step[k].mean;
 return line([n,fmt(e,4)+' m',fmt(s,4),fmt(y,4)+' m',fmt(f,4)+' m']);
}).join('');
function bev(f){
 const p=([x,y])=>[238+x*10,282-y*10];
 let z='';
 for(let i=-20;i<=20;i+=5)z+='<path stroke="#1f3445" d="M'+(238+i*10)+' 0v320"/>';
 for(let j=0;j<30;j+=5)z+='<path stroke="#284257" d="M48 '+(282-j*10)+'h432"/><text fill="#8eabbe" font-size="17" x="6" y="'+(287-j*10)+'">'+j+'m</text>';
 for(const [k,c] of Object.entries({a9:'#87c1ff',a3:'#99afc3',a17:'#ffb867',ego:'#69ebcb'})){
  const corners=f.boxes[k].map(p), avg=i=>corners.reduce((s,v)=>s+v[i]/4,0);
  z+='<polygon points="'+corners.join(' ')+'" stroke="'+c+'" stroke-width="2" fill="'+c+'55"/><path stroke="'+c+'" stroke-width="5" d="M'+corners[0]+' L'+corners[1]+'"/>';
  const left=k==='a17'||k==='a9';
  if(avg(1)>-4&&avg(1)<320)z+='<text font-size="19" font-weight="600" text-anchor="'+(left?'end':'start')+'" x="'+(avg(0)+(left?-22:22))+'" y="'+(avg(1)+6)+'" fill="'+c+'">'+(k==='ego'?'自车':k)+'</text>';
 }
 if(f.plan)z+='<polyline points="238,282 '+f.plan.map(p).join(' ')+'" stroke="#d5a2ff" stroke-width="3.5" stroke-dasharray="6 3" fill="none"/>';
 if(f.score?.hit && f.score.nearest_xy){
  const [x,y]=p(f.score.nearest_xy);
  z+='<circle cx="'+x+'" cy="'+y+'" r="5.5" stroke="white" stroke-width="2.7" fill="#0b1620"/>';
 }
 return z;
}
const slider=$('seek'), display=$('rows');
let pair=0, serial=0, slots=[],playing=false,timer=0,raw=45;
function stop(){playing=false;clearTimeout(timer);$('play').textContent='播放'}
function make(i){
 const figure=document.createElement('figure');
 figure.innerHTML='<figcaption></figcaption><div class="grid"><div class="col">BEV · 车体与规划</div><div class="col"><span>左前视</span><span>正前视</span><span>右前视</span></div><svg viewBox="0 0 480 320" role="img" aria-label="自车与周车位置"></svg><div class="slot"><canvas width="1440" height="320" aria-label="三前视同步画面"></canvas><div class="missing" hidden>视频保留在实验工作台</div></div><div class="empty" hidden></div></div>';
 display.append(figure);
 const v=document.createElement('video');
 v.muted=true;v.playsInline=true;v.preload='auto';
 const ready=new Promise(resolve=>{v.onloadeddata=()=>resolve(true);v.onerror=()=>resolve(false)});
 v.src='media/'+GPU.cases[i].video;
 return {i,v,figure,ready};
}
async function seek(s,n,id){
 const f=GPU.frames[s.i][n];
 if(!f)return null;
 if(!await s.ready||id!==serial)return f;
 const v=s.v, t=(n+.35)/10;
 if(Math.abs(v.currentTime-t)>.0005||v.seeking){
  if(s.cancel)s.cancel();
  await new Promise(resolve=>{
   const finish=()=>{v.removeEventListener('seeked',done);s.cancel=null;resolve()};
   const done=()=>{if(!v.seeking&&Math.abs(v.currentTime-t)<.002)finish()};
   s.cancel=finish;
   v.addEventListener('seeked',done);v.currentTime=t;
  });
 }
 return f;
}
function draw(s,f){
 const q=k=>s.figure.querySelector(k), s0=GPU.cases[s.i];
 q('.empty').hidden=!!f;
 const head='<strong>'+names[s.i]+'</strong>';
 if(!f){
  q('.empty').textContent='本组于 '+tag(s0.termination.raw)+' 接触 '+partner(s0.termination)+'，回合结束';
  q('figcaption').innerHTML=head+'<span>已结束</span>';q('svg').innerHTML='';
  q('canvas').getContext('2d').clearRect(0,0,1440,320);s.figure.removeAttribute('data-raw');return;
 }
 const status=f.hits.length?'<span class="hit">接触 '+partner(f)+'</span>':f.score?'<span class="live">'+(f.recam?'正前 ReCam':'35K')+' · 模型输入</span>':'<span class="muted">35K · 动力学步</span>';
 const track=!f.score?'':f.score.hit?'<span>a17　ID '+f.score.id+' · '+fmt(f.score.score,3)+'</span>':'<span class="gold">a17 未匹配</span>';
 const act=f.applied?'<span>控制 '+fmt(f.applied.accel)+' m/s²</span>':'';
 const offset=f.ego_to_lane_m;
 q('figcaption').innerHTML=head+status+track+'<span>车速 '+fmt(f.speed)+' m/s</span>'+act+'<span>'+(offset>=0?'右偏 ':'左偏 ')+fmt(Math.abs(offset))+' m</span>'+(f.boxes.a17[0][1]>0?'<span>a17 纵向净距 '+fmt(f.gap_m)+' m</span>':'<span>a17 已在后方</span>');
 q('svg').innerHTML=bev(f);
 q('.missing').hidden=!s.v.error;
 if(!s.v.error)q('canvas').getContext('2d').drawImage(s.v,0,0);
 s.figure.dataset.raw=f.raw;
}
async function show(n){
 const t0=performance.now(),id=++serial;
 n=Math.max(0,Math.min(+slider.max,n));
 slider.value=n;raw=n;display.setAttribute('aria-busy','true');
 const frames=await Promise.all(slots.map(s=>seek(s,n,id)));
 if(id!==serial)return;
 slots.forEach((s,j)=>draw(s,frames[j]));
 $('stamp').textContent=tag(n)+' · '+fmt(n/10,1)+'s';
 $('keys').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',Number(b.value)===n));
 display.dataset.raw=n;display.setAttribute('aria-busy','false');
 if(playing){
  if(n>=+slider.max)stop();
  else timer=setTimeout(()=>show(n+1),Math.max(0,100-(performance.now()-t0)));
 }
}
function jump(n){stop();show(n)}
function select(index){
 stop();pair=index;
 for(const s of slots){s.cancel?.();s.v.removeAttribute('src');s.v.load()}
 const [,a,b,desc]=pairs[index];
 display.replaceChildren();slots=[make(a),make(b)];
 slider.max=Math.max(GPU.frames[a].length,GPU.frames[b].length)-1;
 $('caption').textContent=desc;
 Array.from($('pairs').children).forEach((p,i)=>p.setAttribute('aria-pressed',i===index));
 const keys=Array.from(new Set([0,10,20,30,40,45,50,...(index===1?[25,35]:[]),...slots.map(s=>GPU.cases[s.i].termination.raw)])).sort((x,y)=>x-y);
 $('keys').replaceChildren();
 for(const k of keys){const b=document.createElement('button');b.value=k;b.textContent=tag(k);b.onclick=()=>jump(k);if(GPU.frames[a][k]?.recam)b.className='gold';$('keys').append(b)}
 show(raw>+slider.max?45:raw);
}
pairs.forEach(([name],i)=>{const b=document.createElement('button');b.textContent=name;b.onclick=()=>select(i);$('pairs').append(b)});
slider.oninput=()=>jump(+slider.value);
$('next').onclick=()=>jump(raw+1);$('prev').onclick=()=>jump(raw-1);
$('play').onclick=()=>{if(playing){stop();return}playing=true;$('play').textContent='暂停';show(raw===+slider.max?0:raw)};
document.addEventListener('keydown',e=>{
 if(e.metaKey||e.altKey||e.ctrlKey)return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();jump(raw+(e.key==='ArrowLeft'?-1:1))}
 if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();$('play').click()}
});
const brakeCounts=[
 [[1,24,10,0],[3,12,20,0],[5,6,24,0],[10,3,22,0],[24,5,6,0],[35,0,0,0]],
 [[4,30,0,1],[5,28,0,2],[8,26,0,1],[14,21,0,0],[24,11,0,0],[35,0,0,0]]
];
function chart(mode){
 const labs=['先碰 a17','先碰 a0','先碰 a28','到 raw115 无接触'],cols=['#ffbd75','#87c1ff','#c8aaff','#72e6cc'];
 const totals=[0,0,0,0];
 const label=arr=>arr.map((x,j)=>'<span style="color:'+cols[j]+'">■ '+labs[j]+'　'+x+'</span>').join('　');
 $('dist').replaceChildren();
 Array.from($('brakeMode').children).forEach((b,i)=>b.setAttribute('aria-pressed',i===mode));
 brakeCounts[0].forEach((arr,i)=>{
  const counts=mode===0?arr.map((v,j)=>v+brakeCounts[1][i][j]):brakeCounts[mode-1][i];
  const r=document.createElement('div'),t=tag(20+5*i);
  r.className='distrow';r.innerHTML=t+'<span></span>';
  counts.forEach((n,j)=>{
   totals[j]+=n;if(n===0)return;
   const b=document.createElement('button');
   b.style.cssText='width:'+n*100/(mode?35:70)+'%;background:'+cols[j];
   b.title=t+' · '+labs[j]+' '+n+' 组';b.setAttribute('aria-label',b.title);
   if(n>=(mode?3:6))b.textContent=n;
   b.onfocus=b.onclick=b.onmouseenter=()=>{$('cause').innerHTML=t+'　'+label(counts)};
   r.firstElementChild.append(b);
  });
  r.onmouseleave=()=>{$('cause').innerHTML='合计　'+label(totals)};
  $('dist').append(r);
 });
 $('cause').innerHTML='合计　'+label(totals);
}
Array.from($('brakeMode').children).forEach((b,i)=>b.onclick=()=>chart(i));chart(0);
const requested=new URLSearchParams(location.search);
if(/^\d+$/.test(requested.get('raw')))raw=+requested.get('raw');
select(pairs[+requested.get('pair')]?+requested.get('pair'):0);
