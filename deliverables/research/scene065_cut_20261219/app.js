(()=>{
'use strict'
const $=id=>document.getElementById(id), data=window.STUDY, groups=data.groups;
const names={base:'未加塞',L1:'L1 · 固定加塞',L2:'L2 · a3 响应',L3:'L3 · 意图加塞',L3_late:'L3 · 延后指令',L1_replay:'回放未加塞动作',L2_blind:'SMART 看未加塞自车',L2_log:'SMART 看日志自车'};
const title={native115:'35K 原生 · UniAD v1.0.1',clean115:'35K 路面清理 · UniAD v1.0.1',main1:'排查 · 旧权重与原位姿接口',pose1:'排查 · 旧权重与位姿修正'};
title.gate115='跟踪门限 0.12 · 35K 原生';title.diff115='ReCam 在线修复 · 正前视';
const descriptions={base:'a17、a3 均按日志运动。',L1:'a17 固定左切，a3 跟随日志。',L2:'a17 固定左切，SMART 根据实时历史控制 a3。',L3:'a17 在左切意图下选动作，a3 由 SMART 控制。',L3_late:'到 raw030 才向 a17 下发左切意图。',L1_replay:'a17 固定左切，自车执行未加塞组动作，UniAD 仅输出规划。',L2_blind:'只替换 SMART 接收的自车历史，改为未加塞组轨迹。',L2_log:'只替换 SMART 接收的自车历史，改为原始日志。'};
let group=Object.keys(groups)[0],topKey='L1',clock=30,end=0,timer=null,pair=[],zoom=-1,column=0;
const pad=n=>n===null?'—':'raw'+String(n).padStart(3,'0'), dec=(n,d=2)=>n==null?'—':Number(n).toFixed(d);
const option=(id,t)=>new Option(t,id), button=(t,fn)=>{let a=document.createElement('button');a.textContent=t;a.onclick=fn;return a};
for(let k in groups)$('group').add(option(k,title[k]));
for(let i=0;i<2;i++){
 const div=document.createElement('section');div.className='row';div.id='r'+i;
 div.innerHTML='<div class="pairtitle"><b></b><div class="numbers"></div></div><div class="cols"><span>BEV 轨迹 ↑</span><span>左前视</span><span>正前视</span><span>右前视</span></div><div class="view"><canvas width="720" height="480"></canvas><div class="movie"><video preload="auto" muted playsinline></video><i></i></div></div><div class="notes"></div>';
 $('rows').append(div);
 const v=div.querySelector('video');v.onloadedmetadata=()=>show();v.onerror=()=>div.querySelector('i').textContent='此回放需本机 D 盘视频';
 div.querySelector('.movie').onclick=e=>{
  const b=e.currentTarget.getBoundingClientRect();zoom=i;column=Math.min(2,Math.floor(3*(e.clientX-b.left)/b.width));
  $('zvideo').style.transform='translateX(-'+(100*column/3)+'%)';$('zvideo').src=v.src;$('zoom').showModal();show()
 }
}
function draw(canvas,series,n){
 const c=canvas.getContext('2d'),f=series[n],e=f.cars.ego;
 c.fillStyle='#0a1520';c.fillRect(0,0,720,480);
 const palette={ego:'#71e7cb',a17:'#ffae55',a3:'#b59aff'};
 function map(x0,w,scale,base,origin,wide){
  c.save();c.beginPath();c.rect(x0,0,w,480);c.clip();
  const X=y=>x0+w*.5+(origin-y)*scale,Y=x=>base-(x-e[0])*scale;
  function path(p,color,width,dash=[]){
   c.beginPath();c.setLineDash(dash);for(let r of p)c.lineTo(X(r[1]),Y(r[0]));c.strokeStyle=color;c.lineWidth=width;c.stroke();c.setLineDash([])
  }
  for(let k of ['182','186','46'])path(data.lines[k],k==='46'?'#90a4bc':'#1b3044',k==='46'?2:3.15*scale,k==='46'?[scale*1.2,scale]:[]);
  c.fillStyle='#53667955';for(let j=-3;j<13;j++){let y=Y(e[0]+j*5);c.fillRect(x0,y,w,1)}
  for(let k in palette)path(series.slice(Math.max(0,n-30),n+1).map(r=>r.cars[k]),palette[k]+'aa',3);
  for(let k of ['a0','a20','a7','a9','a3','a17','ego']){
   const a=f.cars[k];if(!a)continue;
   const [x,y,t,l,width]=a,px=X(y),py=Y(x);
   if(py<-4*scale||py>480+4*scale)continue;
   const col=palette[k]||'#7592af';
   c.save();c.translate(px,py);c.rotate(-t);c.fillStyle=col;c.strokeStyle='#061623';c.lineWidth=2;
   const b=width*scale,h=l*scale;
   c.beginPath();c.roundRect(-b/2,-h/2,b,h,b*.19);c.fill();c.stroke();
   c.fillStyle='#14283e';c.fillRect(-b*.39,-h*.27,b*.78,h*.18);c.fillRect(-b*.38,h*.22,b*.76,h*.12);
   c.restore();
   if(!wide||!palette[k])continue;
   const side=k==='a3'||(k==='a17'&&y<e[1]-.75)?1:-1;
   c.textAlign='center';c.fillStyle=col;c.font='bold 22px system-ui';c.fillText(k==='ego'?'自车':k,px+side*(width*scale*.55+34),py+7)
  }
  c.fillStyle='#a5bbd0';c.font='20px system-ui';c.textAlign='left';
  const len=wide?2:10;
  c.fillRect(x0+13,437,len*scale,3);c.fillText(len+' m',x0+13,464);c.fillText(wide?'车身与车道':'前方交通',x0+12,27);c.restore()
 }
 map(0,211,7.4,402,e[1]-1.55,false);map(213,507,Math.max(10,Math.min(23,324/(f.cars.a17[0]-e[0]+3))),376,e[1]-1.4,true)
}
function lineChart(){
 const c=$('chart'),g=c.getContext('2d'),m=$('metric').value;
 let W=c.width=Math.max(600,c.clientWidth*2),H=c.height=310;
 const vals=pair.flatMap(x=>x.case.rows.map(r=>r[m])).filter(Number.isFinite)
 let lo=Math.floor(Math.min(0,...vals)),hi=Math.ceil(Math.max(1,...vals)),X=i=>72+i*(W-122)/end,Y=v=>H-46-(v-lo)*(H-75)/(hi-lo);
 g.font='22px system-ui';g.fillStyle='#9bb2c7';g.lineWidth=2
 for(let j=0;j<4;j++){let v=lo+(hi-lo)*j/3,y=Y(v);g.fillText(dec(v,1),4,y+6);g.fillStyle='#263849';g.fillRect(68,y,W-108,1);g.fillStyle='#9bb2c7'}
 for(let i=0;i<=end;i+=20)g.fillText(i/10+'s',X(i)-13,H-9);
 pair.forEach(({case:q},i)=>{
  g.strokeStyle=i?'#95bfea':'#74e8cc';g.lineWidth=4;g.setLineDash(i?[11,6]:[]);g.beginPath();
  for(let r of q.rows)if(r[m]!=null)g.lineTo(X(r.raw),Y(r[m]));g.stroke();g.setLineDash([])
 })
 g.fillStyle='#ebf5ff';g.fillRect(X(clock),12,2,H-47);
 c.onclick=e=>{stop();jump(Math.round((e.offsetX*W/c.clientWidth-72)*end/(W-122)))}
}
function seek(video,n,ticks){
 const index=ticks.findLastIndex(x=>x<=n),hz=ticks[1]===1?10:2,t=(index+.15)/hz;
 if(video.readyState>=1&&Math.abs(video.currentTime-t)>.01)video.currentTime=t
 return ticks[index]
}
function show(){
 if(!pair.length)return;
 $('slider').value=clock;$('raw').textContent=pad(clock)+'  ·  '+dec(clock/10,1)+' s';
 pair.forEach(({case:q,key,g},i)=>{
  const div=$('r'+i),n=Math.min(clock,q.rows.length-1),r=q.rows[n],hit=q.hit,late=n<clock,
  text=hit&&hit[0]===n?'接触 '+hit[1][0].slice(0,2).join(' × '):'';
  div.classList.toggle('late',late);div.querySelector('b').textContent=names[key]+(group===g?'':' · '+title[g]);
  div.querySelector('.numbers').innerHTML='<span>自车 '+dec(r.v)+' m/s</span><span>控制 '+dec(r.acc)+' m/s²</span><span>纵向净距 '+dec(r.gap)+' m</span><span class="hit">'+text+'</span>';
  const tick=seek(div.querySelector('video'),n,q.ticks);draw(div.querySelector('canvas'),q.rows,n);
  const status=late?'已在 '+pad(n)+' 结束 · 此图未送入模型':text?'接触帧 · 未送入 UniAD':r.plan?(n===95&&topKey==='L1'&&q.hit?'最后一次 UniAD 决策':'UniAD 决策帧'):n===q.rows.length-1?'终帧':n<10?'预热':'两次决策之间';
  div.querySelector('.notes').textContent=[status,r.recam?'正前视 ReCam · 未用 Qwen':g==='diff115'?'清理版原图':'',tick!==n?'画面停在 '+pad(tick):'',r.plan?'0.5 秒规划前进 '+dec(r.plan[0][1])+' m':'',r.plan?(r.match?'a17 匹配分数 '+dec(r.match[0]):'a17 未匹配'):'',r.a3!=null?'a3 动作 '+r.a3:'',r.a17?'a17 '+({merge:'切入',settle:'沿目标车道行驶',hold_or_abort:'等待或撤回',all_blocked_native:'沿用原候选'}[r.a17]||r.a17):''].filter(Boolean).join('　·　');
  if(zoom===i){$('ztitle').textContent=names[key]+' · '+['左前视','正前视','右前视'][column]+' · '+pad(tick);seek($('zvideo'),n,q.ticks)}
 });
 const [a,b]=pair.map(k=>k.case.rows[clock]);
 $('difference').textContent=a&&b?'当前帧上排减下排　速度 '+dec(a.v-b.v,3)+' m/s　·　自车位置相差 '+dec(Math.hypot(a.cars.ego[0]-b.cars.ego[0],a.cars.ego[1]-b.cars.ego[1]),3)+' m　·　a3 位置相差 '+dec(Math.hypot(a.cars.a3[0]-b.cars.a3[0],a.cars.a3[1]-b.cars.a3[1]),3)+' m':'其中一组已结束';
 lineChart()
}
function advance(direction){
 if(group!=='diff115')return jump(clock+direction);
 const ticks=pair[0].case.ticks; jump(ticks[ticks.indexOf(clock)+direction]??clock)
}
function jump(n){if(group==='diff115')n=pair[0].case.ticks.reduce((best,k)=>Math.abs(k-n)<Math.abs(best-n)?k:best,0);clock=Math.max(0,Math.min(n,end));show()}
function stop(){clearInterval(timer);timer=null;$('play').textContent=$('zp').textContent='播放'}
function toggle(){if(timer)return stop();if(clock>=end)jump(0);$('play').textContent=$('zp').textContent='暂停';timer=setInterval(()=>{advance(1);if(clock===end||pair.some(x=>x.case.hit?.[0]===clock))stop()},(group==='diff115'?500:100)/Number($('speed').value))}
function compare(){
 stop();const [g2,k2]=$('against').value.split('/');
 pair=[[group,topKey],[g2,k2]].map(([g,key])=>({g,key,case:groups[g].cases[key]}));
 end=(group==='diff115'?pair[0].case.rows.length:Math.max(...pair.map(x=>x.case.rows.length)))-1;$('slider').max=end;
 for(let i=0;i<2;i++){
  let r=$('r'+i);r.querySelector('i').textContent='';r.querySelector('video').src='media/'+pair[i].g+'_'+pair[i].key+'.mp4'
 }
 let q=pair[0].case;
 $('story').textContent=descriptions[topKey]+' '+(group==='diff115'?'上排仅对正前视做 12 步 ReCam，未用 Qwen。每秒 2 次决策，raw095 后显示接触结果。':group==='gate115'?'全局保活和激活门限由 0.35 降至 0.12。事后匹配仍以 0.30 计。':q.ticks[1]===1?'三目 10 Hz 连续渲染 · UniAD 2 Hz':'排查记录 · 仅决策时刻和终帧有图像');
 $('keys').replaceChildren();
 const marks=[[10,'接管'],[q.invade,'车身侵入'],[q.cross,'车心越线'],[q.entered,'整车越线'],[q.hit?.[0],'接触'],[end,'末帧']];
 if(topKey==='L1'&&end>90)marks.splice(4,0,[60,'原生末次匹配'],[65,'原生丢框'],[90,'近车']);
 if(group==='diff115'){marks.length=0;marks.push([10,'接管'],[55,'修复前'],[60,'首次修复'],[65,'跟踪'],[70,'近车'],[75,'规划'],[90,'近车'],[95,'最后决策'],[end,'接触'])}
 if(topKey==='L2'&&g2==='native115'&&k2==='L2_blind')marks.splice(3,0,[30,'a3 动作分叉'],[35,'规划分叉']);
 for(let [n,t] of marks)if(n!=null)$('keys').append(button(t+' '+pad(n),()=>{stop();jump(n)}))
 jump(clock)
}
function matched(on){
 $('compareSettings').hidden=$('story').hidden=false;$('compareSettings').style.display='flex';
 stop();$('matched').hidden=!on;$('live').hidden=on;$('occupancy').hidden=true;$('testOcc').classList.remove('on');
 $('testStill').classList.toggle('on',on);$('testLive').classList.toggle('on',!on)
}
function matchAt(n){
 const t=data.paired.ticks[n],fr=data.matched.arms;
 const score=key=>{const r=fr[key].find(x=>x.raw===t);return r.match?dec(r.match[0],3):'未匹配'};
 $('pairvid').currentTime=(n+.1)/2;
 $('matchraw').textContent=pad(t)+' · a17　'+score('off')+' → '+score('repaired');
 [...$('timeline').children].forEach((b,k)=>b.classList.toggle('on',k===n))
}
if(data.paired){
 data.paired.ticks.forEach((n,i)=>$('timeline').append(button(pad(n),()=>matchAt(i))));
 $('testLive').onclick=()=>matched(false);$('testStill').onclick=()=>{matched(true);matchAt(1)}
}
function choose(){
 matched(false);$('research').style.display=group==='diff115'?'flex':'none';
 stop();const cases=groups[group].cases;
 if(!(topKey in cases))topKey='L1';
 $('cases').replaceChildren();$('against').replaceChildren();
 for(let k in names)if(cases[k]){
  if(['base','L1','L2','L3','L3_late'].includes(k)){
   let b=button(names[k],()=>{topKey=k;choose()});if(k===topKey)b.classList.add('on');$('cases').append(b)
  }
  if(group!=='diff115')$('against').add(option(group+'/'+k,names[k]))
 }
 for(let g of ['native115','clean115'])if(groups[g]&&group!==g&&groups[g].cases[topKey])$('against').add(option(g+'/'+topKey,names[topKey]+' · '+title[g]));
 $('against').value=group==='diff115'?'clean115/L1':group==='gate115'?'native115/'+topKey:group+'/'+({L2:cases.L2_blind?'L2_blind':'L1',L3:'L2',L3_late:'L3',base:'L1'}[topKey]||'base');
 $('ledger').href='checks/'+group+'.json';$('hashes').href='checks/'+group+'_hashes.json';
 $('table').innerHTML=Object.keys(names).filter(k=>cases[k]).map(k=>{
  const q=cases[k];return '<tr><td>'+names[k]+'</td><td>'+pad(q.states-1)+'</td><td>'+dec(q.end_speed)+'</td><td>'+pad(q.cross)+'</td><td class="'+(q.hit?'hit':'')+'">'+(q.hit?q.hit[1][0].slice(0,2).join(' × '):'无')+'</td><td>'+q.frames_per_view+'</td><td>'+q.uniad+'</td><td>'+q.matches.length+' / '+q.uniad+'</td></tr>'
 }).join('');compare()
}
window.setStudy=(g,n)=>{if(groups[g]){$('group').value=g;group=g;clock=n;topKey='L1';choose();window.scrollTo(0,0);if(top!==window)parent.postMessage({cutTop:true},'*')}};
$('group').onchange=e=>{group=e.target.value;if(['diff115','gate115'].includes(group)){clock=65;topKey='L1'}choose()};$('against').onchange=()=>{matched(false);compare()};$('play').onclick=$('zp').onclick=toggle;
$('next').onclick=()=>{stop();advance(1)};$('back').onclick=()=>{stop();advance(-1)};$('slider').oninput=e=>{stop();jump(+e.target.value)};
$('speed').onchange=()=>{if(timer){stop();toggle()}};$('metric').onchange=lineChart;
$('zvideo').onloadedmetadata=show;$('zoom').onclose=()=>{zoom=-1};$('close').onclick=()=>$('zoom').close();
document.addEventListener('keydown',e=>{if(!$('occupancy').hidden)return;if(['INPUT','SELECT'].includes(e.target.tagName))return;
 if(!$('matched').hidden&&['ArrowLeft','ArrowRight'].includes(e.key)){
 e.preventDefault();matchAt(Math.max(0,Math.min(data.paired.ticks.length-1,Math.floor($('pairvid').currentTime*2)+(e.key==='ArrowLeft'?-1:1))));return}if(['ArrowLeft','ArrowRight'].includes(e.key)){stop();advance(e.key==='ArrowLeft'?-1:1);e.preventDefault()}});
addEventListener('message',e=>{if(e.source===parent&&e.data==='pauseReview')stop()});
new ResizeObserver(()=>{lineChart();if(parent!==window)parent.postMessage({cutHeight:document.querySelector('main').offsetHeight},'*')}).observe(document.querySelector('main'));
choose()
addEventListener('message',e=>{if(e.source===parent&&e.data==='showL1')window.setStudy('native115',30);if(e.source===parent&&e.data==='showRecam')window.setStudy('diff115',95)});
$('testOcc').onclick=()=>{
 matched(false);$('live').hidden=true;$('occupancy').hidden=false;$('story').hidden=true;$('compareSettings').style.display='none';
 $('testLive').classList.remove('on');$('testOcc').classList.add('on');
 window.openOcc(Math.min(95,Math.max(60,Math.round(clock/5)*5)))
};
for(const a of document.querySelectorAll('#research a[href^="#"]'))a.addEventListener('click',e=>{
 if(parent===window)return;
 e.preventDefault();stop();const target=$(a.hash.slice(1));
 if(target)parent.postMessage({cutScroll:target.getBoundingClientRect().top+scrollY},'*')
});
window.seeOccupancy=()=>{window.setStudy('diff115',95);$('testOcc').click()};
if(location.hash==='#recam')window.setStudy('diff115',95);
if(location.hash==='#occ')window.seeOccupancy();
addEventListener('message',e=>{if(e.source===parent&&e.data==='showOcc')window.seeOccupancy()});
})();
