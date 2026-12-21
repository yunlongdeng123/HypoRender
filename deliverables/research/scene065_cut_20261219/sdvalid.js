"use strict";
const $=k=>document.getElementById(k),raw=n=>'raw'+String(n).padStart(3,'0'),f=(x,n=3)=>Number(x).toFixed(n);
const cells=a=>'<tr>'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
const result=t=>t===null?'<span class="ok">未接触</span>':'<span class="bad">'+f(t,2)+' s</span>';
const count=x=>'<span class="'+(x===6?'ok':x===0?'bad':'gold')+'">'+x+'/6</span>';
const names={real0:'实拍 · 原轨',native0:'35K · 原轨',base0:'35K · 未加塞闭环'};
const labels={native:'原模型',remove:'屏蔽匹配项',confidence:'只提高置信度',box:'替换当前框',motion:'替换未来运动',joint:'同时替换框与运动'};
let frame=3,mode=5,timer;
function pathXY(path,h,arm){
 const pts=[[0,0],...path],c=Math.cos(h),s=Math.sin(h);
 return pts.map((p,k)=>{
  let lo=pts[Math.max(0,k-1)],hi=pts[Math.min(6,k+1)];
  let a=k?Math.atan2(hi[0]-lo[0],hi[1]-lo[1]):0;
  return [c*p[1]-s*p[0]+arm*(Math.cos(h+a)-c),s*p[1]+c*p[0]+arm*(Math.sin(h+a)-s),h+a];
 });
}
function draw(id,scene,curr,h,hasHit){
 const cv=$(id),ctx=cv.getContext('2d'),D=Math.max(1,window.devicePixelRatio||1);
 const W=cv.clientWidth,H=cv.clientHeight;
 cv.width=Math.round(W*D);cv.height=Math.round(H*D);ctx.scale(D,D);
 const t=+$('horizon').value,k=Math.min(5,Math.floor(t/5)),u=t/5-k;
 const pts=curr.paths.map(path=>pathXY(path,h,scene.arm));
 const max=Math.max(15,...curr.paths.map(a=>a[5][1]),scene.a17[30][1]);
 const sc=Math.min((W-10)/(max+7.4),H/7.45),x=n=>5+(3.55+n)*sc,y=n=>H*.5+(n-1.65)*sc;
 function line(points,color,width=1,dash=[]){
  ctx.beginPath();ctx.setLineDash(dash);ctx.strokeStyle=color;ctx.lineWidth=width;
  points.forEach(([a,b],j)=>j?ctx.lineTo(x(a),y(b)):ctx.moveTo(x(a),y(b)));ctx.stroke();ctx.setLineDash([]);
 }
 function car(x0,y0,ang,dims,color,alpha=1){
  const L=sc*dims[0],B=sc*dims[1];ctx.save();ctx.translate(x(x0),y(y0));ctx.rotate(ang);ctx.globalAlpha=alpha;
  ctx.fillStyle=color+'55';ctx.strokeStyle=color;ctx.lineWidth=1.6;ctx.fillRect(-L/2,-B/2,L,B);ctx.strokeRect(-L/2,-B/2,L,B);
  ctx.fillStyle=color;ctx.fillRect(.17*L,-B*.37,.09*L,B*.74);
  ctx.beginPath();ctx.moveTo(L*.43,0);ctx.lineTo(.31*L,-B*.21);ctx.lineTo(.31*L,B*.21);ctx.fill();ctx.restore();
 }
 for(let m=0;m<=max+3;m+=5)line([[m,-20],[m,20]],'#1b3041');
 for(let m=-8;m<=12;m++)line([[-5,m],[max+5,m]],'#152736');
 const track=scene.a17.map(([r,z])=>[z,r]);
 line(track,'#ac8055',1.5,[5,4]);
 pts.forEach((p,j)=>{if(j!==mode)line(p,'#68879a',1,[3,4])});
 const a=pts[mode],here=a[k].map((v,j)=>v+(a[k+1][j]-v)*u);
 line(a,'#67dcca',1.8);
 a.forEach(([z,r])=>{ctx.beginPath();ctx.arc(x(z),y(r),2.6,0,Math.PI*2);ctx.fillStyle='#79ead4';ctx.fill()});
 car(0,0,h,scene.ego,'#76dac8',.38);
 car(track[0][0],track[0][1],scene.yaw[0],scene.dims[0],'#ffbf72',.38);
 car(track[t][0],track[t][1],scene.yaw[t],scene.dims[t],'#ffc172');
 car(...here,scene.ego,hasHit?'#ff846c':'#74efd2');
 ctx.fillStyle='#b4cbd9';ctx.font='12px system-ui';ctx.fillText('5 m',10,16);
 ctx.fillRect(40,11,sc*5,1.5);ctx.fillRect(40,8,1.5,7);ctx.fillRect(40+sc*5,8,1.5,7);
}
function maps(){
 const v=SD.viz[frame],z=SD.transplant[frame],curr=v.key[$('src').value],t=+$('horizon').value/10;
 $('time').textContent='+'+f(t,1)+' s';
 ['log','heading'].forEach((k,i)=>{
  const tt=curr.times[k][mode],hit=tt!==null&&tt<=t;
  draw('g'+i,v,curr,i?z.yaw_deg*Math.PI/180:0,hit);
  $('s'+i).innerHTML='未接触 '+count(curr.times[k].filter(a=>a===null).length)+'　#'+mode+' '+result(tt);
 });
}
function change(updateMode=true){
 const z=SD.transplant[frame],curr=SD.viz[frame].key[$('src').value];
 if(updateMode)mode=curr.selected;
 for(const [j,button] of [...$('ticks').children].entries())button.setAttribute('aria-pressed',String(j===frame));
 $('heading').textContent='只换朝向 · 右偏 '+f(z.yaw_deg,2)+'°';
 $('which').textContent=raw(z.raw)+' · 未来 3 秒首次接触';
 $('choices').innerHTML=curr.times.log.map((a,j)=>'<tr class="'+(mode===j?'choice':'')+'"><td><button aria-pressed="'+(mode===j)+'" data-i="'+j+'">#'+j+(curr.selected===j?' ★':'')+'</button></td><td>'+result(a)+'</td><td>'+result(curr.times.heading[j])+'</td></tr>').join('');
 $('pose').textContent='闭环相对日志　右移 '+f(z.right,2)+' m　'+(z.forward>=0?'前移 ':'后移 ')+f(Math.abs(z.forward),2)+' m　向右转 '+f(z.yaw_deg,2)+'°';
 $('split').innerHTML=Object.entries(z.cases).map(([k,c])=>cells([names[k],...['log','right','along','xy','heading','actual'].map(e=>count(c[e].length))])).join('');
 maps();
}
function rerank(){
 const r=SD.samples[$('live').value][+$('tick2').value],a=r.association;
 $('rerank').innerHTML=Object.entries(labels).map(([k,label])=>{
  const c=r.arms[k];return c?cells([label,'#'+c.mode,result(c.physical_s),c.all_collision_fallback?'是':'—']):cells([label,'—','—','—'])
 }).join('');
 $('forecast').innerHTML=a.anchor===null?'未关联到 a17':('a17 置信度 <b>'+f(a.score)+'</b>，中心误差 <b>'+f(a.position_m,2)+' 米</b>。最高分运动预测未来 3 秒纵向移动 <b>'+f(a.pred_displacement[1],2)+' 米</b>，场景轨迹为 <b>'+f(a.true_displacement[1],2)+' 米</b>，二维终点误差 <b class="gold">'+f(a.motion_fde_m,2)+' 米</b>。');
 const j=r.arms.joint,n=r.arms.native;
 $('branch').innerHTML=raw(r.raw)+'　未接触候选 '+count(r.physical_s.filter(x=>x===null).length)+'<br>同时替换框与运动　#'+n.mode+' → #'+j.mode+'<br>'+(j.physical_s===null?'该候选最小车框间距 '+f(r.gap[j.mode])+' 米':'该候选约 '+f(j.physical_s,2)+' 秒后与 a17 接触');
}
function contact(c){return c.hit?raw(c.hit.raw)+' · '+f((c.hit.raw-1+c.hit.fraction)*.1)+' s':'未接触至 '+raw(c.stop)}
const trials={baseline:'原规划',only25:'仅 raw025 替换框与运动',joint:'每次替换框与运动',speed:'连续替换上次估速',handoff:'继承接管前制动与转向'};
$('roll').innerHTML=Object.entries(trials).map(([k,label])=>{
 const b=SD.cases[0]['base0_'+k+'_local'],l=SD.cases[0]['L10_'+k+'_local'];return cells([label,contact(b),contact(l),f(l.accel25)+' m/s²']);
}).join('');
$('pairs').innerHTML=['0','0_iso','4','4_iso'].map(k=>{
 const avg=fn=>f(SD.logs.reduce((s,r)=>s+fn(r[k]),0)/SD.logs.length);
 return cells([SD.logs[0][k].raw.map(raw).join('–'),k.includes('iso')?'等比居中裁剪':'原预处理',avg(r=>r.paired_ade),avg(r=>r.real.ade),avg(r=>r.native.ade)]);
}).join('');
$('speed').innerHTML=['real0','native0'].map(k=>{const r=SD.detail[k][0];return cells([k==='real0'?'实拍':'35K',f(r.first),f(r.prevspeed),f(r.speed_first)])}).join('');
$('tick2').innerHTML=SD.transplant.map((z,j)=>'<option value="'+j+'">'+raw(z.raw)+'</option>').join('');
$('tick2').value='3';
$('ticks').innerHTML=SD.transplant.map((z,j)=>'<button data-i="'+j+'">'+raw(z.raw)+'</button>').join('');
$('ticks').onclick=e=>{if(e.target.tagName==='BUTTON'){frame=+e.target.dataset.i;change();$('tick2').value=String(frame);rerank()}};
$('choices').onclick=e=>{if(e.target.tagName==='BUTTON'){mode=+e.target.dataset.i;change(false)}};
$('src').onchange=()=>change();$('live').onchange=rerank;$('tick2').onchange=rerank;$('horizon').oninput=maps;
function stop(){clearInterval(timer);timer=null;$('play').textContent='播放'}
$('play').onclick=()=>{if(timer)return stop();if(+$('horizon').value>=28)$('horizon').value=0;maps();$('play').textContent='暂停';timer=setInterval(()=>{$('horizon').value=+$('horizon').value+1;maps();if(+$('horizon').value>=30)stop()},100)};
window.addEventListener('resize',maps);change();rerank();
