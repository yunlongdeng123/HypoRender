"use strict";
const $=k=>document.getElementById(k),fmt=(x,n=2)=>x==null?'失败':x.toFixed(n),pct=x=>fmt(100*x,1)+'%',num=x=>x.toLocaleString('en-US');
function table(key,h,rows,selected=-1){
  $(key).innerHTML='<table><thead><tr>'+h.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+rows.map((a,i)=>'<tr class="'+(i===selected?'highlight':'')+'">'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function tabs(key,items,val,cb){
  items.forEach(([v,label])=>{
    const b=document.createElement('button');b.textContent=label;b.setAttribute('aria-pressed',v===val);
    b.onclick=()=>{[...$(key).children].forEach(a=>a.setAttribute('aria-pressed',a===b));cb(v)};$(key).append(b)
  })
}
const pics={};function imageFor(key){
  if(!pics[key]){const im=new Image();im.src='figures/'+key+'.png';pics[key]=im.decode().then(()=>im).catch(()=>{$('missing').hidden=false;return null})}
  return pics[key]
}
let t=44,j=1,m='rgb',version=0;
function tile(canvas,im,k,coords=[],mask=null){
  if(!im)return;
  const c=canvas.getContext('2d');c.drawImage(im,0,k*84,128,84,0,0,512,336);
  if(mask){const u=document.createElement('canvas');u.width=128;u.height=84;const h=u.getContext('2d');h.drawImage(mask,0,0);h.globalCompositeOperation='multiply';h.fillStyle='#ff4455';h.fillRect(0,0,128,84);
  c.save();c.globalCompositeOperation='screen';c.imageSmoothingEnabled=false;c.drawImage(u,0,0,512,336);c.restore()}
  coords.forEach(([x,y])=>{c.beginPath();c.arc((x-[0,832][j]+.5)*4,(y-[322,310][j]+.5)*4,2.7,0,2*Math.PI);c.fillStyle='#fff7bd';c.strokeStyle='#121926';c.lineWidth=1.2;c.fill();c.stroke()});
}
async function draw(){
 const id=++version,s=D.samples.find(x=>x.raw===t),r=D.plots.ref[t],v=s.views[j],p=r.pair;
 const l=['正前','左前'][j],labels=['实拍','H15 原始','临时抑制','OmniRe 40K'],keys=m==='rgb'?[0,1,2,3]:[1,2];
 $('overall').src='figures/'+t+'_1_frame.png';
 $('caption').textContent='raw0'+t+'　/　'+l+'　/　a11';
 $('units').innerHTML=m==='rgb'?'128 × 84 原生裁片':'0<span class="legend"></span>'+(m==='z'?'80 m':'100%');
 $('tiles').className=keys.length===4?'quad':'duo';
 const subtitles=m==='rgb'?['相机观测','冻结 15K','同一相机 / 同一位姿','全帧拟合']:m==='z'?['',...v.z.map(x=>fmt(x)+' m')]:['',...v[m].map(pct)];
 $('tiles').innerHTML=keys.map((k,i)=>'<div class="tile"><div class="row"><b class="'+(k===2?'mint':'')+'">'+labels[k]+'</b><small>'+subtitles[k]+'</small></div><canvas width="512" height="336"></canvas></div>').join('');
 const ns=[...$('tiles').querySelectorAll('canvas')];
 $('sub').textContent='同束双目深度达标　H15 '+s.dual[0]+'/'+s.n+'　→　抑制后 '+s.dual[1]+'/'+s.n+'　　 OmniRe '+r.depth.good[2]+'/'+s.n+'　　 激光平均光轴深度 '+fmt(v.gt_z)+' m';
 const by=r.depth.by_cam[j];
 table('metric',['共视区域','H15','抑制后','OmniRe'],[['二维配准 / px',fmt(r.px.H15),fmt(p.px[2]),fmt(r.px.Omni)],[l+'误差 / m',...v.mae.map(a=>fmt(a)),fmt(by[2])],['a11 贡献',...v.a11.map(pct),'—'],['静态贡献',...v.static.map(pct),'—'],['色差残差',...p.residual.map(a=>fmt(a)),'—']],0);
 $('ruleText').textContent='车身独立渲染误差 '+fmt(v.solo_error)+' m。配准与色差由正前、左前共同计算。';
 table('matcher',['图像','正向峰','反向峰','最低纹理','判定'],r.score.map((s,k)=>[labels[k],fmt(s.f.peak,3),fmt(s.r.peak,3),fmt(Math.min(s.f.texture,s.r.texture)),s.ok?'<span class="mint">通过</span>':'<span class="orange">失败</span>']),2);
 const im=await imageFor(t+'_'+j+'_'+m);if(id!==version)return;
 ns.forEach((can,k)=>tile(can,im,k,$('points').checked?v.coords:[]));$('tiles').dataset.ready=[t,j,m,$('points').checked].join('-');
}
tabs('raw',[39,44,49,54].map(a=>[a,'raw0'+a]),44,v=>{t=v;draw()});tabs('cam',[[1,'左前'],[0,'正前']],1,v=>{j=v;draw()});tabs('mode',[['rgb','RGB'],['a11','a11 贡献'],['static','静态贡献'],['z','合成深度']],'rgb',v=>{m=v;draw()});$('points').onchange=draw;draw();
table('four',['时刻','H15 / px','抑制后 / px','OmniRe / px','双目达标'],D.samples.map(s=>{let p=D.plots.ref[s.raw];return ['0'+s.raw,fmt(p.px.H15),fmt(p.pair.px[2]),fmt(p.px.Omni),s.dual[0]+'/'+s.n]}),1);
const stages=Object.keys(D.trace.states);
function spatial(k){
 let c=$('spatial').getContext('2d'),g=D.plots.spatial[k];
 c.clearRect(0,0,960,540);c.font='22px Segoe UI';c.lineWidth=1.5;
 let x=n=>180+n*173,y=n=>416-n*134;
 c.fillStyle='#95adbf';c.fillText('相对高度 / m',30,50);c.fillText('世界 X 位移 / m',715,514);
 for(let i=0;i<=4;i++){c.strokeStyle='#324553';c.beginPath();c.moveTo(x(i),64);c.lineTo(x(i),460);c.stroke();c.fillText(i,x(i)-5,490)}
 for(let i=0;i<3;i++){c.beginPath();c.moveTo(72,y(i));c.lineTo(910,y(i));c.stroke();c.fillText(i,34,y(i)+6)}
 for(let type of ['all','occluding']){
   for(const [a,b,n] of g[type]){c.globalAlpha=Math.min(1,.32+.16*Math.log2(n+1));c.fillStyle=type==='all'?'#60aeff':'#ffb064';c.fillRect(x(a*.04-1),y(b*.04-1)-5.4,7,5.6)}
 }
 c.globalAlpha=1;c.fillStyle='#62e3bf';c.fillRect(x(0)-12,y(0)-2,24,4);c.fillRect(x(0)-2,y(0)-12,4,24);
 const r=D.trace.states[k];c.fillStyle='#d0e3f3';c.fillText(k+'   ·   '+num(r.n)+' 个存活',595,50);
 table('states',['断点','同源存活','命中','近场遮挡'],stages.map(key=>{const a=D.trace.states[key];return [key,num(a.n),a.hit,pct(a.extinction)]}),stages.indexOf(k));
}
tabs('stage',stages.map(k=>[k,k]),'H15',spatial);spatial('H15');
function cumulative(){
 const c=$('cumulative').getContext('2d'),x=i=>95+780*i/589,y=v=>423-v*346;
 c.font='22px Segoe UI';c.fillStyle='#9fb2c8';c.strokeStyle='#344351';
 for(let i=0;i<5;i++){c.fillText(i*25+'%',20,y(i/4)+7);c.beginPath();c.moveTo(95,y(i/4));c.lineTo(895,y(i/4));c.stroke()}
 for(let k of [0,150,300,450,589])c.fillText(k,x(k)-12,460);
 for(let [key,clr,label] of [['before','#ffba7d','原始'],['after','#62e3bf','抑制后']]){
 let s=D.plots.extra[key];c.strokeStyle=clr;c.lineWidth=5;c.beginPath();c.moveTo(x(0),y(0));s.forEach((v,i)=>c.lineTo(x(i+1),y(v)));c.stroke();c.fillStyle=clr;c.fillText(label+' '+pct(s[s.length-1]),690,y(s[s.length-1])-18)
 }
 c.fillStyle='#a6bacd';c.fillText('遮挡点累积数量',405,500)
}
cumulative();
table('uids',['UID','出生步','深度 m','不透明度','帧 / 束'],D.trace.focus.top.map(x=>[x.uid,num(x.birth),fmt(x.z,3),fmt(100*x.alpha,3)+'%',x.free+' / '+x.beams]));
Promise.all(['hole_rgb','hole_alpha','hole_mask'].map(imageFor)).then(([x,y,z])=>{tile($('hole0'),x,0);tile($('hole1'),y,0);tile($('hole2'),y,1,[],z)});
function frame(i){
 const rows=D.photo.filter(x=>x.raw===i),a=D.pairs.find(x=>x.raw===i&&x.actor==='a11');
 table('views',['raw0'+i,'RGB 变化像素','实拍 MAE 原始','抑制后','α > 0.9 降至 < 0.5'],rows.map((r,j)=>[['正前','左前','右前'][j],num(r.changed),fmt(r.mae[0],3),fmt(r.mae[1],3),r.lost||0]),1);
 $('match').textContent=(i%5===4?'留出帧':'训练帧')+'　·　'+(a?'a11 双向配准 '+fmt(a.px[1])+' → '+fmt(a.px[2])+' px，色差残差 '+fmt(a.residual[0])+' → '+fmt(a.residual[1]):'a11 共视点不足 30 个，未参与配准')
}
tabs('times',Array.from({length:16},(_,i)=>[i+39,'0'+(i+39)]),45,frame);frame(45);
[...$('times').children].forEach((b,k)=>{let s=D.photo.filter(x=>x.raw===39+k),i=document.createElement('i');if(s.some(x=>x.changed))i.style.background=s.some(x=>x.lost)?'#ffba7d':'#62e3bf';b.append(i)});
table('classes',['受影响区域','有效格子','覆盖跌破 0.5','共覆盖测深点','深度 MAE / m','达标点数','新增 / 丢失'],Object.entries(D.coverage).map(([k,v],i)=>{let z=D.depth[k];return [['路面','杆件、灯、标志','车辆','其他'][i],num(v.n),num(v.lost50),num(z.joint),z.mae.map(x=>fmt(x)).join(' → '),z.pass_z.map(num).join(' → '),num(z.gain)+' / '+num(z.lost)]}));