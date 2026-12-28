'use strict';
const $=s=>document.getElementById(s), D=DATA.series, tags=Object.keys(D), last=tags.at(-1);
const num=(v,p=2)=>v==null?'—':v.toFixed(p), pct=v=>v==null?'—':num(v*100,1)+'%', count=v=>v.toLocaleString('zh-CN'), delta=(x)=>'<b class="'+(x>0?'green':x<0?'amber':'')+'">'+(x>0?'+':'')+x+'</b>';
const table=(id,h,rows)=>{$(id).innerHTML='<table><thead><tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(([attrs,cells])=>'<tr '+attrs+'>'+cells.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'};
function opt(s,v,t){$(s).add(new Option(t,v))}
const names={all:'全部车辆',LF:'左前与正前',FR:'正前与右前',without_a3:'去除 a3',without_a19:'去除 a19',without_a11:'去除 a11'};
for(const k of Object.keys(D.A.scores).sort((a,b)=>a.startsWith('a')&&b.startsWith('a')?a.localeCompare(b,'en',{numeric:true}):0))opt('group',k,names[k]||k);
for(const t of tags)opt('trial',t,t+' · '+D[t].label);
$('trial').value=D[DATA.summary.recommend]?DATA.summary.recommend:last;
$('headline').textContent=DATA.summary.head;
$('finding').textContent=DATA.summary.details;
const ref=t=>$('comparison').value==='A'?'A':D[t].ref;
const pair=(t,g)=>t==='A'?null:ref(t)==='A'?g.paired_A:g.paired_px;
const pick=t=>'data-arm="'+t+'" class="pick '+($('trial').value===t?'selected':'')+'"';
const title=t=>'<b>'+t+'</b><small>'+D[t].label+'</small>';
function scores(){
 const g=$('group').value, t=$('trial').value, a=D[t].scores[g],r=D[ref(t)].scores[g];
 $('stats').innerHTML=[[t+' · 双目达标',count(a.good),'共 '+count(a.n)+' 束'],['逐车等权',pct(a.rate_by_actor),'按车内观测均值'],['配准 ≤ 2 px',a.le2+' / '+a.eligible,'成功 '+a.success+' 组']].map(([name,val,tip])=>'<div><small>'+name+'</small><b>'+val+'</b><span>'+tip+'</span></div>').join('');
 table('mainTable',['5K 实验组','参照','双目达标','净变化','覆盖','观测等权','逐车等权','配准成功','≤ 2 px','共同成功均值<span>参照 → 本组 · px</span>'],tags.map(x=>{
 const z=D[x].scores[g],p=pair(x,z);
 return [pick(x),[title(x),x==='A'?'—':ref(x),z.good+' / '+z.n,x==='A'?'—':delta(z.good-D[ref(x)].scores[g].good),z.covered,pct(z.rate_by_unit),pct(z.rate_by_actor),z.success+' / '+z.eligible,z.le2,p?.mean?p.mean.map(v=>num(v)).join(' → ')+' ('+p.n+')':'—']]}));
 const p=pair(t,a), oc=Object.values(D[t].units).filter(u=>'good' in u&&(g==='all'||u.pair===g||u.actor===g||g.startsWith('without_')&&'without_'+u.actor!==g));
 const omni=oc.filter(u=>u.omni_px!=null),both=oc.filter(u=>tags.every(k=>D[k].units[u.name].px!=null));
 let text='OmniRe 40K 同批深度达标 '+a.omni+' / '+a.n+'，配准成功 '+omni.length+' / '+oc.length+'，其中 '+omni.filter(u=>u.omni_px<=2).length+' 组 ≤ 2 px。';
 if(t!=='A'){const gain=ref(t)==='A'?a.rays_A.gain:a.gain,lost=ref(t)==='A'?a.rays_A.loss:a.lost;
 text+=' '+t+' 相对 '+ref(t)+' 新增 '+gain+' 束，损失 '+lost+' 束。'+(p?.p95?'共同成功 P95 为 '+p.p95.map(v=>num(v)).join(' → ')+' px。':'无共同成功观测。')}
 if(both.length&&tags.length>1)text+=' 各 5K 组共同成功 '+both.length+' 组，均值依次为 '+tags.map(k=>k+' '+num(both.reduce((s,u)=>s+D[k].units[u.name].px,0)/both.length)).join('、')+' px。';
 $('joint').textContent=text;
 table('layers',['组别','单车达标','单车过 / 合成失','目标占主导且达标','偏近<span>正前 / 侧前</span>','偏远<span>正前 / 侧前</span>','另一取整达标','RGB MAE','色差残差'],tags.map(k=>{const z=D[k].scores[g];return [pick(k),[k,z.solo_surface.hit,z.solo_only,z.own_hit,z.surface.early.join(' / '),z.surface.late.join(' / '),z.alt_good,num(z.mae),num(z.residual)]]}));
 table('roads',['组别','静态覆盖','静态达标','可见达标','删车覆盖','删车达标','静态色差残差','PSNR ↑','SSIM ↑','LPIPS ↓'],tags.map(k=>{let z=D[k].road,u=z.deleted.new,y=D[k].photo.all;return[pick(k),[k,z.static.covered,z.static.good,z.visible.good,count(u.covered),count(u.good),num(D[k].static.all.residual),num(y.psnr),num(y.ssim_y,4),num(y.lpips,4)]]}));
 document.querySelectorAll('tr[data-arm]').forEach(e=>{e.onclick=()=>{$('trial').value=e.dataset.arm;update()}});
}
let frame='054_FR_a17',serial=0;
const fail={peak:'峰值低',margin:'候选接近',edge:'边界峰',texture:'弱纹理'};
function why(u){if(!('good' in u))return '样本不足';if(u.px!=null)return num(u.px)+' px';const a=u.failure;return '拒绝 · '+[...new Set([...a.f,...a.r])].map(k=>fail[k]||k).join('、')}
function details(){
 const t=$('trial').value, q=$('filter').value, v=D[t];
 const units=Object.values(v.units).filter(u=>q==='focus'?['a3','a17'].includes(u.actor):q==='reject'?('good' in u&&u.px==null):q==='lost'?u.good<D[ref(t)].units[u.name].good:true);
 table('units',['目标 / 时刻','相机对','双目达标','净变化','正前 / 侧前','单车达标','Omni 达标','本组配准','实拍 px','Omni px'],units.map(u=>{let n=u.name;return [v.images[n]?'class="pick '+(frame===n?'selected':'')+'" data-frame="'+n+'"':'', [u.actor+' · '+n.slice(0,3),u.pair==='LF'?'左前 / 正前':'正前 / 右前',u.good==null?'—':u.good+' / '+u.usable,u.good==null||t==='A'?'—':delta(u.good-D[ref(t)].units[n].good),u.good==null?'—':u.front+' / '+u.side,u.solo??'—',u.omni??'—',why(u),num(u.real_px),num(u.omni_px)]]}));
 document.querySelectorAll('tr[data-frame]').forEach(e=>e.onclick=()=>{frame=e.dataset.frame;update();$('images').scrollIntoView()});
}
const palette=['#5bffe0','#f9f6fd','#ff7853','#5ea7ff'];
function dots(ctx,position,flags,mode,omni,mask){
 const area=mode==='solo'||mode==='switch'?1.8:1.22;
 for(let j=0;j<2;j++)position[j].forEach(([x,y],i)=>{
   if(mode==='switch'&&!mask[i])return;const a=Number(flags[j][i]);if(mode==='solo'&&(omni||a<=4))return;
   ctx.beginPath();ctx.arc(x,y+192*j,area,0,Math.PI*2);ctx.fillStyle=palette[a%4];ctx.fill();ctx.strokeStyle='#091218a6';ctx.lineWidth=.34;ctx.stroke()
 });
}
async function pictures(){
 const me=++serial,el=$('pictures'),t=$('trial').value,mode=$('layer').value;
 delete el.dataset.ready;el.replaceChildren();
 const n=frame,a=D.A.images[n],v=D[t].units[n];
 $('frames').replaceChildren();
 for(let k of Object.keys(D.A.images).sort((x,y)=>D.A.units[x].actor.localeCompare(D.A.units[y].actor,'en',{numeric:true})||x.localeCompare(y))){
 let b=document.createElement('button');b.textContent=D.A.units[k].actor+' · '+k.slice(0,3);if(k===n)b.className='active';b.onclick=()=>{frame=k;update()};$('frames').append(b)}
 $('keys').innerHTML=(mode==='rgb'?[]:['达标','未覆盖','偏近','偏远']).map((x,i)=>mode==='solo'&&i===0?'':'<span class="key" style="--c:'+palette[i]+'">'+x+'</span>').join('');
 const before=D[ref(t)].images[n].codes,after=D[t].images[n].codes;
 const mask=Array.from(before[0],(_,i)=>before[0][i]==='4'&&before[1][i]==='4'&&after[0][i]>='4'&&after[1][i]>='4'&&(after[0][i]>'4'||after[1][i]>'4'));
 const list=[...new Set(['real',ref(t),t,'Omni'])];
 el.style.gridTemplateColumns=list.length===3&&innerWidth>900?'repeat(3,minmax(0,1fr))':'';
 let token=list.map(async k=>{
  const old=['real','Omni'].includes(k),real=k==='real',u=old?v:D[k].units[n],image=new Image();
  const src=old?'../s1_h35_20261227/figures/'+a[k]:'figures/'+D[k].images[n].file;
  let card=document.createElement('article'),head=real?'实拍':old?'OmniRe 40K':k+' · 5K',z=real?'':(old?u.omni:u.good)+' / '+u.usable;
  let foot=real?'配准 '+num(u.real_px)+' px':old?(u.omni_px==null?'配准拒绝':'配准 '+num(u.omni_px)+' px'):why(u)+'<br>单车达标 '+u.solo+' 束';
  card.innerHTML='<h3>'+head+'<small>'+z+'</small></h3><canvas width="512" height="768"></canvas><p>'+foot+'</p>';el.append(card);
  image.src=src;await image.decode();if(me!==serial)return;
  const ctx=card.querySelector('canvas').getContext('2d');ctx.scale(2,2);ctx.drawImage(image,0,0);
  if(!real&&mode!=='rgb')dots(ctx,a.xy,old?a.omniCodes:D[k].images[n].codes,mode,old,mask);
  ctx.fillStyle='#0d1520';ctx.fillRect(0,191,256,1.6);
 });
 $('imageNote').textContent=mode==='solo'?'仅标出单视角下车辆独立渲染达标、合成后失败的像素。OmniRe 未提取此项。':v.actor+' · raw'+n.slice(0,3)+'，'+t+' 的 '+v.usable+' 束中，正前达标 '+v.front+' 束，右前达标 '+v.side+' 束。两路同时达标 '+v.good+' 束。';
 if(mode==='switch')$('imageNote').textContent=t==='A'?'A 为参照组。选择另一组可定位相对参照的退步。':v.actor+' · raw'+n.slice(0,3)+'，'+ref(t)+' → '+t+'。两版单车双目都达标、合成由达标转为失败的共 '+mask.filter(Boolean).length+' 束。各渲染图标出相同光束，颜色表示该相机的合成深度。';
 $('trace').textContent=t==='S3'&&ref(t)==='S2'&&n==='054_FR_a17'?'24 束中有 43 个相机观测转为偏近。静态层权重中位数从 4.96% 升到 14.70%，全场深度变化中位数为 −0.53 m。单车层同期变化为 +0.04 m。':'';
 try{await Promise.all(token);if(me===serial)el.dataset.ready=String(me)}catch(e){if(me===serial){$('imageNote').textContent='图像保留在实验盘，请在已连接图像目录的本机打开。';el.dataset.ready='missing'}}
}
table('gradTable',['目标','点数','深度 / 视觉','深度 / RGB','单车 / 全场','单车与全场<span>方向余弦</span>','条件与原混合<span>单车方向余弦</span>','960 / 480'],Object.entries(DATA.grad).map(([k,z])=>{
 const x=z.xyz;
 return ['', [k==='all'?'全部探针':k,count(z.points),num(100*x.full_over_visual,4)+'%',num(100*x.full_over_rgb,3)+'%',num(x.solo_over_full,3),num(x.solo_cos_full,3),num(x.solo_conditional_cos_solo,3),num(x.full960_over_full,3)]]}));
function update(){scores();details();pictures()}
for(let n of ['group','trial','comparison'])$(n).onchange=update;
$('filter').onchange=details;$('layer').onchange=pictures;
update();