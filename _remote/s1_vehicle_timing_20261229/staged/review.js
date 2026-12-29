'use strict';
const $=id=>document.getElementById(id), S=JSON.parse($('data').textContent);
let k='10',v=S[k],ticket=0,board=null;
const labels=['B0','B1','B2','B1+B2'], text={GT:'实拍',OmniRe:'OmniRe 40K · 拟合'};
const T=(head,rows)=>'<div class="scroll"><table><thead><tr>'+head.map(z=>'<th>'+z+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(z=>'<td>'+z+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const set=(n,h)=>{$(n).innerHTML=h};
const fmt=(x,n=0)=>x==null?'—':n=='%'?(x*100).toFixed(2)+'%':n?x.toFixed(n):x.toLocaleString('en-US');
const fmtrow=(name,vals,n=0)=>[name,...vals.map(b=>fmt(b,n))];
const options=(key,obj,def)=>{let prev=$(key).value;set(key,Object.entries(obj).map(([x,y])=>'<option value="'+x+'">'+y+'</option>').join(''));$(key).value=Object.hasOwn(obj,prev)?prev:def};
const signed=(x,n)=>'<span class="'+(x>0?'plus':x<0?'minus':'')+'">'+(x>0?'+':'')+x.toFixed(n)+'</span>';
const effects={lpips_actor:'15 车等权 LPIPS',lpips_observation:'377 个观测 LPIPS',good:'双目合格率 · 百分点',excluding_079:'剔除 a3 raw079 · 百分点',success:'配准成功率 · 百分点',le2:'≤ 2 px 比例 · 百分点',offset:'共同配准偏移 · px',residual:'车辆色差残差'};
function contrasts(){
 let id=$('effect').value,c=v.ci[id].contrasts,n=id.startsWith('lpips')?5:3;
 let deltas={stage:'B2 相对 B0',knn:'B1 相对 B0',joint_vs_stage:'组合相对 B2',joint_vs_knn:'组合相对 B1',joint_vs_base:'组合相对 B0',interaction:'两项交互'};
 set('effects',T(['比较','改善量','95% 区间下界','上界'],Object.entries(deltas).map(([key,name])=>[name,signed(c[key].gain,n),...c[key].ci95.map(z=>fmt(z,n))])));
}
function main(){
 let m=v.metrics, dep=S['depth_'+k].all;
 let lines=[['lpips_actor','15 车等权 LPIPS ↓',5],['lpips_observation','377 个观测 LPIPS ↓',5],['psnr','整图 PSNR · dB ↑',3],['ssim_y','整图 SSIM-Y ↑',4],['lpips','整图 LPIPS ↓',4],
 ['residual','车辆色差残差 ↓',3],['static_residual','静态色差残差 ↓',3],['success','配准成功 / 48'],['le2','偏移 ≤ 2 px / 48'],['offset','共同配准均值 · px / '+v.common,3],['p95','共同配准 P95 · px',3],
 ['covered','双目覆盖 / 6,359'],['good','合成深度合格 / 6,359'],['solo_good','独立车层合格 / 6,359'],['excluding_079','剔除 a3 raw079 / 6,046'],['road','可见路面合格 / 890'],['deleted_covered','删车后覆盖 / 33,607'],['deleted_good','删车后合格 / 33,607']];
 let t=lines.map(([key,name,n])=>fmtrow(name,[v.original[key],...m[key]],n));
 for(let name of ['depth','solo_depth']){
  let part=dep[name];
  t.splice(name=='depth'?13:15,0,fmtrow((name=='depth'?'合成':'车层')+' MAE · m / '+part.n,[null,...part.mae_m],3));
 }
 set('metrics',T(['指标','Z',...labels],t));
 let cams=Object.entries(v.per_camera).flatMap(([key,g],i)=>['psnr','ssim_y','lpips'].map(q=>fmtrow(['左前','正前','右前'][i]+' '+q.toUpperCase(),g[q],4)));
 cams.push(fmtrow('共视按组平均合格率',m.rate_by_unit,'%'),fmtrow('共视按车平均合格率',m.rate_by_actor,'%'),fmtrow('车辆共视 RGB MAE',m.mae,3));
 set('cameras',T(['相机',...labels],cams)+T(['单车 LPIPS',...labels,'OmniRe 40K · 拟合'],Object.keys(v.lpips_by_actor).map(key=>fmtrow(key,[...v.lpips_by_actor[key],v.omni[key]],4))));
 contrasts();
 const ref=v.paired_references;
 set('ref',T(['六方交集',...ref.order],[fmtrow('成功 / 48',ref.success),fmtrow('≤ 2 px / 48',ref.le2),fmtrow('均值 · px / '+ref.common,ref.offset,3),fmtrow('P95 · px',ref.p95,3)]));
 let g=v.groups;set('groups',T(['样本','激光束数',...labels.map(l=>l+' 合格'),...labels.map(l=>l+' ≤ 2 px')],Object.entries(g).map(([key,p])=>[({all:'全部',without_a19:'剔除 a19'})[key]||key,p.rays,...p.good,...p.le2.map(x=>x+' / '+p.eligible)])));
 let u=v.raw079;
 set('a3',T(['正前 + 右前',...labels],[fmtrow('合成合格 / 313',u.good),fmtrow('车层合格 / 313',u.solo_good),fmtrow('车层累计不透明度',u.vehicle_alpha,'%'),fmtrow('静态层贡献',u.static,'%'),fmtrow('合成深度偏差 · m',u.bias_m,3),fmtrow('独立车层偏差 · m',u.solo_bias_m,3),fmtrow('合成减车层 · m',u.mixed_m,3)]));
 $('a3note').textContent='均值取四组车层与合成层双目均覆盖的 '+u.common+' 束。正值表示深度偏远。合成减车层还受其他遮挡层影响。';
 bad();mass();image();
}
function bad(){
 let tab=$('filter').value,reason={margin:'歧义',peak:'低峰',edge:'边界',texture:'弱纹理'};
 let r=Object.entries(v.registration).filter(([key,a])=>tab=='all'||a.px.some(p=>tab=='fail'?p==null:p!=null&&p>2));
 let rows=r.map(([key,a])=>[key,a.rays,...a.px.map((p,i)=>p==null?'<span class="minus">'+[...new Set([...a.failure[i].f,...a.failure[i].r])].map(s=>reason[s]).join(' / ')+'</span>':p.toFixed(2))]);
 set('bad',T(['时刻 · 相机对 · 车辆','束数',...labels],rows));
}
function mass(){
 const z=v.topology,rows=labels.slice(2).flatMap(g=>z[g].events.map(e=>[g,fmt(e.step),fmt(e.before),fmt(e.native_old+e.native_new),fmt(e.cap_old),fmt(e.cap_new),fmt(e.new_kept),fmt(e.after),fmt(e.a18.after)]));
 set('events',T(['组别','步数','增密前','常规剪枝','超额裁旧','超额裁新','当次新点留存','增密后','a18'],rows));
 const id=$('actor').value,a=v.mass[id],m=[fmtrow('所有车辆点数',labels.map(l=>z[l].points))];
 for(let [key,name,n] of [['n','该车点数'],['above5','不透明度 > 5%'],['visible_rows','在共视光束有贡献'],['owner','车身在合成中的贡献','%'],['median_cm','最大主轴 σ 中位数 · cm',2],['weighted_cm','按成像贡献加权 σ · cm',2],['mass_above5','> 5% 点的贡献占比','%']]) m.push(fmtrow(name,a.map(x=>x[key]),n));
 if(k=='10')m.push(fmtrow('后期点数',a.map(x=>x.late)),fmtrow('后期点贡献占比',a.map(x=>x.late_share),'%'));
 if(v.edges[id])m.push(fmtrow('车身内部覆盖',v.edges[id].body_covered,'%'),fmtrow('轮廓外环覆盖',v.edges[id].outside_covered,'%'));
 set('mass',T([id,...labels],m));
 set('tail',T(['训练视图',...labels],[fmtrow('a18 点数',v.mass.a18.map(r=>r.n)),...['actor_u8_changed','full_u8_changed','full_max_delta','visible_peak'].map((key,i)=>fmtrow(['车身内变化像素','全图变化像素','浮点最大变化','车身贡献峰值'][i],labels.map(l=>z[l].tail?.[key]),i<2?0:4))]));
}
function wipe(){
 if(!board)return;
 let {im,obj}=board,cut=+$('slider').value/100,w=obj.tile_width,h=obj.height,target=$('wipe'),c=target.getContext('2d');
 target.width=w*2;target.height=h*2;
 let p=Math.round(w*2*cut);
 for(let [id,x,d] of [['left',0,p],['right',p,w*2-p]]){
  c.save();c.beginPath();c.rect(x,0,d,2*h);c.clip();c.drawImage(im,obj.order.indexOf($(id).value)*w,0,w,h,0,0,w*2,h*2);c.restore();
 }
 c.fillStyle='white';c.fillRect(p-1,0,2,h*2);
 $('caption').textContent='左侧 '+$('left').selectedOptions[0].text+'　 /　右侧 '+$('right').selectedOptions[0].text+'　 ·　原生裁片 '+w+' × '+h+' px';
}
function image(){
 let t=++ticket,key=$('crop').value,kind=$('layer').value,obj=v.images.find(e=>e.key==key&&e.kind==kind),im=new Image;
 board=null;let names=Object.fromEntries(obj.order.map(s=>[s,text[s]||s]));
 options('left',names,'B0');options('right',names,'B1+B2');
 im.onload=()=>{
  if(t!=ticket)return;
  board={im,obj};$('zoom').hidden=false;
  set('pictures','<div class="tiles '+kind+'">'+obj.order.map(l=>'<figure><canvas></canvas><figcaption>'+names[l]+'</figcaption></figure>').join('')+'</div>');
  document.querySelectorAll('.tiles canvas').forEach((c,i)=>{c.width=obj.tile_width;c.height=obj.height;c.getContext('2d').drawImage(im,i*c.width,0,c.width,c.height,0,0,c.width,c.height)});
  wipe();
 };
 im.onerror=()=>{if(t==ticket){set('pictures','<div class="notice">精选裁片保存在本机报告和优云实验目录中。请打开本机报告查看。</div>');$('zoom').hidden=true;$('caption').textContent=''}};
 im.src='figures/'+k+'/'+obj.file;
}
function timeline(){
 const depth=S.depth_5_10.all;
 let format=(a,b,n=0)=>a.map((val,i)=>fmt(val,n)+' → '+fmt(b[i],n));
 let list=[['15 车等权 LPIPS',...format(S['5'].metrics.lpips_actor,S['10'].metrics.lpips_actor,4)],['偏移 · px / '+depth.common_px,...format(depth.mean.slice(0,4),depth.mean.slice(4),3)],['合成 MAE · m / '+depth.depth.n,...format(depth.depth.mae_m.slice(0,4),depth.depth.mae_m.slice(4),3)]];
 for(let [key,label] of [['good','双目合格'],['road','路面合格'],['deleted_good','删车合格']])list.push([label,...format(S['5'].metrics[key],S['10'].metrics[key])]);
 set('age',T(['5K → 10K',...labels],list));
 let cost=Object.entries(S.cost).map(([group,x])=>[group,...['formal','smoke','replay'].map(stage=>(x.charges.filter(c=>c.kind==stage).reduce((y,o)=>y+o.training_cuda_s,0)/60).toFixed(2)),...x.peak_mib.map(a=>(a/1024).toFixed(2))]);
 set('cost',T(['组别','正式 · 分','短跑 · 分','重放 · 分','5K 峰值 GiB','续训峰值 GiB'],cost));
}
function change(stage){
 k=stage;v=S[k];document.querySelectorAll('[data-k]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.k==k)));
 document.querySelectorAll('.stage').forEach(s=>s.textContent=k+'K');
 main();
}
options('effect',effects,'lpips_actor');
options('actor',Object.fromEntries(Object.keys(v.mass).sort((a,b)=>+a.slice(1)-b.slice(1)).map(a=>[a,a])),'a17');
options('crop',{'a3_079_R':'a3 · raw079 · 右前','a3_084_F':'a3 · raw084 · 正前','a17_044_F':'a17 · raw044 · 正前','a17_049_R':'a17 · raw049 · 右前'},'a3_079_R');
for(let b of document.querySelectorAll('[data-k]'))b.onclick=()=>change(b.dataset.k);
$('actor').onchange=mass;$('effect').onchange=contrasts;$('filter').onchange=bad;
$('crop').onchange=$('layer').onchange=image;$('left').onchange=$('right').onchange=$('slider').oninput=wipe;
timeline();change('10');
