'use strict';
const D=JSON.parse(document.getElementById('payload').textContent);
const $=x=>document.getElementById(x), fmt=(x,k=2)=>x==null?'—':x.toFixed(k),pct=x=>x==null?'—':fmt(x*100,1)+'%';
function put(k,s){$(k).innerHTML=s}
function table(head,body){return '<div class="table"><table><thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+body.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
const cams=['正前','左前','右前'],col=['#58dfc1','#8bafff','#ffa376'],names={few:'点不足',peak:'峰值低',texture:'弱纹理',margin:'多解',edge:'触边'};
let picseq=0,sel=-1,view=null;
const cache={};
function pic(f){return cache[f]??=new Promise(done=>{const i=new Image();i.onload=()=>done(i);i.onerror=()=>{$('missing').hidden=false;done(null)};i.src='figures/'+f})}
function curve(){
 const cv=$('trajectory'),ctx=cv.getContext('2d'),w=cv.clientWidth,h=216,l=39,r=w-12,u=h-34,X=i=>l+(r-l)*i/198,Y=y=>u-(u-14)*y/.8;
 cv.width=Math.round(w*2);cv.height=h*2;ctx.scale(2,2);ctx.font='12px Segoe UI';ctx.fillStyle='#b2c1d2';
 function line(x,y,z,t,c){ctx.strokeStyle=c;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(z,t);ctx.stroke()}
 ctx.textAlign='right';for(let i=0;i<=4;i++){line(l,Y(i*.2),r,Y(i*.2),'#2c394b');ctx.fillText((i*.2).toFixed(1),l-6,Y(i*.2)+4)}
 ctx.textAlign='center';for(let i of [0,30,60,90,120,150,180])ctx.fillText(i,X(i),u+20);
 let k=+$('clip').value;line(X(k),Y(0),X(k),Y(.8),'#7e91aa');
 D.series.forEach((s,j)=>{ctx.strokeStyle=col[j];ctx.fillStyle=col[j];ctx.lineWidth=2;ctx.beginPath();s.forEach((y,i)=>i?ctx.lineTo(X(i),Y(y)):ctx.moveTo(X(i),Y(y)));ctx.stroke();ctx.beginPath();ctx.arc(X(k),Y(s[k]),4,0,2*Math.PI);ctx.fill()});
 put('trajHint','raw'+String(k).padStart(3,'0')+(k%5==4?' · 留出插值':' · 训练')+'　<span class="ok">'+fmt(D.series[0][k],3)+'</span> / <span class="blue">'+fmt(D.series[1][k],3)+'</span> m')
}
$('clip').oninput=curve;window.addEventListener('resize',curve);curve();
$('trajectory').onclick=e=>{$('clip').value=Math.round(198*(e.offsetX-39)/($('trajectory').clientWidth-51));curve()};
put('matched',table(['补偿方式','早段 106 组','全部 403 组'],['原始','官方 XYZ','官方 Z','激光估计 Z','官方 XY ＋ 估计 Z','叠加两次 Z'].map((v,i)=>[v,...D.match.map(o=>fmt(o[i],3))])));
function mark(ctx,x,y,r,c,w=1.5){ctx.lineWidth=w;ctx.strokeStyle=c;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.stroke()}
function draw(){
 if(!view)return;
 let {s,t,rec:a}=view,n=a.p.length;
 for(let [id,img,v] of [['src',s,a.p],['dst',t,a.q]]){
  let ctx=$(id).getContext('2d');ctx.clearRect(0,0,960,640);if(!img)continue;ctx.drawImage(img,0,0);v.forEach(([x,y],i)=>{mark(ctx,x,y,i==sel?14:5,'#101722',4);mark(ctx,x,y,i==sel?14:5,i==sel?'white':col[0],2.5)})}
 let [x,y]=a.q[sel],ctx=$('lens').getContext('2d'),f=14;ctx.imageSmoothingEnabled=false;ctx.fillStyle='#080f16';ctx.fillRect(0,0,420,420);
 if(t)ctx.drawImage(t,210-(x+.5)*f,210-(y+.5)*f,960*f,640*f);
 a.lines.forEach((d,j)=>{let [u,v,w]=d.line[sel],z=(x*u+y*v+w)*f,X=210-u*z,Y=210-v*z;ctx.beginPath();ctx.moveTo(X-v*500,Y+u*500);ctx.lineTo(X+v*500,Y-u*500);ctx.lineWidth=3;ctx.strokeStyle=col[j?0:2];ctx.stroke()});
 mark(ctx,210,210,7,'#070c10',5);mark(ctx,210,210,7,'white',2);
 put('match','第 '+(sel+1)+' / '+n+' 个匹配点');
 put('distance','该点到目标极线距离　<span class="hot">'+fmt(Math.abs(a.lines[0].distance[sel]))+'</span> → <strong>'+fmt(Math.abs(a.lines[1].distance[sel]))+' px</strong>　<span class="small">整对图双向中位数 '+fmt(a.row.old[0])+' → '+fmt(a.row.adjust[0])+' px</span>');
 $('lens').dataset.ready=a.row.i+'-'+$('cam').value;
}
async function show(){
 let token=++picseq,i=+$('time').value,j=+$('cam').value,rec=D.demo[(i==24?0:3)+j];
 let [s,t]=await Promise.all([pic(i+'_'+j+'.png'),pic((i+10)+'_'+j+'.png')]);if(token!==picseq)return;
 let ids=rec.q.map((q,k)=>k).sort((a,b)=>Math.abs(rec.lines[0].distance[a])-Math.abs(rec.lines[0].distance[b]));
 sel=ids[Math.floor(ids.length/2)];view={s,t,rec};draw()
}
$('time').onchange=$('cam').onchange=show;
for(const [id,key] of [['src','p'],['dst','q']])$(id).onclick=e=>{if(!view)return;const x=e.offsetX*960/$(id).clientWidth,y=e.offsetY*640/$(id).clientHeight;let m=Infinity;view.rec[key].forEach(([u,v],k)=>{let d=Math.hypot(u-x,v-y);if(d<m){m=d;sel=k}});draw()};
for(const [id,delta] of [['prev',-1],['next',1]])$(id).onclick=()=>{if(!view)return;sel=(sel+view.rec.p.length+delta)%view.rec.p.length;draw()};show();
const named=k=>({real:'实拍',H15:'原版 15K',H20:'原版 20K','20000':'原版 20K',Omni:'OmniRe 40K',D05:'原版 5K',I05:'局部尺度 5K',Z05:'坐标校正 5K'}[k]||(k[0]=='Z'?'校正 ':'原版 ')+k.slice(1)+'K');
const init=D.init,g=init.all,A=D.stage,arm=D.methods.filter(k=>A[k]?.photo),detail=D.rows;
put('lead',D.text.lead);
put('kpi',D.text.kpi.map(([a,b,c])=>'<div class="box"><span class="small">'+a+'</span><b>'+b+'</b><span class="small">'+c+'</span></div>').join(''));
put('lineage',table(['阶段','后代存活数','参与近场遮挡','全部近场遮挡率'],Object.entries(D.family).map(([k,v])=>[({D02:'原版 2K',I02:'局部尺度 2K',Z02:'坐标校正 2K',D05:'原版 5K',I05:'局部尺度 5K',Z05:'坐标校正 5K',D10:'原版 10K'}[k]||named(k)),v.stats.focus.alive,v.stats.focus.hit+' / '+v.all_hit,pct(v.transmission_loss)])));
const pair=(label,v,trans=x=>x)=>[label,...v.map(a=>trans(a))];
const z=init.z,iz=z.all,tri=(a,b)=>[...a,b[1]];
put('first',table(['指标','原版','局部尺度','校正坐标'],[
 pair('a11 左前误差 · m',tri(init.critical.by_cam[1],z.critical.by_cam[1]),x=>fmt(x)),
 pair('a11 达标 / 51',tri(init.critical.good,z.critical.good)),pair('车辆深度 / 6,359',tri(g.pooled.good,iz.pooled.good)),
 pair('配准通过 / 48',[g.success[1],g.success[2],iz.success[2]]),pair('偏移 ≤2 px / 48',[g.under2[1],g.under2[2],iz.under2[2]]),
 pair('均值 · px（'+init.joint.n+' 组）',init.joint.mean,x=>fmt(x)),pair('P95 · px',init.joint.p95,x=>fmt(x)),
 pair('路面达标 / 890',[...init.road,z.road].map(v=>v.static)),pair('路面覆盖 / 890',[...init.road,z.road].map(v=>v.covered)),
 pair('PSNR · dB',tri(init.photo.psnr.mean,z.photo.psnr.mean),x=>fmt(x)),pair('LPIPS',tri(init.photo.lpips.mean,z.photo.lpips.mean),x=>fmt(x,4))]));
put('duals','<h3>删除 a3 后，同一预测用两套路面参考分别评分</h3>'+table(['方法','原参考 · 正前','右前','后段右前','校正参考 · 正前','右前','后段右前'],Object.keys(init.dual).map(k=>[named(k),...['old','new'].flatMap(s=>['front','right','late'].map(l=>{const o=init.dual[k][l][s];return pct(o.pass_count/o.n)}))]))+'<div class="small">每套参考内各方法共用采样位置。每个像素先对相邻 2 × 2 的深度按不透明度加权，再判断达标。两套参考覆盖范围不同，横向读同一列。</div>');
put('firstnote',D.text.init);
function why(r){return r.px==null?'<span class="hot">'+r.reject.map(v=>names[v]).join(' / ')+'</span>':fmt(r.px)+' px'}
async function tiles(target,k,n){
 let el=$(target);el.dataset.ready='';
 el.innerHTML='<div class="tiled '+(k.length===3?'solo':'')+'">'+k.map(v=>'<figure><figcaption>'+named(v)+'</figcaption><canvas width="416" height="504"></canvas><div class="stat">'+why(detail[v][n])+(detail[v][n].good==null?'':' · 深度 '+detail[v][n].good+'/'+detail[v][n].usable)+'</div></figure>').join('')+'</div>';
 let canv=el.querySelectorAll('canvas'),imgs=await Promise.all(k.map(v=>pic(detail[v][n].file)));
 if(el.querySelector('canvas')!==canv[0])return;
 k.forEach((v,j)=>{let c=canv[j].getContext('2d'),row=detail[v][n];if(!imgs[j])return;
 c.drawImage(imgs[j],0,0,416,504);
 c.fillStyle='#0b1017';c.fillRect(0,251,416,2);
 if($(target==='initpic'?'initdots':'dots').checked)row.xy.forEach((points,h)=>points.forEach(([x,y])=>{c.fillStyle='rgba(80,255,210,.75)';c.beginPath();c.arc(2*x+1,2*y+1+h*252,1.6,0,Math.PI*2);c.fill()}))});
 el.dataset.ready=n+'-'+k.join('-')
}
const initDraw=()=>tiles('initpic',['real','D05','I05','Z05'],$ ('initcase').value);$('initcase').onchange=$('initdots').onchange=initDraw;initDraw();
put('summaryscale','<p>'+D.text.scale+'</p>');
put('score',table(['方法','通过 / 48','≤2 px / 48','均值 · px','P95 · px','双目深度 / 6,359','车身残差','静态残差'],D.methods.map(k=>{let a=A[k];return [named(k),a.success,a.under,fmt(a.mean),fmt(a.p95),a.good??'—',fmt(a.rgb),fmt(a.bg)]}))+'<div class="small">均值与 P95 使用所有方法和阶段都匹配成功的 '+D.inter.length+' 组。残差按 54 组车身与 73 组静态共视区域各自等权，0–255 色值。</div>');
put('photo',table(['阶段','PSNR · dB','左前','正前','右前','SSIM-Y','LPIPS','左前 LPIPS','正前 LPIPS','右前 LPIPS','边缘误差'],[...arm,'Omni'].map(k=>{let v=k==='Omni'?D.omni:A[k].photo,a=v.all;return [named(k),fmt(a.psnr),...['LEFT','','RIGHT'].map(t=>fmt(v['CAM_FRONT'+(t?'_'+t:'')].psnr)),fmt(a.ssim_y,4),fmt(a.lpips,4),...['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT'].map(c=>fmt(v[c].lpips,4)),fmt(a.edge_err)]})));
const itxt=p=>p==null?'—':fmt(p[0],3)+' ['+fmt(p[1],3)+', '+fmt(p[2],3)+']';
$('photo').innerHTML+='<details><summary>相对原版 15K 的配对变化与 95% 区间</summary>'+table(['阶段','PSNR · dB','LPIPS','配准均值 · px','车身残差','双目命中率'],arm.slice(1).map(k=>[named(k),...['psnr','lpips','reg','residual','depth'].map(z=>itxt(A[k].ci[z]))]))+'<p class="small">按连续 10 个 raw 为一块，3,000 次有放回抽样。双目命中率按每组命中比例等权，配准使用所有方法共同通过的组。</p></details>';
put('road',table(['阶段','静态覆盖 / 890','静态达标','整图达标','跨相机差 · m','显露达标 · 正前','右前','后段右前'],arm.map(k=>{let a=A[k].road;return [named(k),a.covered,a.static,a.visible,fmt(a.gap,3),...[a.front,a.right,a.late].map(v=>pct(v.rate))]})));
const baseline=$('baseline'),stage=$('stage'),person=$('person'),mode=$('result');
stage.innerHTML=arm.slice(1).reverse().map(k=>'<option value="'+k+'">'+named(k)+'</option>').join('');
person.innerHTML=['全部',...new Set(D.keys.map(n=>detail.real[n].actor))].map(k=>'<option>'+k+'</option>').join('');
function drawTable(){
 if(stage.value==='20000')baseline.value='H15';baseline.disabled=stage.value==='20000';
 const selected=stage.value,bk=baseline.value,items=detail[selected],obs=D.keys.filter(n=>{let r=items[n],base=detail[bk][n];return (person.value==='全部'||r.actor===person.value)&&({all:true,limited:r.usable<30,fail:r.usable>=30&&r.px==null,big:r.px>2,new:base.px==null&&r.px!=null,lost:base.px!=null&&r.px==null}[mode.value])});
 put('ct',obs.length+' / 54 组');
 put('units',table(['时刻 · 相机对 · 目标','有效点','实拍',named(bk),named(selected),'OmniRe','双目达标 · '+named(bk)+' → '+named(selected),'OmniRe 达标'],obs.map(n=>[n.replaceAll('_',' · ').replace('LF','正左').replace('FR','正右'),items[n].usable,...['real',bk,selected,'Omni'].map(k=>why(detail[k][n])),items[n].good==null?'—':detail[bk][n].good+' → '+items[n].good,detail.Omni[n].good??'—'])));
 const gs=A[selected].groups;
 put('why','<details><summary>分相机对、逐车及剔除 a19</summary>'+table(['范围','组数','通过 · '+named(bk),'通过 · '+named(selected),'共同组','偏移 · '+named(bk),'偏移 · '+named(selected),'OmniRe','双目达标 · '+named(selected)],Object.keys(gs).map(k=>[({LF:'正前与左前',FR:'正前与右前',no19:'剔除 a19'}[k]||k),gs[k].n,A[bk].groups[k].success,gs[k].success,gs[k].joint,...[bk,selected,'Omni'].map(z=>fmt(A[z].groups[k].mean)),gs[k].good+'/'+gs[k].rays]))+'</details>')
}
function drawCase(){drawTable();tiles('samples',['real',baseline.value,stage.value,'Omni'],$('which').value)}
baseline.onchange=stage.onchange=$('which').onchange=drawCase;$('dots').onchange=()=>{drawCase();initDraw()};person.onchange=mode.onchange=drawTable;drawCase();
put('decision',D.text.decision.map(s=>'<p>'+s+'</p>').join(''));
put('limits','<b>免责声明</b>　'+D.text.limits);

put('growth',D.text.growth);
put('atten',table(['阶段','近场平均遮挡','a11','其余目标','遮挡 >10% 的组数'],Object.entries(D.guards).map(([k,v])=>[named(k),...[v.all,v.a11,v.other].map(l=>fmt(l.mean_static_alpha*100,3)+'%'),v.all.groups_gt_10pct])));
put('appearance',table(['方法','车身色差','车身残差','静态色差','静态残差','正右静态色差','正右静态残差'],D.methods.map(k=>{let s=A[k];return [named(k),...['vehicles_all','static_all','static_FR'].flatMap(n=>[fmt(s.raw_mae[n]),fmt(s.rdiff[n])])]})));
put('ownership',table(['阶段','车辆归属 / 6,359','左前静态贡献','左前深度误差 · m','a11 达标 / 51'],arm.map(k=>{let s=detail[k]['044_LF_a11'];return [named(k),A[k].owned,pct(s.static[1]),fmt(s.side_mae_m),s.good]})));
let comparisons=arm.slice(1).map(k=>[k,k=='20000'?'H15':'20000']);
if(arm.length>2)comparisons.push([arm.at(-1),'Omni']);
put('intersections',table(['基准 → 对照','新增通过','失去通过','共同组','均值 · px','P95 · px','均值差与 95% 区间'],comparisons.map(([k,p])=>{let s=A[k].paired[p];return [named(p)+' → '+named(k),s.gained,s.lost,s.n,...[s.mean,s.p95].map(v=>v.map(d=>fmt(d)).join(' → ')),itxt(s.ci)]}))+'<div class="small">逐行仅比较这两个阶段都通过的观测。区间按 10 个原始时刻为一块抽样。均值差取对照减基准。</div>');
const evi=D.evidence;
put('cost',table(['阶段','正式步数','训练 CUDA 秒','峰值显存 · GiB','权重 SHA 前 12 位'],Object.entries(evi.stages).map(([k,v])=>[named(k),v.updates,fmt(v.cuda_s,1),fmt(v.peak_mib/1024,2),v.archive.sha256.slice(0,12)]))+table(['工程短跑','步数','CUDA 秒','冷恢复步数','损失差上限'],Object.entries(evi.gates).map(([k,v])=>[k.split('_').map(named).join(' → '),v.smoke,fmt(v.cuda_s,1),v.replay,v.max_loss_abs.toExponential(3)]))+'<p class="small">首轮坐标校正预检沿用旧初始化点数校验，首步前退出，墙钟 52.59 秒。修正后从头执行。已完成正式更新 35,000 步，含原版续训 5,000 步、局部尺度 5,000 步和校正组 25,000 步。另计 5,810 步工程短跑及恢复。之后中止的 630 步累计 CUDA 822.88 秒，未形成完整断点。</p>');

let r69=D.rays.findIndex(p=>p[0]&&!p[1]&&p[2]),token69=0;
async function ray69(){
 let state=$('roadframe').value,token=++token69;
 let imgs=await Promise.all(['CAM_FRONT','CAM_FRONT_RIGHT'].map(v=>pic('069_'+v+'_'+state+'.png')));
 if(token!==token69)return;
 let zoom=$('zoom69').getContext('2d');zoom.fillStyle='#09121c';zoom.fillRect(0,0,416,420);zoom.imageSmoothingEnabled=false;
 const row=D.rays[r69],res=[];
 ['front69','right69'].forEach((name,i)=>{
   let j=i?8:3,ctx=$(name).getContext('2d'),a=imgs[i],x=row[j],y=row[j+1];
   res.push([i?'右前':'正前',x+' × '+y,fmt(row[j+2]),fmt(row[j+3]),fmt(row[j+4])]);
   if(!a)return;ctx.drawImage(a,0,0);
   zoom.drawImage(a,x-25.5,y-52,52,105,i*208,0,208,420);
   mark(zoom,104+i*208,210,10,'#08141e',4);mark(zoom,104+i*208,210,10,'white',2);
   if($('showbeam').checked){
     for(let p of D.rays){let color=!p[2]?col[2]:!p[1]?col[0]:col[1];ctx.fillStyle=color;ctx.fillRect(p[j]-1,p[j+1]-1,3,3)}
     mark(ctx,x+.5,y+.5,11,'#08141e',6);mark(ctx,x+.5,y+.5,11,'white',3)
   }
 });
 put('ray69',table(['机位','像素坐标','激光深度 · m','屏蔽前偏差 · m','屏蔽后偏差 · m'],res));
 $('zoom69').dataset.ready=state;
}
for(let [name,j] of [['front69',3],['right69',8]])$(name).onclick=e=>{
 let best=Infinity,x=e.offsetX*960/$(name).clientWidth,y=e.offsetY*640/$(name).clientHeight;
 D.rays.forEach((p,i)=>{let d=Math.hypot(p[j]-x,p[j+1]-y);if(d<best){best=d;r69=i}});ray69()
};
$('showbad').onclick=()=>{for(let i=0;i<D.rays.length;i++){r69=(r69+1)%D.rays.length;let p=D.rays[r69];if(p[0]&&!p[1]&&p[2])break}ray69()};
$('roadframe').onchange=$('showbeam').onchange=ray69;ray69();
put('road69',table(['静态路面','覆盖 / 890','达标 / 890','正前 MAE · m','右前 MAE · m','跨相机差 · m','P95 · m'],['D05','Z05','Z05_drop_5_clones','Z05_drop_10'].map((k,i)=>{let v=D.road69[k];return [['原版 5K','校正 5K','校正＋屏蔽 5 个新克隆','校正＋屏蔽 5 对父子'][i],v.both_covered,v.both_pass,...[...v.mae_m,v.disagreement_m,v.p95_m].map(n=>fmt(n,3))]})));

put('clear',table(['校正组','临时屏蔽','4 时刻 MAE','短片 MAE','短片帧差','117 图 MAE'],D.clear.map(c=>[named(c.tag),c.selected,...[c.stages[0].mae,c.stages[1].mae,c.stages[1].temporal_mae,c.photo?.mae].map(v=>v?v.map(x=>fmt(x,4)).join(' → '):'未进入')])));

let layerkeys=Object.keys(D.layers);
$('layerstage').innerHTML=layerkeys.slice().reverse().map(k=>'<option value="'+k+'">'+named(k)+'</option>').join('');
function layers(){
 let key=$('layerstage').value,v=D.layers[key].vehicles;
 let each=Object.entries(v);
 put('separate',table(['车辆','光束','单车','合成','单车达标但合成未过','去除后方静态','去除近场静态','OmniRe 合成'],each.map(([id,q])=>[id=='all'?'全车':id,q.n,q.solo[1],q.full[1],q.miss[1],q.late[1],q.near[1],q.omni])));
 put('swappose',table(['单车','原版形状及位姿','原版形状＋校正组位姿','校正组形状＋原版位姿','校正组形状及位姿'],each.filter(([id,q])=>q.swapped).map(([id,q])=>[id,...q.swapped])));
 let r=D.layers[key].replay;
 put('layerread',named(key)+' 的 CPU 稀疏重放与 GPU 逐相机对照，合成判定有 '+r[1][0]+' 项不同，单车有 '+r[1][1]+' 项不同。　<a href="coord/vehicle_depth/layers_'+key.slice(1)+'000.json">分层结果</a>　<a href="coord/vehicle_depth/pose_'+key.slice(1)+'000.json">位姿互换</a>')
}
$('layerstage').onchange=layers;layers();
let covrows=[['H15',D.layers.Z15.base],...layerkeys.map(k=>[k,D.layers[k].coverage])];
put('weakroad',table(['阶段','44 束覆盖','44 束达标','删车后 α<0.1','删车后 α<0.5','同位置 · 旧参考达标','校正参考达标'],covrows.map(([k,r])=>[named(k),r.low,r.correct,r.tenth,r.half,r.old,r.new]))+'<p class="small">校正组 15K 有 44 束的静态覆盖不足，集中在 raw069。固定跟踪这批光束。删车后的两档覆盖统计共 147,253 个车身核心像素。末两列仅在新旧参考都有支持的 14,068 个位置计算。</p>');
