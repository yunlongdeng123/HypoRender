'use strict';
const D=JSON.parse(document.getElementById("payload").textContent),$=id=>document.getElementById(id),put=(id,x)=>$(id).innerHTML=x;
const label=x=>({real:'实拍',Omni:'OmniRe 40K',Z20:'S1 20K',Z25:'S1 25K'})[x]||x;
const num=(v,n=2)=> v==null?'—':(+v).toFixed(n),avg=(ar,n=2)=>num(ar.reduce((a,b)=>a+b,0)/ar.length,n),pct=a=>num(a*100,1)+'%',N=v=>v.toLocaleString('en-US');
function table(h,rows){return '<table><thead><tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(rr=>'<tr>'+rr.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
const alertName={edge:'触边',margin:'峰差小',texture:'纹理弱',peak:'峰值低'};const reject=q=>q.why?.map(s=>alertName[s]).join('、')||'通过';
const aliases=['a3','a17'];let who='a3',n=D.stages.at(-1),name='079_FR_a3',rev=0;
const rows=t=>D.crops[t][name],current=()=>D.data[n],stage=()=>'Z'+n.slice(0,2),stats=()=>current().actors[who];
function tabs(node,arr,value,fun){$(node).replaceChildren();for(const [id,text] of arr){let b=document.createElement('button');b.textContent=text;b.setAttribute('aria-pressed',id===value);b.onclick=()=>fun(id);$(node).append(b)}}
const inks=['#60f6cc','#bd9cff','#51b8ff','#ff8e6c'],descs={photo:['上图为正前，下图为右前','两路裁图位置固定，点击裁图切换深度标记'],view:['深度达标','覆盖不足','偏近','偏远'],pair:['两路达标','单车能恢复','单车仍失败','OmniRe 未达标'],gap:['两者都达标','仅 S1 达标','仅 OmniRe 达标','都未达标']};
function show(){
 const mode=$('mode').value,a=stats(),t=stage(),f=rows('real'),v=current().images[name],r=++rev;
 tabs('raw',a.frames.map(x=>[x,'raw'+x.slice(0,3)]),name,k=>{name=k;show()});
 put('legend',descs[mode].map((x,i)=>mode=='photo'?'<span>'+x+'</span>':'<b style="--c:'+inks[i]+'">'+x+'</b>').join(''));
 const el=$('photos');el.className='grid'+(D.tags.length===4?' four':'');el.style.setProperty('--n',D.tags.length);delete el.dataset.ready;
 el.innerHTML=D.tags.map(k=>{
 const q=rows(k),color=v.color[k[0]=='Z'?'Z':k],active=k===t||k[0]!='Z';
 const detail=active&&color?'<div><span>跨相机 RGB 残差</span><b>'+num(color.residual)+'</b></div>':'';
 return '<figure class="panel"><div class="caption"><b>'+label(k)+'</b>'+(q.px==null?'<span class="warning">'+q.reject.map(z=>alertName[z]).join('、')+'</span>':'<strong>'+num(q.px)+' px</strong>')+'</div><canvas aria-label="'+label(k)+' '+name+'" id="crop'+k+'" width="768" height="1152"></canvas><div class="notes"><div><span>'+(k==='real'?'共视激光':'双目深度达标')+'</span><b>'+(q.depth?q.depth.both+' / ':'')+q.usable+'</b></div>'+(q.depth?'<div><span>正前 / 右前达标</span><b>'+q.depth.one.join(' / ')+'</b></div>':'<div><span>画布</span><b>832 × 480</b></div>')+detail+'</div></figure>'
 }).join('');
 const dual=(tag,i)=>+rows(tag).depth.status[i]%2;
 let done=0;
 for(const tag of D.tags){
   const q=rows(tag),canvas=$('crop'+tag),ctx=canvas.getContext('2d'),image=new Image();
   canvas.onclick=()=>{$('mode').value=mode==='photo'?'view':'photo';show()};
   image.onload=()=>{if(r!==rev)return;ctx.scale(3,3);ctx.drawImage(image,0,0);
   ctx.fillStyle='rgba(8,13,18,.83)';ctx.fillRect(0,191.5,256,1);ctx.font='bold 10px sans-serif';
   for(let j=0;j<2;j++){
       let x=j===0?7:215,y=7+j*192;ctx.fillRect(x,y,34,17);ctx.fillStyle='#fff';ctx.fillText(j===0?'正前':'右前',x+7,y+12);ctx.fillStyle='rgba(8,13,18,.83)';
       if(mode==='photo')continue;
       for(let i=0;i<f.usable;i++){
         let [u,vv]=f.xy[j][i];vv+=192*j;
         let k=null;
         if(mode==='gap'){let z=dual(tag[0]==='Z'?tag:t,i),o=dual('Omni',i);k=z?(o?0:1):(o?2:3)}
         else if(q.depth&&mode==='view')k=+q.depth.class[j][i]%4;
         else if(q.depth){k=dual(tag,i)?0:tag==='Omni'?3:+q.depth.status[i]===2?1:2}
         ctx.beginPath();ctx.arc(u,vv,k==null?1.05:1.23,0,Math.PI*2);ctx.lineWidth=.47;ctx.strokeStyle='#031017';ctx.stroke();ctx.fillStyle=k==null?'#f9fbff':inks[k];ctx.fill()
       }
   }
   if(++done===D.tags.length)el.dataset.ready=String(r)};
   image.src='figures/'+q.file
 }
 const q=rows(t),c=v.conditional,sel=c.depth;
 put('selected','<b>'+who+' · raw'+name.slice(0,3)+' · '+label(t)+'</b>　'+(q.px==null?'至少一个方向没有可靠的配准峰。':'双向配准得到 '+num(q.px)+' px。')+'单独渲染车辆后，'+q.depth.loss+' 束从失败变为达标，'+q.depth.gain+' 束从达标变为失败。');
 put('mix',table(['对照 · 偏移 px','原始','正前换实拍','右前换实拍','车身内部 · '+c.interior7.n+' 束','两模型深度均达标 · '+sel.n+' 束'],[t,'Omni'].map((k,i)=>{const m=i?'Omni':'Z';return [label(k),num(rows(k).px),num(v.mixed['real_'+m]),num(v.mixed[m+'_real']),num(c.interior7.px?.[i+1]),num(sel.px?.[i+1])]}))+'<div class="tiny">— 表示点数不足或配准失败。单路替换保持另一张图、标定与共视点不变。白点表示实测位置。交集模式中，两个 S1 版本各自与 OmniRe 对照，实拍和 OmniRe 列显示选定阶段的交集。</div>');
 put('reject',table(['来源','方向','横向 px','纵向 px','峰值','峰差','纹理幅值','判定'],D.tags.flatMap(k=>rows(k).directions.map((v,j)=>[label(k),j?'右前 → 正前':'正前 → 右前',...v.xy.map(x=>num(x)),num(v.peak,4),num(v.margin,4),num(v.texture),reject(v)]))));
}
function maps(){
 const a=D.allocation,tar=a.lidar[who],keys=['10000',n,'Omni'],obs=a.stages;
 put('maps',keys.map(k=>'<figure class="panel"><div class="caption">'+(k==='Omni'?label(k):label('Z'+k.slice(0,2))==='Z10'?'S1 10K':label('Z'+k.slice(0,2)))+'</div><canvas width="648" height="312" id="heat'+k+'"></canvas></figure>').join(''));
 let scale=Math.log1p(Math.max(...keys.map(k=>Math.max(...obs[k].actors[who].weight.flat()))));
 for(let k of keys){
   let ctx=$('heat'+k).getContext('2d');ctx.fillStyle='#0b131b';ctx.fillRect(0,0,648,312);
   obs[k].actors[who].weight.forEach((row,j)=>row.forEach((x,i)=>{
    let v=Math.log1p(x)/scale;ctx.fillStyle='rgba(67,225,203,'+Math.sqrt(v)+')';ctx.fillRect(i*12,j*12,11.6,11.6);
    let count=tar.top[j][i];if(count){ctx.beginPath();ctx.arc(i*12+6,j*12+6,Math.min(6,2+Math.log1p(count)),0,2*Math.PI);ctx.fillStyle='#ffb355';ctx.fill();ctx.strokeStyle='#141923';ctx.stroke()}
   }))
 }
 put('density',table(['车辆局部统计 · '+who,'高斯数','单粒 α 中位','最大轴 σ 中位','α ≥ 5% 数量','其中距表面 ≤ 10 cm','实测点到中心'],['2000','5000','10000','15000',...D.stages,'Omni'].map(k=>{
    let v=obs[k].actors[who],p=v.near['0.05'];return [k==='Omni'?label(k):'S1 '+(+k/1000)+'K',N(v.total),num(v.opacity[1]*100,2)+'%',num(v.radius_cm[1])+' cm',N(p?.n||0),N(p?.within10||0),p?num(p.nearest_cm[1])+' cm':'—']
 })))
}
function refresh(){
 let t=stage(),g=stats(),a=current().actors,un=g.unified.modes;
 const setActor=id=>{who=id;name=id==='a3'?'079_FR_a3':'049_FR_a17';refresh()};
 for(let id of ['actors','mapactor'])tabs(id,aliases.map(x=>[x,x]),who,setActor);
 put('heading',label(t)+' 对照 OmniRe 40K · 同一批 1,918 束激光，10 组正前与右前共视观测。');
 put('cards',aliases.map(x=>{let s=a[x],d=s.depth.good,f=s.unified.modes;
 return '<div class="card"><strong>'+x+'　'+(x==='a3'?'车身表面与二维错位':'车辆时钟与位姿耦合')+'</strong><p>双目深度达标　S1 '+N(d[0])+' / '+N(s.n)+'　OmniRe '+N(d[2])+' / '+N(s.n)+'</p><p>'+(x==='a3'?'统一标注位姿后，单车仍相差 '+(f.Omni_raw_label.good-f.Z_raw_label.good)+' 束。':'只改车辆基轨迹时刻，单车达标从 '+d[1]+' 变为 '+s.variants.raw_base+' 束。')+'</p></div>'
 }).join(''));
 show();maps();
 put('overview',table(['车辆','图像','配准成功','共同通过','平均偏移 px','双目深度达标','共视 RGB MAE','对实拍色差残差','右前纹理梯度'],aliases.flatMap(x=>['real',t,'Omni'].map(k=>{
   let r=a[x],u=r.reg[k],m=r.color[k===t?'Z':k],v=r.depth.good;return [x,label(k),u.ok+' / '+r.frames.length,r.common,num(u.avg),k==='real'?'—':(k===t?v[0]:v[2])+' / '+N(r.n),num(m.rgb_mae),num(m.residual),num(m.gradient[1])]
 }))));
 let r=g.right,h=g.depth,p=h.paired;
 put('reasons',table([who+' · 失败来源','数量'],[['仅 OmniRe 达标',p[2]],['其中位于车身掩码内部',h.omni_only_core],['其中单车重放能恢复',h.omni_only_solo_success],['其中右前失败',h.omni_only_camera_fail[1]],['右前单车覆盖不足 / 偏近 / 偏远',r.solo_issues.join(' / ')],['偏远中改用中位深度仍偏远',r.late_median_still_late]]));
 put('far','对右前单车仍偏远的光束，沿光线累积贡献达到 10%、50%、90% 时，相对实测深度的平均偏差分别为 '+r.late_p10_p50_p90.map(z=>num(z,3)).join('、')+' m。');
 put('poses',table([who+' · 单车双目达标','S1','OmniRe'],[['各自评测位姿',un.Z_stock.good,un.Omni_learned.good],['仅将 S1 基轨迹改用帧时刻',g.variants.raw_base,'—'],['仅关闭 S1 位姿残差',g.variants.no_residual,'—'],['同一标注框位姿',un.Z_raw_label.good,un.Omni_raw_label.good],['同框右前误差 m',num(un.Z_raw_label.same_pose_mae_m[1],3),num(un.Omni_raw_label.same_pose_mae_m[1],3)]]));
 put('poseNote','右前误差在同框且共同覆盖的 '+N(g.unified.label_pose_common)+' 束上计算。'+(who==='a3'?'这段 a3 几乎静止。统一位姿后仍有差距，首先检查局部几何和遮挡权重。':'a17 的位姿与形状一起学习。单独替换位姿会改变排序，评估时必须同时报告自有位姿与统一位姿。'));
 put('roll',table([who+' · 诊断性调整','共同点数','调整后通过','配对组数','调整前 px','调整后 px'],['real','trial','Omni'].map(l=>{let z=g.shift[l];return [label(l==='trial'?t:l),z.eligible,z.ok+' / '+z.n,z.common_count,...(z.paired_before_after||[null,null]).map(x=>num(x))]})));
 put('rollnote','保持 RGB 不动，把搜索中心从逐列曝光投影改到单机中心曝光投影。仅用两套搜索均有完整边界的光束，前后均值取各自共同成功的组。'+(who==='a3'?'S1 的位移方向对曝光模型很敏感，实拍与 OmniRe 没有同步改善。':'a17 处在图像边缘，左右曝光差会放大运动误差。失败帧继续计入分母。'));
 const sum=(id,k)=>Object.entries(current().observations).filter(([s])=>s.endsWith('_'+id)).reduce((y,[s,u])=>y+u[k],0);
 put('train',table(['相邻训练窗','可见回波像素','无深度','非零深度','其中偏远 > 1 m','深度达标'],aliases.map(x=>[x,...['visible','missing','positive','farther_1m','correct'].map(k=>N(sum(x,k)))])));
 put('trainnote','对每个留出时刻前后 4 帧的训练时刻去重，使用 TOP 首回波、运动补偿、同车标签与有效像素，保留每像素最近可见点。车辆深度始终在 480 × 320 上监督。');
 const plan=D.plan,front=plan.front;
 put('masks','<h3>正前 · 车辆区域被要求降低动态不透明度</h3><p>用实测激光、车辆身份和独立语义交叉确认。按留出时刻前后各 2 帧统计相邻训练样本，a3 的 raw079 窗口有 1,291 / 3,689 个车身点收到背景监督，a17 的 raw054 窗口有 394 / 766 个。单看相邻训练时刻 raw053，a17 是 275 / 275。</p><p>下表将全训练集的候选范围进一步收紧。车身投影必须落在腐蚀后的同一车辆内部，畸变映射一致、缓存深度差不超过 30 cm，且无其他车辆身份冲突。</p><div class="scroll">'+table(['160 个训练时刻','高置信车身点','其中被标为背景','同时命中静态深度锚点'],['all',...aliases].map(k=>{let a=k==='all'?front:plan.focus[k];return [k==='all'?'全部车辆':k,N(a.supported),N(a.negative),N(a.also_background_anchor)]}))+'</div><p>CPU 在动态不透明度为 0.5 时复算原损失，屏蔽上述负项后，7,844 个目标梯度归零，其他位置的同项梯度逐值不变。后续需单独验证静态锚点。</p><h3>侧前 · 全部训练时刻可补多少真实深度</h3><div class="scroll">'+table(['侧前相机','有可靠回波的时刻','安全候选','其中空白','已标且偏远','已标且达标'],Object.entries(plan.side).map(([k,v])=>[k.endsWith("LEFT")?'左前':'右前',v.views_guarded+' / 160',...[v.guarded,v.guarded_empty,v.guarded_old_far,v.guarded_old_same].map(N)]))+'</div><p>全训练集按原 480 × 320 画幅重算，先对全部回波取近，再筛选连续 3 × 3 同车核心，排除多物竞争和更近静态遮挡。右前 a3 占 226,763 / 287,270 个候选。汇报按车、按有效观测等权，同时保留按光束计数和剔除 a3 的结果。</p><p>像素坐标是第一项接线检查。同一批 356,898 个候选在四舍五入和向下取整下，只有 88,662 个落到相同栅格。先逐路核对镜头采样、光栅中心和深度单位。已存的车辆掩码内共有 42,593 个静态深度，只有 3,017 个能直接对照同像素实测回波。</p>');
 let z=g.opacity.full,l=current().levels;
 put('opacity',table([who+' · 倍数','正前','右前','两路达标','新增 / 损失','表面贡献','过近贡献','过远贡献','平均深度偏差'],[1,0,2,3].map(i=>[l[i]+'×',...z.front_right[i],z.pass_both[i]+' / '+g.n,z.newly_pass[i]+' / '+z.newly_fail[i],pct(z.surface[i]),pct(z.near[i]),pct(z.far[i]),num(z.bias_m[i],3)+' m'])));
 put('opacityNote','冻结全部位置和颜色，将目标高斯 α / (1 − α) 乘以表中倍数，逐束重算全场。表面贡献为目标车在容差带内的合成权重均值，平均偏差在四档都覆盖的 '+z.joint_n+' 束上计算。加大不透明度同时会抬高过近贡献。');
 put('future','<p>所有候选从同一 5K 初始化配方起跑。固定物理 FOV、跨帧高程校正、相机模型、轨迹、颜色响应、路面监督、分辨率、增密规则、种子及采样顺序。原 25K 保留作诊断参照。</p><div class="scroll">'+table(['顺序','唯一改动','对照'],[['A','复核原配方的输入、目标和梯度','原坐标校正 5K'],['F1','屏蔽正前可靠车身上的动态不透明度负项，保留 RGB','A'],['F2','只撤销正前冲突区域内的静态几何锚点','A'],['S1','仅屏蔽经实测证实冲突的侧前背景深度','A'],['S2','仅向原本空白的侧前车身像素写入同车可见回波','S1'],['S3','只补回 S1 清除的冲突位置，使用同车回波','S2']])+'</div><p>先做 F1。S1、S2、S3 为侧前实验编号。S2 与 S3 沿用原损失权重与分母，按车重加权独立后测。先验收像素坐标、动态静态互斥、无留出泄漏和开关关闭时的数值回归，再用真实 GPU 短跑验证保存、恢复和评分。</p><p>重点复核第 600、1,200、2,000、5,000 步。检查每车双目达标数、失败原因、≤ 2 px 比例、共同成功组偏移、静态路面 890 束和同步删车。仅合并复验有收益的改动。待监督对齐后再判断车辆时钟、增密和表示升级。</p>');
 put('links',['surface/surface_','pose/common_raster_','images/controls_','pose/correlation_','opacity_','allocation_'].map((x,i)=>'<a href="diagnosis/'+x+n+'.json">'+['表面分布','同框位姿','图像替换','曝光投影','不透明度','高斯分布'][i]+' ↗</a>').join('　'))
}
put('stage',D.stages.map(k=>'<option value="'+k+'">'+label('Z'+k.slice(0,2))+'</option>').join(''));$('stage').value=n;$('stage').onchange=()=>{n=$('stage').value;refresh()};$('mode').onchange=show;
refresh();