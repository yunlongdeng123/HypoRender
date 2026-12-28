const $=id=>document.getElementById(id),fmt=(x,k=2)=>x==null?'—':k?x.toFixed(k):x.toLocaleString('en-US'),fmt2=([a,b],k=2,d=0)=>fmt(a,k)+'<span>→</span><b class="'+((b-a)*d>0?'better':(b-a)*d<0?'worse':'')+'">'+fmt(b,k)+'</b>';
const setTable=(id,head,rows)=>$(id).innerHTML='<table><thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const cases=['a17_044_F','a17_049_R','a3_079_R','a3_084_F','a7_119_R','a7_154_F','a9_119_F','a11_044_L'];
const cn={F:'正前',R:'右前',L:'左前',LF:'正前 / 左前',FR:'正前 / 右前',actor_mean:'车辆等权',all:'全部观测',without_a19:'剔除 a19'};
for(const k of cases){const [a,t,c]=k.split('_');$('case').add(new Option(a+'　raw'+t+'　'+cn[c],k))}
const press=(id,on)=>$(id).setAttribute('aria-pressed',String(on));
let roadIndex=0,step=10,layer=false,marks=true,wide=false,seq=0;
function render(){
 const r=DATA[step],key=$('case').value,v=r.examples[key],xy=v.mark;
 const shot=new Image(),token=++seq;
 $('panels').replaceChildren();$('panels').dataset.wide=String(wide);
 $('fallback').hidden=true;$('marks').disabled=!xy;
 press('b5',step===5);press('b10',step===10);press('layer',layer);press('wide',wide);press('marks',marks&&!!xy);
 $('note').textContent=(layer?'灰底为独立车辆，白色为高覆盖率。第三、四列显示累计 α。':'三目物理相机原生输出。相同区域裁剪，未对留出图做颜色拟合。')+(marks&&xy?'　橙圈为Z 组暗斑，绿圈为同图车身。':'');
 $('anchor').textContent=v.anchor||'';
 const labels=layer?['B0 · 单车','B1 · 单车','B0 · α','B1 · α']:['实拍','B0 '+step+'K','B1 '+step+'K','OmniRe 40K'];
 shot.onerror=()=>{if(token===seq)$('fallback').hidden=false};
 shot.onload=()=>{
   if(token!==seq)return;
   const w=shot.naturalWidth/4,h=shot.naturalHeight;
   for(let i=0;i<4;i++){
    const panel=document.createElement('figure'),title=document.createElement('figcaption'),c=document.createElement('canvas');
    title.textContent=labels[i];c.width=w;c.height=h;c.setAttribute('aria-label',key+' '+labels[i]);
    const b=c.getContext('2d');b.drawImage(shot,i*w,0,w,h,0,0,w,h);
    if(xy&&marks){for(let j=0;j<2;j++){const [x,y]=xy[j];b.beginPath();b.arc(x,y,Math.max(11,w*.04),0,Math.PI*2);b.lineWidth=4;b.strokeStyle='#09111baa';b.stroke();b.lineWidth=2;b.strokeStyle=j?'#69ffca':'#ff9c53';b.stroke()}}
    panel.append(title,c);$('panels').append(panel);
   }
 };
 shot.src='figures/'+(layer?v.isolated:v.file);
 setTable('selected',['该画面','裁剪 LPIPS ↓','车身 PSNR ↑','车身 MAE ↓','边缘 MAE ↓','外圈 MAE ↓'],['B0 '+step+'K','B1 '+step+'K','OmniRe 40K'].map((name,j)=>[name,...['crop_lpips','psnr','mae','edge','ring'].map(k=>fmt(v.q[k][j],k==='crop_lpips'?4:2))]));
}
let mixMode=false;function show(n){
 step=n;const d=DATA[n];render();beamView();
 document.querySelectorAll('[data-k]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.k)===n)));
 $('rhead').textContent='删去 a3 后的路面 · '+n+'K';
 $('rtext').textContent=d.roadText;
 const t=d.triad;
 const headers=['组别','车辆 LPIPS ↓','整图 PSNR ↑','整图 LPIPS ↓','配准 / 48','≤2 px','共同偏移 px ↓','双目达标 / 6359','单车层达标','可见路面达标','删车覆盖率','静态色差残差 ↓'];
 setTable('triple',headers,['Z　原版','B0　低学习率','B1　车体系初始化'].map((lab,i)=>[lab,fmt(t.quality.actor_mean[i],4),fmt(t.whole.psnr[i]),fmt(t.whole.lpips[i],4),t.actors.all.success[i],t.actors.all.le2[i],fmt(t.joint.px_mean[i]),fmt(t.actors.all.good[i],0),fmt(t.actors.all.solo_good[i],0),t.road.visible_good[i],fmt(t.road.covered[i]/33607*100,1)+'%',fmt(t.static_residual.all[i])]));
 $('sameSet').textContent='本表偏移使用三组均成功的 '+t.joint.n+' 组。下表采用 B0、B1 的共同成功组。相机对、目标和时刻固定。';
 const rr=d.recover.covered;
 $('recovery').textContent='Z 到 B0 失去覆盖的 '+fmt(rr.old_loss,0)+' 格中，B1 恢复了 '+fmt(rr.recovered,0)+' 格。两条基线都覆盖、到 B1 新丢失的有 '+fmt(rr.new_loss,0)+' 格。';
 setTable('roads',['区域','样本数','双组共同覆盖','覆盖数 ↑','深度达标 ↑','覆盖变化带来','共同覆盖区净增'],d.road.map(a=>[a[0],fmt(a[1],0),fmt(a[2],0),fmt2(a[3],0,1),fmt2(a[4],0,1),...a.slice(5).map(x=>x===null?'—':(x>0?'+':'')+fmt(x,0))]));
 $('sdesc').textContent=d.scaleText;
 setTable('scale',['车辆','初始 σ · cm','宽轴贡献 %','实际最大轴 σ · cm','大于两倍的贡献占比'],d.scale.map(a=>[a[0],...a.slice(1,4).map(x=>fmt2(x,2)),fmt2(a[4],1)+' %']));
 roadScene();
 $('selectedStage').textContent=step+'K　B0 → B1';
 $('reading').textContent=d.reading;$('interval').textContent=d.interval;
 setTable('geo',['对象','达标 / 总束数','配准成功 / 合格组','≤ 2 px','共同成功','平均偏移 px ↓','P95 px ↓','色差残差 ↓'],d.geo.map(([k,g])=>[cn[k]||k,fmt2(g.good,0,1)+' / '+fmt(g.rays,0),fmt2(g.success,0,1)+' / '+g.eligible,fmt2(g.le2,0,1),g.common,g.common?fmt2(g.px_mean,2,-1):'—',g.common?fmt2(g.px_p95,2,-1):'—',fmt2(g.residual,2,-1)]));
 const names={'all':'三目整图','CAM_FRONT_LEFT':'左前','CAM_FRONT':'正前','CAM_FRONT_RIGHT':'右前'};
 setTable('whole',['整图','观测数','PSNR ↑','SSIM-Y ↑','LPIPS ↓','LPIPS 改善数'],Object.keys(names).map(k=>{const v=d.whole[k];return [names[k],v.psnr.n,fmt2(v.psnr.mean,2,1),fmt2(v.ssim_y.mean,4,1),fmt2(v.lpips.mean,4,-1),v.lpips.lower]}));
 function quality(id,names){setTable(id,['对象','样本数','裁剪 LPIPS ↓','改善数','车身 PSNR ↑','SSIM ↑','边缘 MAE ↓','外圈 MAE ↓'],names.map(k=>{let a=d.q[k];return [cn[k]||k,a.n,fmt2(a.crop_lpips.means,4,-1),a.crop_lpips.better,fmt2(a.psnr.means,2,1),fmt2(a.ssim.means,4,1),fmt2(a.edge.means,2,-1),a.ring?fmt2(a.ring.means,2,-1):'—']}))}
 quality('quality',['actor_mean','all','a17','a3','a7','a9','without_a19']);
 quality('vehicles',Object.keys(d.q).filter(x=>/^a\d+$/.test(x)).sort((a,b)=>Number(a.slice(1))-Number(b.slice(1))));
 setTable('failures',['时刻 · 相机对 · 车辆','实拍 px','B0 px','B1 px','B0拒绝原因','B1拒绝原因'],d.fail);
}
$('tiles').innerHTML=DATA.tiles.map(([head,num,sub])=>'<div class="tile"><span>'+head+'</span><strong>'+num+'</strong><span>'+sub+'</span></div>').join('');
setTable('drift',['车辆','步数','共同高斯','自身位移 P50 ↓','最近种子 P50 ↓','置信度 P50'],DATA.drift.map(([k,n,r])=>[k,n,fmt(r.n,0),...['displacement_cm','nearest_cm','conf'].map(t=>fmt2([r[t].L05[1],r[t].K05[1]],t==='conf'?3:2,t==='conf'?0:-1))]));
setTable('budget',['10K','高斯总量','α > 5%','抽样有贡献','覆盖 90% 贡献','每束平均项数','加权最大轴 σ (cm)'],DATA.budget.map(([k,...a])=>[k,...a.map((x,j)=>fmt2(x,j<4?0:2))]));
function roadScene(){
 const f=DATA[step].roadFiles[roadIndex],pic=$('roadPic');
 press('right',roadIndex===0);press('front',roadIndex===1);
 pic.hidden=false;pic.onerror=()=>{pic.hidden=true;$('rcap').textContent='原图位于优云 figures 目录。'};
 pic.src='figures/'+f;$('rcap').textContent=(roadIndex===0?'raw119 右前':'raw079 正前')+'　·　L 为 B0，K 为 B1　·　'+step+'K';
}
$('front').onclick=()=>{roadIndex=1;roadScene()};$('right').onclick=()=>{roadIndex=0;roadScene()};
document.querySelectorAll('[data-k]').forEach(b=>b.onclick=()=>show(Number(b.dataset.k)));
$('case').onchange=render;for(const [id,i] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('case').selectedIndex=($('case').selectedIndex+i+cases.length)%cases.length;render()};
$('layer').onclick=()=>{layer=!layer;render()};$('wide').onclick=()=>{wide=!wide;render()};$('marks').onclick=()=>{marks=!marks;render()};$('b5').onclick=()=>show(5);$('b10').onclick=()=>show(10);show(step);
function matrix(){
 const m=$('matrix'),actors=['a17','a3','a7','a19','a11','a1','a10','a23'];
 const names=Object.keys(DATA.matrix).sort((a,b)=>actors.indexOf(a.split('_')[2])-actors.indexOf(b.split('_')[2])||a.localeCompare(b));
 m.style.gridTemplateColumns='100px repeat('+names.length+',minmax(0,1fr))';
 m.append(document.createElement('b'));
 for(let a of actors){let n=names.filter(k=>k.endsWith('_'+a)).length,t=document.createElement('b');t.style.gridColumn='span '+n;t.textContent=a;m.append(t)}
 function select(k){
  m.querySelectorAll('button').forEach(el=>el.classList.toggle('chosen',el.dataset.name===k));
  const [raw,side,car]=k.split('_'),z=DATA.matrix[k];
  const val=x=>x==null?'未通过':fmt(x)+' px';
  $('rvalue').textContent=car+'  ·  raw'+raw+'  ·  '+cn[side]+'　　5K　'+val(z[0])+' → '+val(z[1])+'　　 10K　'+val(z[2])+' → '+val(z[3]);
 }
 for(const [i,l] of ['5K B0','5K B1','10K B0','10K B1'].entries()){
  const label=document.createElement('label');label.textContent=l;m.append(label);
  let prior='';
  for(const k of names){
   const x=DATA.matrix[k][i],car=k.split('_')[2],b=document.createElement('button');
   b.className=(x==null?'rejected':x>2?'above2':'le2')+(prior===car?'':' start');
   b.dataset.name=k;b.textContent=x==null?'×':x>2?'+':'✓';
   b.title=l+' · '+k+' · '+(x==null?'配准未通过':fmt(x)+' px');b.setAttribute('aria-label',b.title);
   b.onfocus=b.onclick=b.onmouseenter=()=>select(k);m.append(b);prior=car;
  }
 }
 select(names[0]);
}
matrix();
setTable('initTable',['车辆','初始点数','初始 σ 中位数','初始 σ P90','缩至一半以下','最后一次超限剪除','满额后数量'],DATA.init.map(([k,n,p,q,h,cut,post])=>[k,fmt(n,0),fmt2(p),fmt2(q),fmt(h,0),fmt2(cut,0),fmt2(post,0)]));
for(const [i,arm] of DATA.capacity.entries()){
 const line=document.createElement('div');line.className='capRow';
 line.innerHTML='<b>B'+i+'</b>'+arm.map(([n,x])=>'<div><span>'+n+' 步</span><div class="bars"><i style="width:'+(x/325874*100)+'%;background:'+(i?'var(--cyan)':'var(--blue)')+'"></i></div><small>'+fmt(x,0)+'</small></div>').join('');
 $('capacity').append(line);
}
setTable('tailTable',DATA.tail.header,DATA.tail.rows);
for(const [label,file] of DATA.tail.files){const f=document.createElement('figure');const b=document.createElement('b');b.textContent=label;const im=new Image();im.alt=label;im.onerror=()=>{im.hidden=true};im.src='figures/'+file;f.append(b,im);$('tailPanels').append(f)}

function beamView(){
 const a=DATA[step].beams,s=a.all,h=a.transition;
 press('depthBtn',!mixMode);press('staticBtn',mixMode);
 $('beamHead').textContent=step+'K 时，这一帧的双目深度达标数从 '+a.good[0]+' 降至 '+a.good[1]+'。原达标后失效的 '+h.lost+' 束中，'+a.lost_core+' 束位于双侧车身内部。其余 47 组共视观测合计净增 '+(a.rest[1]-a.rest[0])+' 束。';
 $('legend').textContent=mixMode?'浅青代表静态贡献高，色阶上限 15%':'蓝色偏近，橙色偏远，色阶范围 ±1 m';
 const box=$('rays');box.replaceChildren();
 function pick(j,k){
  const c=a.bins[j].cells[k]; if(!c)return;
  box.querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.position===j+'_'+k));
  $('inspectBeam').textContent=(j?'右前':'正前')+' · 第 '+(Math.floor(k/6)+1)+' 行，第 '+(k%6+1)+' 列，'+c[0]+' 束。合成偏差 '+fmt(c[1])+' → '+fmt(c[2])+' m，静态贡献 '+fmt(c[3]*100,1)+'% → '+fmt(c[4]*100,1)+'%。';
 }
 for(let j=0;j<2;j++)for(let arm=0;arm<2;arm++){
  const tile=document.createElement('article'),grid=document.createElement('div');
  tile.textContent=(j?'右前':'正前')+' · B'+arm;grid.className='grid';tile.append(grid);box.append(tile);
  a.bins[j].cells.forEach((c,k)=>{
    if(!c){grid.append(document.createElement('i'));return}
    const b=document.createElement('button'),x=c[(mixMode?3:1)+arm],z=Math.min(1,Math.abs(x)/(mixMode ? 0.15 : 1)),hi=mixMode?[105,229,192]:x<0?[89,175,254]:[254,155,89];
    b.style.background='rgb('+hi.map((y,i)=>Math.round([43,65,84][i]*(1-z)+y*z)).join(',')+')';
    b.dataset.position=j+'_'+k;b.title=tile.textContent+' · '+c[0]+' 束 · '+(mixMode?fmt(x*100,1)+'%':fmt(x,3)+' m');
    b.setAttribute('aria-label',b.title);b.onclick=b.onfocus=b.onmouseenter=()=>pick(j,k);grid.append(b);
  })
 }
 const ranked=a.bins[0].cells.map((q,k)=>[k,q?q[0]:-1]).sort((x,y)=>y[1]-x[1]);pick(0,ranked[0][0]);
 setTable('beamTable',['共同 '+s.n+' 束','合成偏差 m','单车偏差 m','两者之差 m','单车 α','静态层贡献'],['正前','右前'].map((c,i)=>[c,...['composite','vehicle','composite_minus_vehicle','vehicle_alpha','static'].map(k=>fmt2(s[k].mean[i],3))]));
}
$('depthBtn').onclick=()=>{mixMode=false;beamView()};$('staticBtn').onclick=()=>{mixMode=true;beamView()};
