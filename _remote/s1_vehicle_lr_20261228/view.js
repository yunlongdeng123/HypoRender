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
 $('note').textContent=(layer?'灰底为独立车辆，白色为高覆盖率。第三、四列显示累计 α。':'三目物理相机原生输出。相同区域裁剪，未对留出图做颜色拟合。')+(marks&&xy?'　橙圈为原版暗斑，绿圈为同图车身。':'');
 $('anchor').textContent=v.anchor||'';
 const labels=layer?['原版 · 单车','调低 · 单车','原版 · α','调低 · α']:['实拍','原版 '+step+'K','调低 '+step+'K','OmniRe 40K'];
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
 setTable('selected',['该画面','裁剪 LPIPS ↓','车身 PSNR ↑','车身 MAE ↓','边缘 MAE ↓','外圈 MAE ↓'],['原版 '+step+'K','调低 '+step+'K','OmniRe 40K'].map((name,j)=>[name,...['crop_lpips','psnr','mae','edge','ring'].map(k=>fmt(v.q[k][j],k==='crop_lpips'?4:2))]));
}
function show(n){
 step=n;const d=DATA[n];render();
 document.querySelectorAll('[data-k]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.k)===n)));
 $('rhead').textContent='删去 a3 后的路面 · '+n+'K';
 $('rtext').textContent=d.roadText;
 setTable('roads',['区域','样本数','双组共同覆盖','覆盖数 ↑','深度达标 ↑','覆盖变化带来','共同覆盖区净增'],d.road.map(a=>[a[0],fmt(a[1],0),fmt(a[2],0),fmt2(a[3],0,1),fmt2(a[4],0,1),...a.slice(5).map(x=>x===null?'—':(x>0?'+':'')+fmt(x,0))]));
 $('sdesc').textContent=d.scaleText;
 setTable('scale',['车辆','世界系初始 σ · cm','车体系估计 σ · cm','实际最大轴 σ · cm','大于两倍的贡献占比'],d.scale.map(a=>[a[0],...a.slice(1,4).map(x=>fmt2(x,2)),fmt2(a[4],1)+' %']));
 roadScene();
 $('selectedStage').textContent=step+'K　原版 → 调低学习率';
 $('reading').textContent=d.reading;$('interval').textContent=d.interval;
 setTable('geo',['对象','达标 / 总束数','配准成功 / 合格组','≤ 2 px','共同成功','平均偏移 px ↓','P95 px ↓','色差残差 ↓'],d.geo.map(([k,g])=>[cn[k]||k,fmt2(g.good,0,1)+' / '+fmt(g.rays,0),fmt2(g.success,0,1)+' / '+g.eligible,fmt2(g.le2,0,1),g.common,g.common?fmt2(g.px_mean,2,-1):'—',g.common?fmt2(g.px_p95,2,-1):'—',fmt2(g.residual,2,-1)]));
 const names={'all':'三目整图','CAM_FRONT_LEFT':'左前','CAM_FRONT':'正前','CAM_FRONT_RIGHT':'右前'};
 setTable('whole',['整图','观测数','PSNR ↑','SSIM-Y ↑','LPIPS ↓','LPIPS 改善数'],Object.keys(names).map(k=>{const v=d.whole[k];return [names[k],v.psnr.n,fmt2(v.psnr.mean,2,1),fmt2(v.ssim_y.mean,4,1),fmt2(v.lpips.mean,4,-1),v.lpips.lower]}));
 function quality(id,names){setTable(id,['对象','样本数','裁剪 LPIPS ↓','改善数','车身 PSNR ↑','SSIM ↑','边缘 MAE ↓','外圈 MAE ↓'],names.map(k=>{let a=d.q[k];return [cn[k]||k,a.n,fmt2(a.crop_lpips.means,4,-1),a.crop_lpips.better,fmt2(a.psnr.means,2,1),fmt2(a.ssim.means,4,1),fmt2(a.edge.means,2,-1),a.ring?fmt2(a.ring.means,2,-1):'—']}))}
 quality('quality',['actor_mean','all','a17','a3','a7','a9','without_a19']);
 quality('vehicles',Object.keys(d.q).filter(x=>/^a\d+$/.test(x)).sort((a,b)=>Number(a.slice(1))-Number(b.slice(1))));
 setTable('failures',['时刻 · 相机对 · 车辆','实拍 px','原版 px','调低后 px','原版拒绝原因','调低后拒绝原因'],d.fail);
}
$('tiles').innerHTML=DATA.tiles.map(([head,num,sub])=>'<div class="tile"><span>'+head+'</span><strong>'+num+'</strong><span>'+sub+'</span></div>').join('');
setTable('drift',['车辆','步数','共同高斯','自身位移 P50 ↓','最近种子 P50 ↓','置信度 P50'],DATA.drift.map(([k,n,r])=>[k,n,fmt(r.n,0),...['displacement_cm','nearest_cm','conf'].map(t=>fmt2([r[t].A[1],r[t].L05[1]],t==='conf'?3:2,t==='conf'?0:-1))]));
setTable('budget',['10K','高斯总量','α > 5%','抽样有贡献','覆盖 90% 贡献','每束平均项数','加权最大轴 σ (cm)'],DATA.budget.map(([k,...a])=>[k,...a.map((x,j)=>fmt2(x,j<4?0:2))]));
function roadScene(){
 const f=DATA[step].roadFiles[roadIndex],pic=$('roadPic');
 press('right',roadIndex===0);press('front',roadIndex===1);
 pic.hidden=false;pic.onerror=()=>{pic.hidden=true;$('rcap').textContent='原图位于优云 figures 目录。'};
 pic.src='figures/'+f;$('rcap').textContent=(roadIndex===0?'raw119 右前':'raw079 正前')+'　·　Z 为原版，L 为调低学习率　·　'+step+'K';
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
 for(const [i,l] of ['5K 原版','5K 调低','10K 原版','10K 调低'].entries()){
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