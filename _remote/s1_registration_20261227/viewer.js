'use strict';
const $=s=>document.getElementById(s), all=data.rows, tested=all.filter(x=>x.m), labs=['实拍','D15','H15','OmniRe'], actors=[...new Set(all.map(v=>v.actor))].sort((a,b)=>+a.slice(1)- +b.slice(1));
const fmt=(x,n=2)=>x==null?'—':x.toFixed(n),pct=x=>fmt(x*100,1)+'%',mean=a=>a.length?a.reduce((a,b)=>a+b,0)/a.length:null;
const ok=(v,t,l)=>'<span class="'+(v?'ok':'bad')+'">'+(v?t:l)+'</span>',table=(top,body)=>'<table><thead><tr>'+top.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+body.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const name=v=>'raw'+v.name.slice(0,3)+' · '+v.actor+' · 正前 / '+(v.side==2?'左前':'右前');
const pair=v=>v.side==2?'左前':'右前', ids={edge:'触及边界',texture:'纹理不足',margin:'峰差不足',peak:'峰值不足'};
const causes=z=>[...new Set([...z.f.why,...z.r.why])].map(x=>ids[x]).join('、');
const filters=[['H15 失败',v=>v.m&&!v.m[2].ok],['新增失败',v=>v.m&&v.m[1].ok&&!v.m[2].ok],['恢复成功',v=>v.m&&!v.m[1].ok&&v.m[2].ok],['两组都失败',v=>v.m&&!v.m[1].ok&&!v.m[2].ok],['H15 成功但偏移 > 3 px',v=>v.m&&v.m[2].ok&&v.m[2].px>3],['仅 OmniRe 通过（比 H15）',v=>v.m&&!v.m[2].ok&&v.m[3].ok],['仅 H15 通过（比 OmniRe）',v=>v.m&&v.m[2].ok&&!v.m[3].ok],['点数不足',v=>!v.m],['全部样本',v=>true]];
$('filter').replaceChildren(...filters.map(([s,f],i)=>new Option(s+' · '+all.filter(f).length,i)));
$('actorPick').replaceChildren(new Option('全部车辆',''),...actors.map(a=>new Option(a,a)));
let subset=[],current=null;
function fill(first){
 const a=$('actorPick').value,f=filters[+$('filter').value][1];
 subset=all.filter(v=>(!a||v.actor==a)&&f(v));
 $('pick').replaceChildren(...subset.map(v=>new Option(name(v),v.name)));
 $('chips').innerHTML=subset.map(v=>'<button class="'+(!v.m?'muted':v.m[2].ok?'ok':'bad')+'" data-case="'+v.name+'">'+v.actor+' / '+v.name.slice(0,3)+'</button>').join('');
 $('comparison').hidden=!subset.length;
 $('pick').disabled=$('prev').disabled=$('next').disabled=subset.length<2;
 if(!subset.length){$('count').textContent='无匹配样本，请调整筛选';return}
 show(subset.find(v=>v.name==first)||subset[0])
}
function show(v){
 current=v;$('pick').value=v.name;$('count').textContent=(subset.indexOf(v)+1)+' / '+subset.length;
 document.querySelectorAll('[data-case]').forEach(b=>b.classList.toggle('active',b.dataset.case===v.name));
 $('caseTitle').textContent=name(v);
 $('caption').textContent='上排正前，下排'+pair(v)+'。共视点 '+v.n+'，可配准点 '+v.usable+'。青色为保留点，橙色为边缘剔除点。点击图片放大。';
 const path='figures/'+v.name+'_';
 $('rgb').src=path+'views.png';$('dots').src=path+'dots.png';$('tested').hidden=!v.m;
 if(!v.m){$('why').textContent='两图去除边缘后仅余 '+v.usable+' 点，少于 30，未计入 48 例。';return}
 const d=v.d,h=v.m[2],g=v.m[1];
 $('heat').src=path+'cost.png';
 let why=h.ok?(g.ok?'两组均通过':'H15 恢复通过'):(g.ok?'H15 新增失败':'两组均失败')+' · '+causes(h);
 let view='';
 if(v.actor=='a7')view='右前图靠近左边缘，注意白皮卡尾灯、尾门和保险杠的轮廓。';
 if(v.actor=='a11')view='注意近处杆件及周边灰色遮挡。左前静态层在共视点的平均贡献为 '+pct(d.background[1][0])+' → '+pct(d.background[1][1])+'。';
 if(v.actor=='a17')view='近车仅有狭窄车身条带共视，注意侧窗、门把手与尾灯。';
 if(v.actor=='a3')view='黑色轿车的两路图像可以匹配，需另外查看偏移量及独立深度。';
 if(v.name=='184_LF_a19')view='同一时刻实拍也因峰差不足失败，属于困难观测。';
 if(v.name=='119_LF_a10')view='仅 32 个点，反向搜索触边。观察车轮和车门上的异常色块。';
 if(v.actor=='a1')view='关注图像边缘仅部分露出的车头和前轮。';
 $('why').textContent=why+'。'+view;
 $('match').innerHTML=table(['来源','匹配判定','偏移 px','最小峰值','最小峰差','深度 MAE m','双目达标束'],v.m.map((q,i)=>[labs[i],ok(q.ok,'通过',causes(q)),q.ok?fmt(q.px):'—',fmt(Math.min(q.f.peak,q.r.peak),4),fmt(Math.min(q.f.margin,q.r.margin),6),i?fmt(d.mae[i-1],3):'参考',i?d.good[i-1]+' / '+d.n:'—']));
 $('directions').innerHTML=table(['方向','候选 Δx','候选 Δy','峰值','峰差','灰度标准差','判定'],v.m.flatMap((r,i)=>[r.f,r.r].map((q,j)=>[labs[i]+' · '+(j?'反向':'正向'),...q.xy.map(x=>fmt(x)),fmt(q.peak,4),fmt(q.margin,6),fmt(q.texture),ok(q.ok,'通过',q.why.map(x=>ids[x]).join('、'))])));
 $('depth').innerHTML=table(['相机','实测 Z m','模型','合成误差 m','目标车贡献','静态贡献','单车误差 m'],[0,1].flatMap(k=>[0,1,2].map(j=>[k?pair(v):'正前',fmt(d.z[k]),labs[j+1],fmt(d.by_cam[k][j],3),j==2?'—':pct(d.owner[k][j]),j==2?'—':pct(d.background[k][j]),j==2?'—':fmt(v.solo[k][j],3)])));
 $('motion').textContent='合成误差取 '+d.joint+' 束共同覆盖点，单车误差取全部 '+d.n+' 束。D15 至 H15 的位姿改变量分别为 '+v.pose.map(q=>fmt(q.delta_mm,2)+' mm / '+fmt(q.angle_deg,3)+'°').join('、')+'。'
}
function jump(n){$('filter').value=filters.length-1;$('actorPick').value='';fill(n);$('inspect').scrollIntoView()}
$('filter').onchange=$('actorPick').onchange=()=>fill();$('pick').onchange=()=>show(subset.find(v=>v.name==$('pick').value));
for(let [k,n] of [['prev',-1],['next',1]])$(k).onclick=()=>show(subset[(subset.indexOf(current)+n+subset.length)%subset.length]);
$('toggle').onclick=()=>{$('dots').hidden=!$('dots').hidden;$('toggle').setAttribute('aria-pressed',!$('dots').hidden)};
document.addEventListener('click',e=>{
 const el=e.target.closest('button');if(!el)return;
 if(el.dataset.jump)jump(el.dataset.jump);
 if(el.dataset.case)show(subset.find(v=>v.name==el.dataset.case));
 if(el.dataset.actor){$('actorPick').value=el.dataset.actor;$('filter').value=filters.length-1;fill();$('inspect').scrollIntoView()}
 if(el.dataset.road)drawRoad(el.dataset.road)
});
function enlarged(el){
 const d=el.cloneNode(true);d.removeAttribute('id');d.querySelectorAll('[id]').forEach(q=>q.removeAttribute('id'));
 $('zt').textContent=el.id=='roadimage'?'路面 · 正前与右前':name(current)+' · 实拍 / D15 / H15 / OmniRe 40K';
 $('zb').replaceChildren(d);$('zoom').showModal()
}
for(let id of ['board','hot','roadimage'])$(id).onclick=()=>enlarged($(id));$('closeZ').onclick=()=>$('zoom').close();
$('actorTable').innerHTML=table(['车辆','样本','实拍','D15','H15','OmniRe','共同成功','H15 / Omni 偏移 px','D / H / Omni 达标束'],[...actors,'全部'].map(a=>{
 let group=tested.filter(v=>a=='全部'||v.actor==a),good=group.filter(v=>v.m.every(z=>z.ok));
 return [a=='全部'?a:'<button data-actor="'+a+'">'+a+'</button>',group.length,...labs.map((_,j)=>group.filter(v=>v.m[j].ok).length),good.length,[2,3].map(j=>fmt(mean(good.map(v=>v.m[j].px)))).join(' / '),[0,1,2].map(j=>group.reduce((s,v)=>s+v.d.good[j],0)).join(' / ')]
}));
$('pairs').innerHTML=table(['正前','右前','成功'],[['H15','H15','7 / 17'],['H15','OmniRe','17 / 17'],['OmniRe','H15','7 / 17'],['H15','实拍','17 / 17']]);
$('weights').innerHTML=['D15','H15'].map((l,j)=>l+'　静态 '+['62.1','83.8'][j]+'%　<span class="ok">车身 '+['37.9','16.2'][j]+'%</span><div class="bar"><i style="width:'+ [62.1,83.8][j]+'%"></i><i style="flex:1"></i></div>').join('');
$('path').innerHTML=table(['同一配准画布','D15','H15','OmniRe'],[['960 校色前',28,32,'—'],['960 校色后',32,31,41],['480 校色后',33,35,39]]);
function sweep(){
 let t=+$('threshold').value/10000;$('tau').textContent=fmt(t,4);
 $('sweep').innerHTML=table(['来源','成功 / 48','成功且 ≤ 2 px','成功且 ≤ 3 px','成功且 ≤ 5 px'],labs.map((s,i)=>{
 let pass=tested.map(v=>v.m[i]).filter(x=>[x.f,x.r].every(z=>!z.edge&&z.peak>=.55&&z.margin>=t&&z.texture>=5));
 return [s,pass.length,...[2,3,5].map(k=>pass.filter(z=>z.px<=k).length)]
 }))
}
$('threshold').oninput=sweep;$('reset').onclick=()=>{$('threshold').value=150;sweep()};
function drawRoad(n){
 let f=data.road.by_frame[n].all,c=f.changes,raw=('00'+n).slice(-3);
 $('rtabs').innerHTML=Object.keys(data.road.by_frame).map(r=>'<button data-road="'+r+'" class="'+(n==r?'active':'')+'">raw'+('00'+r).slice(-3)+'</button>').join('');
 $('rdesc').textContent='双目达标 '+(c.retained+c.lost)+' → '+(c.retained+c.gained)+' / '+f.n+'　·　新增失败 '+c.lost+' 束　·　恢复 '+c.gained+' 束　·　持续失败 '+c.both_failed+' 束';
 $('roadimage').src='figures/road_'+raw+'.png';
 $('rtable').innerHTML=table(['束号','变化','正前 Z','正前误差 D → H','右前 Z','右前误差 D → H'],data.road.changes.filter(q=>q.raw==n).map(q=>[q.beam,q.state=='lost'?'<span class="bad">新失分</span>':'<span class="ok">恢复</span>',...[q.front,q.right].flatMap(k=>[fmt(k.gt),fmt(k.D15.dz,3)+' → '+fmt(k.H15.dz,3)])]))+'<p class="note">单位为米，正误差表示偏远，负误差表示偏近。</p>'
}
fill('044_LF_a11');sweep();drawRoad('69');
if(location.hash.startsWith('#case-')&&all.some(r=>r.name===location.hash.slice(6)))jump(location.hash.slice(6));

for(const [id,values,max] of [['zbars',[1.7134,2.11537,.94676],2.5],['abars',[3802,3751,5023],6359]]){
 $(id).innerHTML=values.map((v,j)=>'<div class="graph"><em>'+labs[j+1]+'</em><span><i style="background:'+['#8fa5c0','#91baff','#61dfcc'][j]+';width:'+(v/max*100)+'%"></i></span><b>'+(max>10?v+' · '+pct(v/max):fmt(v,3))+'</b></div>').join('')
}