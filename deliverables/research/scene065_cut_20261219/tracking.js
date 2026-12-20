'use strict';
const el=id=>document.getElementById(id),v=el('vid'),list=el('case');
const names={match:['匹配','good'],no_box_5m:['5 m 内无框','lost'],below_review_score:['低分','skew'],center_error:['中心偏差','skew'],other_vehicle_nearest:['错配','dim'],wrong_class_or_multiple:['类别等','dim']};
let key='diff115/L1',tick=75,loaded='',wide=false;
const preferred=[key,'native115/L1','clean115/L1','gate115/L1','native115/L2','native115/L3','native115/L3_late','native115/base'];
const order=preferred.concat(Object.keys(cases).filter(k=>!preferred.includes(k)));
const title=i=>'raw'+String(i).padStart(3,'0');
const ticks=[60,65,70,75,80,85,90,95];
for(const k of order)list.add(new Option(cases[k].label,k));
function status(r){return wide&&r.at_3m?'match':r.status}
function button(label,cls,action) {
 const b=document.createElement('button');b.textContent=label;b.className=cls;b.onclick=action;return b
}
function grid(){
 el('thead').innerHTML='<tr><th>回合</th>'+ticks.map(i=>'<th>'+title(i)+'</th>').join('')+'<th>命中</th></tr>';
 el('rows').replaceChildren();
 for(const k of el('expand').parentNode.open?order:preferred){
  const row=el('rows').insertRow(), series=cases[k];
  row.insertCell().append(button(series.label,k===key?'on':'',()=>show(k,tick)));
  let good=0;
  for(const i of ticks){
   const r=series.frames[i],s=status(r);
   if(i>=65&&s==='match')good++;
   const b=button(names[s][0],names[s][1]+(k===key&&tick===i?' selected':''),()=>show(k,i));
   b.setAttribute('aria-label',series.label+' '+title(i)+' '+names[s][0]);row.insertCell().append(b)
  }
  row.insertCell().textContent=good+'/7'
 }
}
function seek(){
 if(v.readyState>=1)v.currentTime=cases[key].frames[tick].time
}
function show(k,i){
 const s=cases[k];if(!s.frames[i])return;
 key=k;tick=i;list.value=k;
 const r=s.frames[i],near=r.nearest_box,m=status(r),isA=near&&near.nearest==='a17'&&near.error_m<=5;
 if(loaded!==k){loaded=k;v.onloadedmetadata=seek;v.src='media/'+k.replace('/','_')+'.mp4'}else seek();
 const box=el('outline');box.hidden=!r.roi;
 if(r.roi){
  const [l,t,u,b]=r.roi;Object.assign(box.style,{top:t/3.2+'%',left:l/4.8+'%',width:(u-l)/4.8+'%',height:(b-t)/3.2+'%'})
 }
 el('tick').textContent=title(i);el('state').textContent=names[m][0];el('state').style.color=m==='match'?'#8ae6d0':m==='no_box_5m'?'#ffab9e':'#ffcc89';
 const metrics=[['最近框中心偏差',near?near.error_m.toFixed(2)+' m':'无输出框'],['a17 近邻候选',isA?'ID '+near.id+' · '+near.score.toFixed(3):'无'],['正前可见区域',r.px[1].toLocaleString()+' px'],['车体距图底',r.bottom_margin_px==null?'—':r.bottom_margin_px+' px']];
 if(r.occ)metrics.push(['当前车框内占据',r.occ.hit[0]+' / '+r.occ.total[0]],['框内最高加权概率',r.occ.peak[0].toFixed(6)]);
 el('metrics').innerHTML=metrics.map(([a,b])=>'<div><small>'+a+'</small><strong>'+b+'</strong></div>').join('');
 const detail={no_box_5m:'核查全部类别和已输出分数，a17 周围 5 米内没有框。',below_review_score:'模型输出过框，得分低于页面的 0.30 匹配线。',center_error:'有轿车框，但中心偏差超过当前匹配半径。',other_vehicle_nearest:'最近的模型框更接近其他车辆。',wrong_class_or_multiple:'可见近邻框，类别或位置不满足匹配标准。',match:'该时刻满足轿车类别、分数和中心距离要求。'};
 el('detail').textContent=detail[m]+(m!==r.status?' 只有放宽到 3 米后才命中。':'');
 el('prev').disabled=!s.frames[i-5];el('next').disabled=!s.frames[i+5];
 el('keys').replaceChildren(...ticks.map(n=>button(title(n),n===i?'on':'',()=>show(key,n))));
 grid()
}
v.onerror=()=>{el('caption').textContent='本机回放媒体未挂载，可查看右侧逐帧记录。'};
list.onchange=()=>show(list.value,cases[list.value].frames[tick]?tick:95);
el('radius').onchange=()=>{wide=el('radius').value==='3';show(key,tick)};
el('prev').onclick=()=>show(key,tick-5);el('next').onclick=()=>show(key,tick+5);
el('expand').parentNode.ontoggle=()=>{el('expand').textContent=el('expand').parentNode.open?'收起附加工况':'显示全部 15 组';grid()};
function sample(){
 const primary=el('guide').value==='refs';
 el('sheet').href=el('sample').src='media/pose_'+el('guide').value+'.jpg';
 el('sampletext').textContent=(primary?'从上至下为 raw045、060、075、095。前三帧车顶与车牌区的相对横向位置误差均值从车宽的 15.66% 降至 0.91%。末帧车牌已出画。':'从上至下为 raw010、028、035、045。四帧相对横向位置误差均值从车宽的 8.25% 降至 1.09%。')+' 点击查看大图。'
}
el('guide').onchange=sample;sample();show(key,tick);
window.addEventListener('keydown',e=>{if(e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();show(key,tick+(e.key==='ArrowLeft'?-5:5))}});
if(parent!==window)new ResizeObserver(()=>parent.postMessage({trackingHeight:document.querySelector('main').offsetHeight+35},'*')).observe(document.querySelector('main'));
