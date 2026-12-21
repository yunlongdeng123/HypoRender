"use strict";
const d=window.study, $=id=>document.getElementById(id), keys=['uniad','vad','sd'], names=['UniAD','VAD','SparseDrive'], colors=['#ffbb7c','#8dbfff','#68debd'];
const fmt=(v,n=3)=>v==null?'—':Number(v).toFixed(n), raw=i=>'raw'+String(i).padStart(3,'0');
const show=r=>'<span class="'+(r.hit?'ok':'no')+'">'+(r.hit?'匹配':!r.within?'超距或无框':'低分')+'</span>';
const press=(node,on)=>node.setAttribute('aria-pressed',String(on));
function table(id,c,rows){
 $(id).innerHTML='<table><thead><tr>'+c.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function front(j){
 const f=d.layers.uniad[j];
 $('which').textContent=raw(f.raw)+'　纵向净距 '+fmt(f.gap_m,2)+' m';
 $('margin').textContent='原生车体离画底 '+f.bottom_margin_px+' px　·　正前 '+f.owner_px_frl[0].toLocaleString('en-US')+' px';
 [...$('timeline').children].forEach((n,k)=>press(n,k+12===j));
 table('base',['模型','分数','中心误差','结果'],keys.map((k,a)=>{
   const r=d.prior[k][j];
   return ['<span style="color:'+colors[a]+'">'+names[a]+'</span>',fmt(a?r.score:r.query_score),fmt(a?r.error_m:r.query_error,2)+' m',!a&&!r.hit?'<span class="no">未输出</span>':show(r)];
 }));
 table('proj',['模型','柱覆盖','画内点 / 总点','落入车框'],keys.slice(0,2).map((k,a)=>{
   const p=d.layers[k][j];
   return [names[a],p.any_front_camera_cells+' / '+p.cells,p.front_refs+' / '+4*p.cells,p.front_roi_refs];
 }));
}
for(let j=12;j<20;j++){
 const el=document.createElement('button');
 el.innerHTML=raw(j*5)+keys.map((k,a)=>{
   const r=d.prior[k][j],s=a?r.score:r.query_score;
   return '<i title="'+names[a]+' '+fmt(s)+'"><em style="width:'+100*s+'%;background:'+colors[a]+'"></em></i>';
 }).join('')+'<small>'+fmt(d.layers.uniad[j].gap_m,2)+' m</small>';
 el.onclick=()=>front(j);
 $('timeline').append(el);
}
front(15);
function pictures(id,rows){
 for(const [key,label] of rows){
  const fig=document.createElement('figure'),pic=new Image();
  pic.alt=label;pic.tabIndex=0;
  pic.onerror=()=>{fig.hidden=true;};
  pic.src='media/diag/'+key+'.png';
  pic.onclick=()=>{const z=$('zoom');z.querySelector('img').src=pic.src;z.querySelector('span').textContent=label;z.showModal();};
  pic.onkeydown=e=>{if(e.key==='Enter')pic.click();};
  const cap=document.createElement('figcaption');cap.textContent=label;
  fig.append(pic,cap);$(id).append(fig);
 }
}
const variants=[['actual','原回合 ReCam'],['detail','细节微扰'],['sham','随机相位'],['nine','Qwen 引导 ReCam']];
pictures('pictures',variants);
pictures('paired',[['44_real','044 实拍 · 正前'],['44_native','044 原生 · 正前'],['84_real','084 实拍 · 右前'],['84_native','084 原生 · 右前']]);
function display(mode){
 for(const b of $('modes').children)press(b,b.dataset.mode===mode);
 $('explain').textContent='raw075 · CPU · '+(mode==='short'?'逐组恢复 raw060、065、070 的同一模型状态。':'各自重置模型后单帧推理。')+'候选框超出 2.5 米时，分数只供定位排查。';
 $('outcome').textContent=mode==='short'?'两个同能量扰动下，VAD 的分数相差 0.0933，SparseDrive 相差 0.0027。九帧 Qwen 引导的 ReCam 提高了两者分数。':'清空历史后 VAD 四组均未通过定位门限。SparseDrive 四组均匹配，不能把历史效应归入画质差异。';
 table('obs',['正前输入','像素 RMS','VAD 分数','误差','匹配','SparseDrive 分数','误差','匹配'],variants.map(([key,title])=>{
   const row=[title,fmt(d.pixels[key].rms,2)];
   for(const k of ['vad','sd']){
     const x=d.cpu[k][mode][key];
     row.push(fmt(x.score,4),fmt(x.error_m,2)+' m',show(x));
   }
   return row;
 }));
}
for(const el of $('modes').children)el.onclick=()=>display(el.dataset.mode);
display('short');
table('qwen',['GPU · raw075','原分数','引导后分数','原误差','引导后误差'],keys.map((k,j)=>{
 const r=d.prior[k][15], q=d.prior_nine[k];
 const [e,s]=j===2?d.fork.actual.mean:[j?r.error_m:r.query_error,j?r.score:r.query_score];
 const [e2,s2]=j===2?d.fork.nine.mean:[q.error_m,q.score];
 return [names[j],fmt(s,4),fmt(s2,4),fmt(e,3)+' m',fmt(e2,3)+' m'];
}));
const modes=[['actual','保留','共用偏移'],['split','保留','当前复位'],['without_bev','断开','共用偏移'],['without_bev_split','断开','两槽复位']];
table('temporal',['历史 BEV','坐标','分数','中心误差','结果'],modes.map(([k,a,b])=>{
 const x=d.cpu.vad.short[k];return [a,b,fmt(x.score,4),fmt(x.error_m,2)+' m',show(x)];
}));
$('shiftNote').textContent='raw060 起步，raw075 仅干预一次。原图重复前向的最大规划坐标差为 '+fmt(d.cpu.vad.restore.max_plan_m,6)+' 米。';
function natural(name){
 const data=d.cpu[name].held;
 for(const b of $('models').children)press(b,b.dataset.model===name);
 const total=[],all=[];
 for(const k of ['a17','a3','a9']){
  const rows=data.filter(x=>x.matches[k]), hits=[];
  for(const arm of ['real','native']){
    const q=rows.filter(r=>r.arm===arm);
    hits.push(q.filter(r=>r.matches[k].hit).length+' / '+q.length);
  }
  total.push([k,rows.filter(x=>x.arm==='real').map(x=>raw(x.raw).slice(-3)).join(' · '),...hits]);
  for(const q of rows){
   const x=q.matches[k];
   all.push([raw(q.raw),k,q.arm==='real'?'实拍':'35K',fmt(x.score),fmt(x.error_m,2),show(x)]);
  }
 }
 $('domainResult').textContent=name==='sd'?'a3 在 raw084、114 从实拍换成 35K 后均跌破 0.30，两次定位误差均小于 1 米。':'VAD 的 8 次目标检查在实拍与原生两组均未匹配，单帧试验无法分辨图源差异。';
 table('log',['车辆','时刻','实拍','原生'],total);
 table('vehicles',['时刻','目标','输入','分数','误差 m','结果'],all);
}
for(const b of $('models').children)b.onclick=()=>natural(b.dataset.model);
natural('sd');
table('ranges',['时刻','原位','1 m','2 m','4 m','6 m','8 m','12 m','15 m'],[60,70,75,85].map(i=>[raw(i),...d.range_projections.filter(r=>r[0]===i).map(([,key,dist,f])=>'<span class="'+(f<.999?'no':'ok')+'">'+(key==='origin'?fmt(dist,2)+' m · ':'')+fmt(f*100,f>=.999?0:1)+'%</span>')]));
