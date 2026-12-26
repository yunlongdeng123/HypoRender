"use strict";
const $=id=>document.getElementById(id);
const state={time:194,direction:0,zoom:1,arm:4,editTime:69,editCam:1};
const labels=["实拍","原底座","仅独立响应","天空＋共用响应","天空＋独立响应","全方向修正"];
const colors=['#92bbfa','#edb56f','#59e1b2'];
const fmt=x=>x.toFixed(2);
function buttons(id,items,update){
 const group=$(id);
 for(const [v,name] of items){
  const b=document.createElement("button");b.type="button";b.value=v;b.dataset.item=id;b.textContent=name;
  b.setAttribute("aria-pressed",String(v===state[id]));
  b.onclick=()=>{state[id]=v;for(const q of group.children)q.setAttribute("aria-pressed",String(q===b));update();};group.appendChild(b);
 }
}
let generation=0,edits=0;
const cache={};
function fetchImage(filename){
 if(!cache[filename])cache[filename]=new Promise(resolve=>{
  const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>{$('missing').hidden=false;resolve(null)};
  img.src="figures/"+filename+".png";
 });
 return cache[filename];
}
function tile(id,img,x,y,w,h,border){
 const node=$(id);node.width=w*2;node.height=h*2;
 const ctx=node.getContext("2d");if(!img)return;
 ctx.drawImage(img,x,y,w,h,0,0,w*2,h*2);
 if(border!==undefined){
  ctx.beginPath();ctx.strokeStyle='#ffdf84';ctx.lineWidth=2;ctx.setLineDash([8,7]);
  ctx.moveTo(2*border,0);ctx.lineTo(2*border,h*2);ctx.stroke();
 }
}
function plot(target,sets,axis,xlabel,marker){
 let svg='<svg viewBox="0 0 490 178" role="img" aria-label="'+xlabel+'">';
 const flat=sets.flatMap(d=>d.y);
 const low=Math.floor(Math.min(...flat)/5)*5,high=Math.ceil(Math.max(...flat)/5)*5+1;
 const xx=v=>39+435*(v-axis[0])/(axis.at(-1)-axis[0]);
 const yy=v=>145-130*(v-low)/(high-low);
 const str=(x,y,s,anchor='middle')=>'<text fill="#93a5bb" font-size="12" x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+s+'</text>';
 for(let i=0;i<4;i++){
   const v=Math.round(low+(high-low)*i/3),y=yy(v);
   svg+='<path d="M39 '+y+'H474" stroke="#2b3748"/>'+str(33,y+4,v,'end');
 }
 const ticks=target==='history'?[4,49,99,149,194]:[-26,-13,0,13,26];
 for(const v of ticks)svg+=str(xx(v),165,v);
 svg+='<path d="M'+xx(marker)+' 13 V145" stroke="#99a9bd" stroke-dasharray="3 4"/>';
 for(const {y,k} of sets){
  const pts=y.map((v,j)=>xx(axis[j]).toFixed(2)+','+yy(v).toFixed(2)).join(' ');
  svg+='<polyline fill="none" stroke="'+colors[k]+'" stroke-width="2.25" stroke-linecap="round" stroke-linejoin="round" points="'+pts+'"/>';
  if(target==='history'){
   const i=axis.indexOf(marker);
   svg+='<circle fill="'+colors[k]+'" cx="'+xx(marker)+'" cy="'+yy(y[i])+'" r="3.4"/>';
  }
 }
 $(target).innerHTML=svg+'</svg>';
}
async function draw(){
 const n=++generation,{time,direction,zoom,arm}=state;
 const d=evidence.profiles[direction?'F_to_R':'R_to_F'],sample=d.rows.find(q=>q.raw===time);
 $('newtitle').textContent=labels[arm];$('legend').textContent=labels[arm];
 $('before').textContent='接缝 '+fmt(sample.abs[1]);
 plot('graph',[0,1,arm].map((j,k)=>({y:sample.profile[j],k})),Array.from({length:53},(_,i)=>i-26),'天空亮度',0);
 const info=evidenceMetrics(),t=info[direction?'F_to_R_sky':'R_to_F_sky'];
 plot('history',[{k:1,y:d.time.map(a=>a[1])},{k:2,y:t}],d.time.map(a=>a[0]),'各时刻的绝对接缝',time);
 $('after').textContent='接缝 '+fmt(t[d.time.findIndex(a=>a[0]===time)]);
 $('note').textContent='剖面从共视区指向独享区，0 为标定边界。当前帧 raw'+String(time).padStart(3,'0')+'，原生 480 × 320。';
 const img=await fetchImage('seam_'+String(time).padStart(3,'0'));
 if(n!==generation)return;
 const offset=direction&&zoom?312:0;
 for(const [i,k] of [0,1,arm].entries()){
   const marker=$('edge').checked?(direction?436.04:42.44)-offset:undefined;
   tile('frame'+i,img,k*480+offset,direction*320,zoom?168:480,zoom?164:320,marker);
 }
 document.body.dataset.view=[time,direction,zoom,arm].join('-');
}
function evidenceMetrics(){return evidence.curves[evidence.names[state.arm]];}
async function drawEdit(){
 const n=++edits,{editTime,editCam}=state;
 const i=[69,79,84,94].indexOf(editTime),img=await fetchImage('a3_'+Math.floor(i/2));
 if(n!==edits)return;
 ['keep','delete','pkeep','pdelete'].forEach((name,j)=>tile(name,img,j*480,(2*(i%2)+editCam)*320,480,320));
 document.body.dataset.edit=[editTime,editCam].join('-');
}
const tableNames={road:'5K 原底座',affine:'只加独立响应',env:'只重拟合全方向环境',forward:'全方向环境 ＋ 独立响应',gradient:'全方向环境 ＋ 独立响应 ＋ 天空差分',sky_only:'限天空 ＋ 差分，无响应',tied:'限天空 ＋ 差分，共用响应',no_diff:'限天空 ＋ 独立响应，无差分',supported:'限天空 ＋ 差分，独立响应'};
for(const r of evidence.methods){
 const tr=document.createElement('tr');
 if(r.name==='supported')tr.className='focus';
 tr.innerHTML='<th>'+tableNames[r.name]+'</th>'+[r.visual.psnr,r.strip.R_to_F_sky,r.strip.F_to_R_sky,r.strip.R_to_F_road,r.residual.static_FR,r.residual.vehicle_FR].map(x=>'<td>'+fmt(x)+'</td>').join('');
 $('ablation').appendChild(tr);
}
const frames=a=>a.map(i=>[i,'raw'+String(i).padStart(3,'0')]);
buttons('time',frames([4,69,94,194]),draw);
buttons('direction',[[0,'右前画面'],[1,'正前画面']],draw);
buttons('zoom',[[1,'接缝局部'],[0,'完整画面']],draw);
buttons('arm',[2,3,4,5].map(i=>[i,labels[i]]),draw);
buttons('editTime',frames([69,79,84,94]),drawEdit);
buttons('editCam',[[0,'正前'],[1,'右前']],drawEdit);
$('edge').onchange=draw;draw();drawEdit();
let depthVersion=0;state.depTime=94;
async function drawDepth(){
 const n=++depthVersion,i=[69,94,194].indexOf(state.depTime),img=await fetchImage('support');
 if(n!==depthVersion)return;
 ['baseDel','trialDel','baseA','trialA'].forEach((id,j)=>tile(id,img,480*j,320*i,480,320));
 document.body.dataset.depth=String(state.depTime);
}
buttons('depTime',frames([69,94,194]),drawDepth);drawDepth();
