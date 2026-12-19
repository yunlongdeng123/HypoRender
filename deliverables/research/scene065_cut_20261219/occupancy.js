(()=>{
'use strict';
const el=id=>document.getElementById(id),vid=el('occVideo'),select=el('occCase');
let tick=95,loaded='';
const time=t=>'raw'+String(t).padStart(3,'0');
function map(c,row,j){
 const g=c.getContext('2d'),frame=row.frames[j],x=a=>240+25*a,y=b=>568-25*b;
 g.clearRect(0,0,c.width,c.height);g.font='19px system-ui';g.textBaseline='middle';
 g.fillStyle='#0c1927';g.fillRect(40,68,400,575);
 for(let m=-6;m<=6;m+=2){g.fillStyle='#1d3041';g.fillRect(x(m),68,1.3,575)}
 for(let m=0;m<=20;m+=5){g.fillStyle='#283e52';g.fillRect(40,y(m),400,1.5);g.fillStyle='#96aec7';g.fillText(m+'',7,y(m))}
 g.fillText('前方 / m',15,31);
 g.fillStyle='#5adac3';
 for(let [a,b] of frame.cells)g.fillRect(x(a)-5.8,y(b)-5.8,11.6,11.6);
 const path=pts=>{g.beginPath();pts.forEach(([a,b],i)=>i?g.lineTo(x(a),y(b)):g.moveTo(x(a),y(b)))};
 path(row.ego);g.closePath();g.fillStyle='#4075ac95';g.fill();g.lineWidth=3;g.strokeStyle='#94bdec';g.stroke();
 path(frame.a17);g.closePath();g.lineWidth=4;g.strokeStyle='#ffba68';g.stroke();
 g.font='bold 21px system-ui';g.fillStyle='#ffba68';g.fillText('a17',x(frame.a17[0][0])-50,y(frame.a17[0][1])+24);
 g.fillStyle='#95c8fb';g.fillText('自车',x(row.ego[1][0])+11,y(0));
 for(const [pts,color,radius] of [[row.before,'#da9cfe',6],[row.after,'#ffffff',3.8]]){
  path([[0,0],...pts]);g.strokeStyle=color;g.lineWidth=2;g.stroke();
  pts.forEach(([a,b])=>{g.beginPath();g.arc(x(a),y(b),radius,0,Math.PI*2);g.lineWidth=2;g.stroke();if(radius<5){g.fillStyle=color;g.fill()}})
 }
}
function seek(){
 const q=window.STUDY.groups[select.value].cases.L1.ticks;
 if(vid.readyState>=1)vid.currentTime=(q.indexOf(tick)+.15)/(q[1]===1?10:2)
}
function show(n){
 tick=n;
 const key=select.value,rows=window.GRIDS[key],row=rows[n],fr=row.frames;
 if(loaded!==key){loaded=key;vid.onloadedmetadata=seek;vid.src='media/'+key+'_L1.mp4'}else seek();
 el('occNow').textContent=time(n);
 el('occKeys').replaceChildren();
 for(let i=60;i<=95;i+=5){
  const b=document.createElement('button'),f=rows[i].frames[0];
  b.classList.toggle('on',i===n);b.onclick=()=>show(i);
  b.innerHTML=time(i)+'<small class="'+(f.hit?'teal':'hit')+'">'+f.hit+' / '+f.total+'</small>';el('occKeys').append(b)
 }
 for(let i=0;i<2;i++){
  let box=el('occHit'+i);box.textContent=fr[i].hit+' / '+fr[i].total;box.className=fr[i].hit?'teal':'hit';map(el('occ'+i),row,i)
 }
 const tr=(a,b)=>'<tr><td>'+a+'</td>'+b.map(t=>'<td>'+t+'</td>').join('')+'</tr>';
 el('occPlan').innerHTML=tr('预测时间',[.5,1,1.5,2,2.5,3].map((v,i)=>v+' s'+(i<3?' · 控制':'')))+tr('邻近占据格',row.kept)+tr('修正距离 / mm',row.shift_m.map(x=>(x*1000).toFixed(2)));
 el('occExplain').textContent=(row.solved?'优化器调整了轨迹。':'规划点 5 米内没有预测占据，直接沿用原轨迹。')+
   (fr[0].hit?'当前 a17 框内有占据。':'当前 a17 框内没有预测占据。')+
   (key==='diff115'&&n===95?'全场有 437 格被判为占据。第一点附近的 15 格都在 a17 的未来车框外。':'')
}
for(const b of el('qbuttons').children)b.onclick=()=>{
 for(const c of el('qbuttons').children)c.classList.toggle('on',c===b);
 el('qlink').href=el('qsheet').src='media/fullq_'+b.dataset.case+'.jpg'
};
select.onchange=()=>show(tick);window.openOcc=show;
document.addEventListener('keydown',e=>{if(!el('occupancy').hidden&&e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();show(Math.max(60,Math.min(95,tick+(e.key==='ArrowLeft'?-5:5))))}})
})();
