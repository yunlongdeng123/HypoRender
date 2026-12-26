const el=id=>document.getElementById(id);
const prefs={frame:69,cam:1,mode:4,angle:3};
const rows=[[29,1,1,0.5743939,3.4279896],[34,1,4,0.5284849,2.7290845],[39,1,5,0.8091669,1.7745873],[44,1,11,1.016685,1.396746],[49,1,38,0.5590259,0.8029797],[54,1,64,0.8732206,1.2189585],[59,1,93,1.0039919,0.921334],[64,1,130,1.4682622,0.9409322],[74,1,104,2.1792692,0.504209],[74,3,159,1.3126588,0.4875593],[89,1,224,0.6763543,0.2881984],[89,3,696,0.9718275,0.2905162],[99,1,119,0.2348644,0.0806206],[99,3,1122,0.6581082,0.1308065],[104,1,49,0.1340242,0.0636461],[104,3,1257,0.6152176,0.1541447],[109,1,40,0.1025436,0.0647342],[109,3,1074,0.704609,0.3393758],[114,1,27,0.1356825,0.0742591],[114,3,1147,0.6751783,0.2480011],[124,3,1634,0.4706301,0.0762358],[129,3,1690,0.4672917,0.0887306],[139,3,1753,0.4713058,0.0281018],[144,3,1677,0.5393048,0.0817637],[149,3,1701,0.5003174,0.0443513],[159,3,1668,0.5375183,0.0846955],[164,3,1633,0.5590322,0.1014128],[169,3,1625,0.5641094,0.099354],[179,3,1638,0.5523092,0.098393],[184,3,1638,0.5531474,0.0982812],[189,3,1646,0.5781809,0.1237525]];
const loaded=new Map();let seq=0;
function plot(){
 const points=rows.filter(d=>d[1]===prefs.angle), data=points.map(d=>d.slice(3)).flat();
 const w=904,h=224,top=16,bot=h-34,scale=prefs.angle===3?1.5:4;
 const x=i=>60+i*(w-94)/(points.length-1),y=v=>bot-(bot-top)*v/scale;
 const color=['#f6b47e','#62dfcb'];
 let svg='<svg role="img" aria-label="路面深度目标误差，逐时刻配对比较" class="plot" viewBox="0 0 '+w+' '+h+'">';
 for(let j=0;j<=4;j++){
  const v=scale*j/4;
  svg+='<text class="ylab" text-anchor="end" x="42" y="'+(y(v)+4)+'">'+v.toFixed(2)+'</text><line x1="52" x2="884" y1="'+y(v)+'" y2="'+y(v)+'" stroke="#2c3f51"/>';
 }
 for(let j=0;j<2;j++)svg+='<polyline fill="none" stroke="'+color[j]+'" stroke-width="2" points="'+points.map((d,i)=>x(i)+','+y(d[j+3])).join(' ')+'"/>';
 points.forEach((d,i)=>{
  svg+='<text text-anchor="middle" x="'+x(i)+'" y="214">'+String(d[0]).padStart(3,'0')+'</text>';
  for(let j=0;j<2;j++)svg+='<circle cx="'+x(i)+'" cy="'+y(d[3+j])+'" r="4" fill="'+color[j]+'"/>';
  svg+='<rect tabindex="0" data-r="'+i+'" x="'+(x(i)-24)+'" y="3" width="48" height="209" fill="transparent"/>';
 });
 el('plot').innerHTML=svg+'</svg>';
 const annotate=i=>{el('plot').querySelectorAll('rect').forEach(r=>r.setAttribute('fill',+r.dataset.r===i?'#76d8cb20':'transparent')); const d=points[i];el('pt').textContent='raw'+String(d[0]).padStart(3,'0')+'　'+d[2].toLocaleString()+' 个共同点　'+d[3].toFixed(3)+' → '+d[4].toFixed(3)+' 米';};
 el('plot').querySelectorAll('rect').forEach(r=>{r.onpointerenter=r.onfocus=r.onclick=()=>annotate(+r.dataset.r)});
 annotate(0);
}
function preload(src){
 if(!loaded.has(src)){const image=new Image();image.src='figures/'+src+'.png';loaded.set(src,image.decode().then(()=>image));}
 return loaded.get(src)
}
function draw(image,x,y,labels){
 const g=el('road');g.replaceChildren();
 labels.forEach((name,i)=>{
  const f=document.createElement('figure'),t=document.createElement('figcaption'),c=document.createElement('canvas');
  t.textContent=name;c.width=480;c.height=320;c.tabIndex=0;c.setAttribute('role','button');c.setAttribute('aria-label','放大'+name);
  c.getContext('2d').drawImage(image,x*480,y[i]*320,480,320,0,0,480,320);
  c.onclick=()=>{el('large').getContext('2d').drawImage(c,0,0);el('title').textContent=name+' · raw'+String(prefs.frame).padStart(3,'0');el('zoom').showModal()};
  c.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();c.click()}};
  f.append(t,c);g.append(f);
 });
}
function buttons(){
 for(const b of document.querySelectorAll('button[data-item]')){
  b.disabled=b.dataset.item==='cam'&&b.value==='0'&&prefs.frame>94;
  b.setAttribute('aria-pressed',prefs[b.dataset.item]===+b.value);
 }
}
async function render(){
 const n=++seq;if(prefs.frame>94)prefs.cam=1;
 buttons();const {frame,cam,mode}=prefs;
 const name='a3_'+String(frame).padStart(3,'0');
 const choices={1:[[0,1,2],['实拍 · a3 在场','物理 FOV ＋ 路面 RGB','仅分裂 a3']],4:[[6,4,5],['实测路面射线','基线 · 车身贡献','分裂 · 车身贡献']],3:[[3,6,7],['分裂前后 RGB 绝对差 ×8','实测路面射线','删除 a3 · 两组相同']]};
 const texts={69:'共视覆盖 84 → 73，丢失的 11 个点都在这一帧。',79:'共视覆盖保持 458，双路深度合格 267 → 263。',84:'共视覆盖保持 324，双路深度合格 152 → 149。',94:'共视覆盖保持 99，双路深度合格 23 → 24。',134:'右前晚段，车顶上缘还有车身贡献。',194:'右前晚段，检查车身边缘和删除后的静态层。'};
 try{
  const image=await preload(name);
  if(n!==seq)return;
  draw(image,frame>94?0:cam,...choices[mode]);
  el('frameInfo').textContent=texts[frame];el('err').hidden=true;
 }catch(e){if(n!==seq)return;el('road').replaceChildren();el('err').hidden=false;document.body.dataset.view='unavailable';return}
 document.body.dataset.view=[frame,cam,mode].join('-');
}
document.querySelectorAll('button[data-item]').forEach(b=>b.onclick=()=>{prefs[b.dataset.item]=+b.value;if(b.dataset.item==='angle'){plot();buttons()}else render()});
plot();render();
