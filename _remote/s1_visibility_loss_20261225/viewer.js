const el=id=>document.getElementById(id);
const prefs={frame:94,cam:1,mode:3,vc:3};
const loaded=new Map(); let seq=0;
function preload(src){
 if(!loaded.has(src)){let image=new Image();image.src='figures/'+src+'.png';loaded.set(src,image.decode().then(()=>image));}
 return loaded.get(src)
}
function draw(id,image,x,y,h,labels){
 const g=el(id);g.replaceChildren();
 labels.forEach((name,i)=>{
  const f=document.createElement('figure'),t=document.createElement('figcaption'),c=document.createElement('canvas');
  t.textContent=name;c.width=480;c.height=h;
  c.getContext('2d').drawImage(image,x*480,y[i]*h,480,h,0,0,480,h);
  f.append(t,c);g.append(f);
 });
}
async function render(){
 const n=++seq;
 if(prefs.frame===134)prefs.cam=1;
 for(const b of document.querySelectorAll('button')){
  b.disabled=b.dataset.item==='cam'&&b.value==='0'&&prefs.frame===134;
  b.setAttribute('aria-pressed',prefs[b.dataset.item]===+b.value);
 }
 const {frame,cam,mode,vc}=prefs;
 const name='road'+String(frame).padStart(3,'0');
 try{
  const [road,teacher]=await Promise.all([preload(name),preload('teacher')]);
  if(n!==seq)return;
  draw('road',road,frame===134?0:cam,[0,mode,mode+1],320,['实拍 · 原车在场','静态路面监督','新增遮挡约束']);
  draw('teacher',teacher,vc,[0,1,2],270,['学生渲染','ViewCrafter 输出','几何和外观筛选']);
  el('err').hidden=true;
 }catch(e){
  el('err').hidden=false;
  document.body.dataset.view='unavailable';return
 }
 document.body.dataset.view=[frame,cam,mode,vc].join('-');
}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{prefs[b.dataset.item]=+b.value;render()});render();
