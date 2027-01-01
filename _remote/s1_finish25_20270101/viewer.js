const gallery=@@gallery@@, cases=['深色轿车','黑色轿车','车辆 a10','白色工程车'],ops=['删除','向左横移','向右横移'];
const el=id=>document.getElementById(id);
let selected=3, op=0, version=0;
function group(id,labels,choose){
  labels.forEach((s,j)=>{let b=document.createElement('button');b.textContent=s;b.onclick=()=>{choose(j);paint()};el(id).appendChild(b)})
}
group('cases',gallery.map((r,i)=>cases[i]+' · '+r.raw),i=>selected=i);
group('ops',ops,i=>op=i);
function load(src){return new Promise((ok,err)=>{let i=new Image();i.onload=()=>ok(i);i.onerror=err;i.src='cards/'+src})}
async function paint(){
  const n=++version,r=gallery[selected],filename=r.actor+'_'+r.raw;
  [...el('cases').children].forEach((b,j)=>b.setAttribute('aria-pressed',String(j===selected)));
  [...el('ops').children].forEach((b,j)=>b.setAttribute('aria-pressed',String(j===op)));
  try{
    const [sheet,mask]=await Promise.all([load(filename+'.png'),load(filename+'_mask.png')]);
    if(n!==version)return;
    const w=sheet.width/4,h=sheet.height,blank=el('blank').checked;
    for(const id of ['original','render','inputView']){
      const c=el(id);c.width=w;c.height=h;
      const ctx=c.getContext('2d');ctx.imageSmoothingEnabled=false;
      ctx.drawImage(sheet,(id==='original'?0:op+1)*w,0,w,h,0,0,w,h);
      if(id==='inputView'){
        if(blank)ctx.filter='brightness(0)';else ctx.globalAlpha=.72;
        ctx.drawImage(mask,op*w/2,0,w/2,h/2,0,0,w,h)
      }
    }
    if(el('match')){
      const full=await load('match_'+filename+'.png');
      if(n!==version)return;
      if(full.width!==sheet.width||full.height!==sheet.height)throw Error('Crop dimensions');
      [...el('match').querySelectorAll('canvas')].forEach((c,i)=>{
        c.width=w;c.height=h;
        c.getContext('2d').drawImage(full,w*i,0,w,h,0,0,w,h)
      })
    }
    el('editLabel').textContent=ops[op]+(op?' 0.75 米':'')+'后';
    el('conditionLabel').textContent=blank?'留空条件 · 黑色为无效值':'待修掩膜 · 青色覆盖';
    const cam={CAM_FRONT:'正前',CAM_FRONT_LEFT:'左前',CAM_FRONT_RIGHT:'右前'};
    el('caseStat').textContent=cam[r.camera]+' · 第 '+r.raw+' 帧 · '+r.actor+'　整幅画面待修 '+r.selected[op].toLocaleString()+' 个几何网格';
    el('gallery').dataset.ready=String(n)
  }catch(error){if(n===version){el('gallery').hidden=true;el('fallback').hidden=false}}
}
el('blank').onchange=paint;paint()
