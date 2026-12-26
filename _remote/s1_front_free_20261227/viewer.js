const $=id=>document.getElementById(id);
const names=['A','D','10k','F10'],desc=['A · 5K　原路面','D · 5K　表面覆盖','D · 10K　原组','F · 10K　正前遮挡约束'];
let centre=null;
const clamp=(t,l,h)=>Math.max(l,Math.min(h,t));
async function plot(){
 const src=$('scene').value, pic=new Image(), front=src.startsWith('front'),key=front||src.startsWith('road');
 $('columns').innerHTML=(key?['保留 a3','删除 a3',front?'路面深度误差':'删除后覆盖']:['实拍','原生','三项校色后']).map(x=>'<span>'+x+'</span>').join('');
 $('legend').textContent=front?'仅标出有跨时刻路面支持的车身核心区域。绿色达标，红色偏近，蓝色偏远，黄色覆盖不足。点击四组原图可放大查看。':key?'红色为原车身核心区内 α < 0.1 的位置，黄色为其中有重复路面回波的位置。原生图未加校色。':'相同几何与物理相机，校色独立拟合。原图均为 480 × 320。';
 $('miss').hidden=true;
 pic.src='figures/F10/'+src+'.png';
 try {await pic.decode()}catch(e){$('miss').hidden=false;return}
 if(src!==$('scene').value)return;
 for(const side of ['ref','test']){
 const i=names.indexOf($(side).value);
 const can=$(side+'Img'),ctx=can.getContext('2d');
 ctx.imageSmoothingEnabled=false;
 if(centre) {
    const x=clamp(centre.x-80,0,320),y=clamp(centre.y-53,0,214);
    for(let c=0;c<3;c++)ctx.drawImage(pic,x+c*480,i*320+y,160,106,c*480,0,480,320);
 } else ctx.drawImage(pic,0,i*320,1440,320,0,0,1440,320);
 can.style.cursor=centre?'zoom-out':'zoom-in';
 $(side+'Name').textContent=desc[i];
 }
 $('magnify').textContent=centre?'恢复全图':'局部放大 3×';$('plate').dataset.loaded=src;$('full').href=pic.src;
}
for(const x of ['ref','test'])$(x).onchange=plot;
$('scene').onchange=()=>{centre=null;plot()};
for(const id of ['refImg','testImg']){
 $(id).onclick=e=>{
  const box=e.currentTarget.getBoundingClientRect();
  centre=centre?null:{x:Math.floor((e.clientX-box.left)*1440/box.width)%480,y:Math.floor((e.clientY-box.top)*320/box.height)};
  plot();
 };
}
$('magnify').onclick=()=>{centre=centre?null:($('scene').value.startsWith('front')?{x:429,y:231}:{x:214,y:210});plot()};
plot();
for(const b of document.querySelectorAll('button[data-view]')){
 b.onclick=()=>{for(const x of document.querySelectorAll('button[data-view]')){const show=b===x;x.setAttribute('aria-pressed',show);$(x.dataset.view).hidden=!show;}}
}
$('lateView').onclick=()=>{$('scene').value='road194';$('ref').value='10k';$('test').value='F10';centre=null;plot()};

