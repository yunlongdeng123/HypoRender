const $=id=>document.getElementById(id);
const names=['A','D','10k','15k'],desc=['A · 5K　原路面','D · 5K　表面覆盖','D · 10K','D · 15K'];
async function plot(){
 const src=$('scene').value, pic=new Image(), front=src.startsWith('front'),key=front||src.startsWith('road');
 $('columns').innerHTML=(key?['保留 a3','删除 a3',front?'路面深度误差':'删除后覆盖']:['实拍','原生','三项校色后']).map(x=>'<span>'+x+'</span>').join('');
 $('legend').textContent=front?'仅标出有跨时刻路面支持的车身核心区域。绿色达标，红色偏近，蓝色偏远，黄色覆盖不足。点击四组原图可放大查看。':key?'红色为原车身核心区内 α < 0.1 的位置，黄色为其中有重复路面回波的位置。原生图未加校色。':'相同几何与物理相机，校色独立拟合。原图均为 480 × 320。';
 $('miss').hidden=true;
 pic.src='figures/'+src+'.png';
 try {await pic.decode()}catch(e){$('miss').hidden=false;return}
 if(src!==$('scene').value)return;
 for(const side of ['ref','test']){
 const i=names.indexOf($(side).value);
 const can=$(side+'Img'),ctx=can.getContext('2d');
 ctx.drawImage(pic,0,i*320,1440,320,0,0,1440,320);
 $(side+'Name').textContent=desc[i];
 }
 $('plate').dataset.loaded=src;$('full').href=pic.src;
}
for(const x of ['ref','test','scene'])$(x).onchange=plot;
plot();
for(const b of document.querySelectorAll('button[data-view]')){
 b.onclick=()=>{for(const x of document.querySelectorAll('button[data-view]')){const show=b===x;x.setAttribute('aria-pressed',show);$(x.dataset.view).hidden=!show;}}
}
