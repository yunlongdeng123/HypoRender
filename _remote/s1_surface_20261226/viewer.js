const $=id=>document.getElementById(id);
const names=['A','B','C','D','E'],desc=['原路面基线','中位数深度','隔离直接梯度','真实表面覆盖','再加自由空间约束'];
async function plot(){
 const src=$('scene').value, pic=new Image(), key=src.startsWith('road');
 $('columns').innerHTML=(key?['保留 a3','删除 a3','删除后覆盖']:['实拍','原生','三项校色后']).map(x=>'<span>'+x+'</span>').join('');
 $('legend').textContent=key?'红色为原车身核心区内 α < 0.1 的位置，黄色为其中有重复路面回波的位置。原生图未加校色。':'相同几何与物理相机，校色独立拟合。原图均为 480 × 320。';
 $('miss').hidden=true;
 pic.src='figures/'+src+'.png';
 try {await pic.decode()}catch(e){$('miss').hidden=false;return}
 if(src!==$('scene').value)return;
 for(const side of ['ref','test']){
 const i=names.indexOf($(side).value);
 const can=$(side+'Img'),ctx=can.getContext('2d');
 ctx.drawImage(pic,0,i*320,1440,320,0,0,1440,320);
 $(side+'Name').textContent=names[i]+'　'+desc[i];
 }
 $('plate').dataset.loaded=src;$('full').href=pic.src;
}
for(const x of ['ref','test','scene'])$(x).onchange=plot;
plot();
for(const b of document.querySelectorAll('button[data-view]')){
 b.onclick=()=>{for(const x of document.querySelectorAll('button[data-view]')){const show=b===x;x.setAttribute('aria-pressed',show);$(x.dataset.view).hidden=!show;}}
}
