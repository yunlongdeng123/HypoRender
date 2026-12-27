const el=id=>document.getElementById(id);
const can=el("view"),ctx=can.getContext("2d"),sel=el("sample");
let pic=null,zoom=null,raw=false,current="";
const clamp=(x,l,h)=>Math.max(l,Math.min(x,h));
function render(){
 if(!pic)return;
 const w=raw?960:480,h=raw?640:320;
 can.width=3*w;can.height=raw?h:h*2;
 ctx.imageSmoothingEnabled=false;
 const sw=zoom?w/3:w,sh=zoom?h/3:h;
 const x=zoom?clamp(Math.floor(zoom[0]-sw/2),0,w-sw):0;
 const y=zoom?clamp(Math.floor(zoom[1]-sh/2),0,h-sh):0;
 for(let a=0;a<(raw?1:2);a++)
   for(let j=0;j<3;j++)ctx.drawImage(pic,w*j+x,(raw?0:(a+2)*h)+y,sw,sh,j*w,a*h,w,h);
 can.style.cursor=zoom?'zoom-out':'zoom-in';
 can.dataset.loaded=current;can.dataset.zoom=zoom?'3':'1';
 el("zoom").textContent=zoom?"恢复全图":"放大 3 倍";
}
async function load(){
 const k=sel.value,s=new Image();
 el('missing').hidden=true;el('full').removeAttribute('href');delete can.dataset.loaded;pic=null;can.hidden=true;el('zoom').disabled=true;
 const isHigh=k.startsWith("native"),front=k.startsWith("front");
 el('cols').innerHTML=(isHigh?["实拍","D15 · 480 训练","H15 · 960 训练"]:["保留 a3","删除 a3",front?"路面深度":"背景覆盖"]).map(x=>"<span>"+x+"</span>").join("");
 el('note').textContent=isHigh?"两组均按物理相机渲染至 960 × 640，并应用冻结校色。点击任意位置同步放大。":"上排 D15，下排 H15。480 × 320 原始渲染。"+(front?"绿色达标，红色偏近，蓝色偏远，黄色覆盖不足。":"红色为删除后 α 低于 0.1 的车身核心像素，黄色标出其中有重复回波的位置。");
 s.src='figures/H15/'+k+'.png';
 try{await s.decode()}catch(e){if(k===sel.value)el("missing").hidden=false;return}
 if(k!==sel.value)return;
 pic=s;current=k;zoom=null;raw=isHigh;can.hidden=false;el("full").href=s.getAttribute('src');el('zoom').disabled=false;render()
}
sel.onchange=load;
can.onclick=e=>{
 const b=can.getBoundingClientRect();
 zoom=zoom?null:[(e.clientX-b.left)*can.width/b.width%(can.width/3),(e.clientY-b.top)*can.height/b.height%(raw?640:320)];render()
};
el('zoom').onclick=()=>{zoom=zoom?null:(raw?[480,310]:current.startsWith('road')?[176,226]:[424,220]);render()};
for(const a of document.querySelectorAll('[data-frame]'))a.onclick=()=>{sel.value=a.dataset.frame;load()};
load();

