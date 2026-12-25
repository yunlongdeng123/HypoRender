let extra=null;let raw=94,cam=2,mode=0,img=null,seq=0;
const labels=['实拍','原始 5K','只关 a3 阴影','删除 a3','原始可见权重','激光支持点','静态层','a3 的可见颜色贡献','尺度上限 10 cm','限制后可见权重'];
const modeRows=[[0,1,8,3],[4,9,5,0],[1,2,3,6],[0,7,6,5]];
const panels=Array.from(document.querySelectorAll('figure'));
function draw(){
 if(!img)return;
 const col=raw===134?0:cam;
 panels.forEach((panel,j)=>{
   const r=modeRows[mode][j];
   panel.querySelector('figcaption').textContent=labels[r];
   panel.querySelector('canvas').getContext('2d').drawImage(r>=8?extra:img,480*col,320*(r%8),480,320,0,0,480,320)
 });
 document.querySelector('#info').textContent='raw'+String(raw).padStart(3,'0')+'  ·  '+['左前','正前','右前'][cam]+'  ·  '+notes[raw][cam];
 document.body.dataset.view=[raw,cam,mode].join('-');
}
function sync(load){
 document.querySelectorAll('button').forEach(b=>{
   const id=b.parentElement.id, v=Number(b.value), chosen={time:raw,view:cam,layer:mode}[id]===v;
   b.disabled=id==='view'&&raw===134&&v!==2;
   b.classList.toggle('active',chosen);b.setAttribute('aria-pressed',chosen)
 });
 if(!load){draw();return}
 const s=++seq, curr=new Image(), cap=new Image(); img=null;document.body.dataset.view='loading';
 let loaded=0;cap.onload=curr.onload=()=>{if(s===seq&&++loaded===2){img=curr;extra=cap;draw()}};
 cap.onerror=curr.onerror=()=>{if(s===seq){document.querySelector('#info').textContent='请在本地工作区中打开图像对照。';document.body.dataset.view='missing'}};
 cap.src='figures/cap'+String(raw).padStart(3,'0')+'.png';curr.src='figures/raw'+String(raw).padStart(3,'0')+'.png';
}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{
 const id=b.parentElement.id,v=Number(b.value);
 if(id==='time'){raw=v;if(raw===134)cam=2}
 if(id==='view')cam=v;
 if(id==='layer')mode=v;
 sync(id==='time');
});
sync(true);
