#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Offline four-panel mask comparison. Only writes review/masks.html.

taskset -c 0 ./viewer.py --check
taskset -c 0 ./viewer.py --write
taskset -c 0 ./viewer.py --verify
"""
import argparse,hashlib,json,os,re,shutil,subprocess,sys,tempfile
from pathlib import Path
if not __debug__:
    raise RuntimeError('Assertions required')
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
if os.nice(0)<19:
    os.nice(19-os.nice(0))
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
sys.dont_write_bytecode=True
from PIL import Image
import numpy as np,cv2
cv2.setNumThreads(1)
SRC=Path(__file__).resolve()
HERE=SRC.parent
W=Path('/root/autodl-tmp/_wsjob')
M=W/HERE.name
OUT=M/'review'
DEST=OUT/'masks.html'
RGB=W/'s1_d_hires_20261227/rgb'
COORD=W/'s1_h35_20261227/coord'
PINS={
    M/'examples.json':'6b4bae1c3e0e68cc39ebbff3b42017f3357e306bc68491de2267773ea931e72b',
    HERE/'examples.py':'c4df20c6d1b5f5aedab6e85f3c72ee83abb3a0f2a452607569c5f074910a33fb',
    M/'fusion/manifest.json':'f199aa990fe9519cb4309b93710ce9c84860d6ebdd7a20e50b1328378a9ef436',
    M/'sides/manifest.json':'90076c23c38e205bb91894f1e76bb81a801a29411c70cb52462534c49ddfdccb',
    M/'laser/index.json':'26d91761f21d49018362b7451190b7daf3dc5b39db76ec8dac8d17705a587916',
    COORD/'scene/views.json':'e5a2d1a900294e6e388faab5b7374a7aadd95b9e91706945a0c7e443617fb38b',
    COORD/'D/runtime/config_C.json':'d3c5a3399a306599a0786ff35ed9ccfa81da50a2abd4fb02996b0d931dc73578',
    RGB/'manifest.json':'4f38d8ff46a098a46573d4a2b3bf3a991cb03bae562c3531863420c4fe8b096b'}
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
COLORS={1:'#c2d569',2:'#ff6d77',3:'#29dfb4',7:'#ff9d42',9:'#70a9ff',10:'#ffd54a',11:'#f487be',
        12:'#ff7097',13:'#b49aff',17:'#c48ed9',18:'#e87b5d',19:'#ffd556',20:'#32e2cf',22:'#ee89e0',
        23:'#ff785c',25:'#38cafb'}
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def packed(v):return json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
def verify():
    assert all(sha(p)==h for p,h in PINS.items())
    examples=read(M/'examples.json')
    actors=read(COORD/'D/runtime/config_C.json')['dynamic_actor_ids']
    assert set(COLORS)=={a-1 for a in actors}
    refs={(v['raw'],v['camera']):v for v in read(COORD/'scene/views.json')}
    fusion=read(M/'fusion/manifest.json')
    sides=read(M/'sides/manifest.json')
    laser=read(M/'laser/index.json')
    rgbs=read(RGB/'manifest.json')
    assert fusion['status']=='CANDIDATE_ONLY' and sides['status']=='CPU_CANDIDATE_ONLY'
    assert sides['parent']==PINS[M/'fusion/manifest.json'] and fusion['laser']==PINS[M/'laser/index.json']
    assert len(examples)==len({v['image'] for v in examples})==10
    checks=[]
    for v in examples:
        i,k=v['raw'],v['cam']
        cam=CAMS[k]
        ref=refs[i,cam]
        x,y,r,b=v['xy']
        w,h=r-x,b-y
        assert 0<=x<r<=480 and 0<=y<b<=320 and w*7==h*8
        assert v['image']==f'cases/{i:03}_{k}.webp'
        p=OUT/v['image']
        assert p.resolve()==p and sha(p)==v['sha']
        path=('holdout' if i%5==4 else 'train')+f'/physical/{i:03}_{cam}.u8'
        assert sha(RGB/path)==rgbs[path]
        gt=np.fromfile(RGB/path,dtype='B').reshape(640,960,3)
        with Image.open(p) as im:
            assert im.format=='WEBP' and im.size==(2*w,2*h) and im.mode=='RGB'
            assert np.array_equal(gt[2*y:2*b,2*x:2*r],np.asarray(im))
        for name in ('semantic','instance','valid'):
            assert sha(ref[name])==ref['input_sha256'][name]
        inst=cv2.imread(ref['instance'],-1)
        sem=np.load(ref['semantic'],allow_pickle=False)
        valid=cv2.imread(ref['valid'],0)>0
        ev=np.where(valid&np.isin(inst,actors)&(sem>=13)&(sem<=18),inst,0)
        def asset(folder,idx,stem):
            file=M/folder/(stem+'.npz')
            assert sha(file)==idx['files'][file.name]
            return np.load(file,allow_pickle=False)
        with asset('fusion',fusion,f'{i:03}_{cam}') as q:train,fused=q['rectified'],q['fusion']
        with asset('sides',sides,f'{i:03}_{cam}') as q:side=q['sides']
        if k==0:
            assert np.array_equal(train,side)
        with asset('laser',laser,f'{i:03}_{k}') as q:
            X,Y,A=[q[z].astype(int) for z in ('ev_x','ev_y','ev_track')]
        ok=(X>=x)&(X<r)&(Y>=y)&(Y<b)&np.isin(A,actors)
        coords=(Y[ok]-y)*w+X[ok]-x
        a=A[ok]-1
        assert len(set(coords))==len(coords)
        assert np.column_stack([coords,a]).ravel().tolist()==v['returns']
        primary=int(re.match(r'^a(\d+)',v['name'])[1])
        assert primary in v['ids'] and set(a)<=set(v['ids'])<=set(COLORS)
        assert len({COLORS[t] for t in v['ids']})==len(v['ids'])
        assert len(v['layers'])==4
        check=dict(primary=primary,points=len(a),layers=[])
        for runs,mask in zip(v['layers'],(ev,train,fused,side)):
            flat=mask[y:b,x:r].ravel()
            flat=np.where(np.isin(flat,actors),flat,0)
            reconstructed=np.zeros(w*h,'B')
            last=0
            for j,n,t in np.asarray(runs).reshape(-1,3):
                assert last<=j<j+n<=w*h and t in v['ids']
                reconstructed[j:j+n]=t+1
                last=j+n
            assert np.array_equal(flat,reconstructed)
            check['layers'].append([[int((flat==t+1).sum()),int((a==t).sum()),
                int((flat[coords[a==t]]==t+1).sum())] for t in v['ids']])
        checks.append(check)
    return examples,checks

PAGE=r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark"><meta name="generator" content="viewer.py @@SHA@@">
<title>车辆身份掩膜对照 · 场景 065</title>
<style>
:root{--base:#0c1118;--panel:#141c26;--stroke:#293543;--text:#edf2f7;--dim:#9cacbe;--aqua:#76e8ce;--hot:#ffd285;--spot:#32e2cf;--mono:ui-monospace,SFMono-Regular,Consolas,monospace;font-family:system-ui,"PingFang SC","Microsoft YaHei",sans-serif;background:var(--base);color:var(--text);font-size:15px}
*{box-sizing:border-box}body{margin:0}main{max-width:1990px;margin:auto;padding:24px clamp(14px,3vw,54px) 30px}header,.row,.pack,.knobs,.heading,.bottom,.controls,.legend,.switch,.choice,.zoom,.flow,.split{display:flex;align-items:center}
header,.row,.heading,.bottom,.controls,.split{justify-content:space-between;gap:12px;flex-wrap:wrap}header{margin-bottom:19px}.eyebrow,.mono,.num,.mark{font-family:var(--mono);font-variant-numeric:tabular-nums}.eyebrow{font-size:12px;color:var(--aqua);letter-spacing:.1em;margin-bottom:6px}
h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(22px,2vw,30px);line-height:1.2;letter-spacing:.015em}h2{font-size:clamp(18px,1.4vw,22px)}h3{font-size:16px;line-height:1.4}
.muted,small,.num,.mark{color:var(--dim);font-size:13px;line-height:1.5}.num{min-width:64px;text-align:center}
button,input,label{font:inherit;cursor:pointer}button{border:1px solid var(--stroke);background:var(--panel);color:#dbe5ed;border-radius:8px;padding:7px 11px;font-size:14px;line-height:1.25;white-space:nowrap}
button:hover{border-color:#808fa2;color:white}button:disabled{opacity:.38;cursor:default}button:focus-visible,input:focus-visible,summary:focus-visible{outline:2px solid var(--aqua);outline-offset:3px}
button[aria-pressed=true],button[aria-current=true]{background:#173a39;border-color:#479d90;color:#acffea}
#prev,#next{font-size:18px;line-height:19px;min-width:37px}.pack,.knobs,.legend,.switch{gap:8px;flex-wrap:wrap}
nav{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:7px;margin-bottom:22px}nav button{display:flex;align-items:center;gap:9px;min-width:0;padding:6px;text-align:left;border-radius:9px;overflow:hidden}
nav img{width:clamp(32px,3.45vw,58px);aspect-ratio:8/7;object-fit:cover;border-radius:5px}nav strong,nav small{display:block;font-size:13px}nav small{font:12px/1.75 var(--mono);color:var(--dim)}
.title{display:flex;align-items:baseline;gap:13px;flex-wrap:wrap}.title small{font-size:14px}.state{font-size:13px;color:var(--aqua)}
#note{margin:6px 0 15px;line-height:1.65;color:#b7c6d4;max-width:96ch}
.controls{border-top:1px solid var(--stroke);padding:14px 0 12px}.knobs{gap:15px}.choice,.zoom{border:1px solid var(--stroke);border-radius:8px;padding:2px;gap:2px;background:#101721}
.choice button,.zoom button{border:1px solid transparent;background:transparent;border-radius:6px;padding:6px 10px;color:#aabacb}
.choice button[aria-pressed=true]{background:#244543;color:#bcffed}.choice button:hover,.zoom button:hover{background:#263444;color:white}
input{accent-color:#70e9c9;margin:0}input[type=checkbox]{height:16px;width:16px}input[type=range]{width:93px;min-width:54px;vertical-align:middle}
label{display:inline-flex;gap:7px;align-items:center;color:#d7e1ec;font-size:14px}.zoom button{font-size:16px}.zoom button#reset{font:13px/1.5 var(--mono);min-width:60px}
.legend{gap:6px 8px;margin-bottom:14px}.legend button{font-family:var(--mono);font-size:13px;display:inline-flex;align-items:center;gap:7px;padding:6px 10px;background:var(--base)}
.swatch{display:inline-block;background:var(--color);width:11px;height:11px;border-radius:3px}.legend button[aria-pressed=true]{border-color:var(--color);background:#202b37;color:white}.legend button[aria-pressed=true]:after{content:"✓";color:var(--color)}
#plates{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
figure{background:var(--panel);border:1px solid var(--stroke);border-radius:10px;overflow:hidden}
.heading,.bottom{padding:11px 13px;gap:6px}.heading small{font-size:12px}.heading .pending{color:var(--hot)}
.bottom{font-size:13px;color:#c6d1de;line-height:1.5;font-variant-numeric:tabular-nums}.bottom strong{color:var(--spot);font-family:var(--mono);font-weight:600}
.frame{position:relative;aspect-ratio:8/7;background:#090e15;overflow:hidden;cursor:crosshair;isolation:isolate;touch-action:pan-y}
.zoomed .frame{cursor:grab;touch-action:none}.zoomed .frame:active{cursor:grabbing}.scene{height:100%;width:100%;transform-origin:0 0;position:absolute;inset:0;user-select:none}
.scene img,.scene canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;user-select:none}.scene canvas{image-rendering:pixelated}
.cursor{display:none;position:absolute;inset:0;pointer-events:none;background:linear-gradient(#ffffffa8,#ffffffa8) 0 var(--y) / 100% 1px no-repeat,linear-gradient(#ffffffa8,#ffffffa8) var(--x) 0 / 1px 100% no-repeat}
.on .cursor{display:block}.cursor:after{content:"";position:absolute;top:var(--y);left:var(--x);transform:translate(-50%,-50%);border:1px solid white;box-shadow:0 0 0 1px #0009;width:9px;height:9px;border-radius:50%}
#error{color:var(--hot);margin-bottom:10px}#error:empty{display:none}
#probe{margin-top:10px;padding:9px 11px;border:1px solid #283543;border-radius:7px;display:flex;gap:4px 15px;align-items:center;flex-wrap:wrap;font-size:13px;color:var(--dim);font-variant-numeric:tabular-nums}
#probe b{font-family:var(--mono);margin-left:5px;color:#dce8ef}
.key{font-size:12px;border:1px solid var(--stroke);border-radius:4px;padding:1px 5px}
.detail{margin:10px 0 20px}.detail p{line-height:1.65}
.flow{justify-content:center;gap:9px;padding:13px 8px;border-top:1px solid var(--stroke);color:#cedce9}
.flow div{display:flex;align-items:center;justify-content:center;text-align:center;min-height:38px;border:1px solid var(--stroke);border-radius:7px;padding:7px 14px;font-size:13px}.flow div:nth-of-type(3){border-color:#3d706c;color:var(--aqua)}.flow i{font-style:normal;color:#91a5bb}.flow small{font-size:12px}
footer{font-size:12px;line-height:1.7;color:#92a4b8;padding:7px 0 0}footer strong{color:#b6c3d0;margin-right:8px}
@media(max-width:1230px){nav{grid-template-columns:repeat(5,minmax(0,1fr))}nav img{width:42px}#plates{grid-template-columns:repeat(2,minmax(0,1fr))}.heading,.bottom{padding:9px 12px}}
@media(max-width:760px){main{padding-top:17px}header{margin-bottom:12px}.eyebrow{font-size:11px}nav{display:flex;overflow:auto;scrollbar-width:thin;scroll-snap-type:x proximity;padding-bottom:7px;margin-bottom:10px}nav button{min-width:111px;scroll-snap-align:start}.knobs{gap:9px}.title{gap:6px 12px}#note{font-size:14px;margin-bottom:11px}.controls{padding-top:10px}.controls button{font-size:13px}label{font-size:13px}.legend button{padding:6px 8px}.flow{gap:5px;flex-direction:column}.flow div{width:100%;min-height:32px}.flow i{transform:rotate(90deg)}}
@media(max-width:560px){#plates{gap:8px}.heading,.bottom{padding:8px;gap:3px}.heading{flex-direction:column;align-items:flex-start}.bottom{font-size:12px;flex-direction:column;align-items:flex-start}.heading small{font-size:11px}h3{font-size:14px}.legend{gap:5px}.knobs{gap:9px}.choice button,.zoom button{padding:6px 8px}.cursor:after{width:6px;height:6px}#probe{gap:4px 10px}.state{font-size:12px}}
</style></head>
<body><main>
<header><div><div class="eyebrow">SCENE 065 &nbsp; / &nbsp; 车辆标注</div><h1>车辆身份掩膜对照</h1></div>
<div class="pack"><button id="prev" aria-label="上一个案例">←</button><span class="num" id="counter"></span><button id="next" aria-label="下一个案例">→</button></div></header>
<nav id="nav" aria-label="对照案例"></nav>
<div class="row"><div class="title"><h2 id="title"></h2><small id="where"></small></div><span class="state" id="basis"></span></div>
<p id="note"></p>
<div class="controls">
<div class="knobs">
<div class="choice" role="group" aria-label="显示范围"><button id="all" aria-pressed="true">全部车辆</button><button id="focus" aria-pressed="false">仅看目标</button></div>
<label><input id="show" type="checkbox" checked>掩膜</label><input id="alpha" type="range" min="0" max="90" step="5" value="45" aria-label="掩膜不透明度">
<label><input id="laser" type="checkbox">激光回波</label>
</div>
<div class="pack">
<div class="choice" role="group" aria-label="候选掩膜"><button id="fusion" aria-pressed="true">三目融合</button><button id="sides" aria-pressed="false">仅改两侧</button></div>
<div class="zoom"><button id="less" aria-label="缩小">−</button><button id="reset" title="复位" aria-label="重置缩放及位置">1×</button><button id="more" aria-label="放大">＋</button></div>
</div></div>
<div class="legend" id="legend" aria-label="选择目标身份"></div>
<div id="error" role="alert"></div>
<section id="plates" aria-label="同一实拍的四种视图"></section>
<div id="probe" aria-live="off"></div>
<div class="detail split muted"><p>像素按 480 × 320 标注网格计。命中数以选中车辆在裁剪内的激光回波为准。</p><small>← → 切换案例　放大后拖动平移</small></div>
<div class="flow" role="img" aria-label="实拍和轨迹框经过相机对齐，结合语义、训练标签及相邻帧回波，同位置对照车辆身份">
<div>三目实拍 · 车辆轨迹</div><i>→</i><div>相机对齐</div><i>→</i><div>框投影 · 训练标签 · 相邻帧回波</div><i>→</i><div>同位置掩膜对照</div></div>
<footer><strong>免责声明</strong>这 10 个案例用于排查身份混淆。激光回波只能验证部分可见表面。无色区域可能包括背景和忽略像素。融合与仅改两侧均为未参与训练的候选标签。</footer>
</main>
<script type="application/json" id="samples">@@DATA@@</script>
<script>
'use strict';


const rgb=@@RGB@@;
const key=v=>v.image.slice(6,-5);
function unpack(v){
 const [x,y,X,Y]=v.xy,w=X-x,h=Y-y,primary=Number(v.name.match(/^a(\d+)/)[1]);
 const maps=v.layers.map(layer=>{
  const a=new Int16Array(w*h).fill(-1);
  for(let j=0;j<layer.length;j+=3)a.fill(layer[j+2],layer[j],layer[j]+layer[j+1]);
  return a;
 });
 const dots=new Int16Array(w*h).fill(-1);
 for(let k=0;k<v.returns.length;k+=2)dots[v.returns[k]]=v.returns[k+1];
 const checks={primary,points:v.returns.length/2,layers:maps.map(a=>v.ids.map(id=>{
   let pixels=0,n=0,hits=0;
   for(let j=0;j<a.length;j++){
    if(a[j]===id)pixels++;
    if(dots[j]===id){n++;if(a[j]===id)hits++}
   }
   return [pixels,n,hits];
 }))};
 return {w,h,maps,dots,checks};
}
const $=id=>document.getElementById(id);
const samples=JSON.parse($('samples').textContent);
const colors=Object.fromEntries(Object.entries(rgb).map(([id,hex])=>[id,hex.slice(1).match(/../g).map(v=>parseInt(v,16))]));
function create(tag,cls,txt){
 const el=document.createElement(tag);if(cls)el.className=cls;if(txt!=null)el.textContent=txt;return el;
}
const press=(name,v)=>$(name).setAttribute('aria-pressed',String(v));
const clamp=(v,max=1)=>Math.max(0,Math.min(v,max));
const num=n=>n.toLocaleString('zh-CN');
const frames=['正前视','左前视','右前视'];
const raw=v=>String(v.raw).padStart(3,'0');
const levels=[1,1.5,2,3,4];
const s={n:-1,id:0,focus:false,conservative:false,level:0,x:0,y:0,drag:null};
const list=samples.map((v,i)=>{
 const b=create('button'),im=create('img'),t=create('span');
 im.alt='';im.src=v.image;im.draggable=false;
 t.append(create('strong','',v.name.split(' ')[0]),create('small','',raw(v)+' '+['前','左前','右前'][v.cam]));
 b.title=v.name;b.append(im,t);b.onclick=()=>select(i,true);$('nav').append(b);return b;
});
const plates=['实拍','旧评测','训练标签','融合候选'].map((name,k)=>{
 const fig=create('figure'),head=create('div','heading'),frame=create('div','frame'),scene=create('div','scene'),foot=create('figcaption','bottom');
 const title=create('h3','',name),hint=create('small',k===3?'pending':'',['原色','三维框 × 语义','全量 10K','未训练'][k]);
 const image=create('img'),canvas=create('canvas'),marker=create('div','cursor');
 image.draggable=false;image.alt='';
 head.append(title,hint);scene.append(image,canvas);frame.append(scene,marker);fig.append(head,frame,foot);
 $('plates').append(fig);
 frame.onpointermove=pointer;frame.onpointerdown=pointer;frame.onpointerleave=leave;
 frame.onpointercancel=frame.onpointerup=()=>{s.drag=null};
 return {fig,frame,scene,foot,title,hint,image,canvas};
});
function retarget(id){
 s.id=id;
 $('focus').textContent='仅看 a'+id;
 document.documentElement.style.setProperty('--spot',rgb[id]);
 for(const b of $('legend').children)if(b.tagName==='BUTTON')b.setAttribute('aria-pressed',String(Number(b.dataset.id)===id));
 paint();
}
function select(i,write=false){
 i=(i+samples.length)%samples.length;
 if(s.n===i)return;
 const v=samples[i];
 s.n=i;s.v=v;s.data=unpack(v);s.drag=null;
 if(write)location.hash=key(v);
 list.forEach((b,j)=>b.setAttribute('aria-current',String(j===i)));
 if($('nav').scrollWidth>$('nav').clientWidth)$('nav').scrollLeft=Math.max(0,list[i].offsetLeft-25);
 $('counter').textContent=String(i+1).padStart(2,'0')+' / '+samples.length;
 $('title').textContent=v.name;$('note').textContent=v.note;
 $('where').textContent='第 '+raw(v)+' 帧 · '+frames[v.cam];
 $('error').textContent='';
 $('legend').replaceChildren(create('small','','选择身份'));
 for(const id of v.ids){
  const b=create('button');b.style.setProperty('--color',rgb[id]);b.dataset.id=id;
  b.append(create('span','swatch'),create('span','','a'+id));
  b.onclick=()=>retarget(id);$('legend').append(b);
 }
 for(const p of plates){
  p.image.style.visibility='hidden';
  p.image.onerror=()=>{$('error').textContent='图像读取失败，请检查 '+v.image};
  p.image.onload=()=>{if(s.n===i)p.image.style.visibility='visible'};
  p.image.src=v.image;
  p.image.alt=frames[v.cam]+'第'+raw(v)+'帧实拍';
  p.canvas.width=s.data.w*2;p.canvas.height=s.data.h*2;
 }
 zoom(0);retarget(s.data.checks.primary);
}
function current(){return [null,0,1,s.conservative?3:2]}
function paint(){
 const {v,data,id,focus,conservative}=s;
 const {w,h,maps,checks}=data;
 const rank=v.ids.indexOf(id),opacity=Math.round(Number($('alpha').value)*2.55);
 const active=$('show').checked&&opacity>0;
 $('alpha').disabled=!$('show').checked;
 $('basis').textContent=v.cam===0?'正前训练标签已校正到实拍网格':'侧向标签与实拍网格对齐';
 press('all',!focus);press('focus',focus);press('fusion',!conservative);press('sides',conservative);
 plates[3].title.textContent=conservative?'仅改两侧':'融合候选';
 plates[3].hint.textContent=conservative&&v.cam===0?'正前保留 · 未训练':'未训练';
 const show=id0=>id0>=0&&(!focus||id0===id);
 plates.forEach(({canvas,foot},k)=>{
  const layer=current()[k],ctx=canvas.getContext('2d');
  ctx.clearRect(0,0,w*2,h*2);
  if(layer!==null&&active){
   const map=maps[layer],d=ctx.createImageData(2*w,2*h),a=d.data;
   for(let i=0;i<map.length;i++){
    const t=map[i];if(!show(t))continue;
    const x=i%w,y=Math.floor(i/w),[r,g,b]=colors[t];
    const edge=x===0||x===w-1||y===0||y===h-1||map[i-1]!==t||map[i+1]!==t||map[i-w]!==t||map[i+w]!==t;
    const alpha=edge?Math.round(opacity+(255-opacity)*(t===id ? .87 : .51)):opacity;
    const j=8*(x+2*y*w);
    for(const n of [j,j+4,j+8*w,j+8*w+4]){a[n]=r;a[n+1]=g;a[n+2]=b;a[n+3]=alpha}
   }
   ctx.putImageData(d,0,0);
  }
  if($('laser').checked){
   for(let j=0;j<v.returns.length;j+=2){
    const i=v.returns[j],t=v.returns[j+1];if(!show(t))continue;
    const x=2*(i%w)+1,y=2*Math.floor(i/w)+1;
    ctx.beginPath();ctx.arc(x,y,t===id?1.35:1,0,2*Math.PI);
    ctx.fillStyle=rgb[t];ctx.fill();ctx.lineWidth=.68;ctx.strokeStyle='#06111c';ctx.stroke();
   }
  }
  const [px,total,hit]=checks.layers[layer??0][rank];
  const info=create('span');
  info.append(create('strong','','a'+id),create('span','',layer===null?'　'+num(total)+' 个回波':'　'+num(px)+' 像素'));
  foot.replaceChildren(info,create('span','',layer===null?(2*w)+' × '+(2*h):total?'命中 '+num(hit)+' / '+num(total):'无目标回波'));
 });
 leave();
}
function zoom(i){
 const last=levels[s.level];
 s.level=clamp(i,levels.length-1);
 const factor=levels[s.level]/last;
 s.x=(s.x+.5)*factor-.5;s.y=(s.y+.5)*factor-.5;
 $('less').disabled=s.level===0;$('more').disabled=s.level===levels.length-1;
 $('reset').textContent=levels[s.level]+'×';
 $('plates').classList.toggle('zoomed',s.level>0);
 translate();leave();
}
function translate(){
 const z=levels[s.level];s.x=clamp(s.x,z-1);s.y=clamp(s.y,z-1);
 for(const p of plates)p.scene.style.transform='translate('+(-100*s.x)+'%,'+(-100*s.y)+'%) scale('+z+')';
}
function leave(){
 $('plates').classList.remove('on');
 $('probe').textContent='指向同一位置，核对激光回波与三组标签的车辆编号。';
}
function pointer(ev){
 const fr=ev.currentTarget,rc=fr.getBoundingClientRect();
 const u=clamp((ev.clientX-rc.left)/rc.width),v=clamp((ev.clientY-rc.top)/rc.height);
 if(ev.type==='pointerdown'&&s.level>0){
  s.drag={u,v,x:s.x,y:s.y};fr.setPointerCapture(ev.pointerId);
 }
 if(s.drag&&ev.type==='pointermove'){
  s.x=s.drag.x+s.drag.u-u;s.y=s.drag.y+s.drag.v-v;translate();
 }
 const {w,h,maps,dots}=s.data,z=levels[s.level];
 const x=Math.min(w-1,Math.floor((u+s.x)*w/z)),y=Math.min(h-1,Math.floor((v+s.y)*h/z)),ix=y*w+x;
 const panel=$('plates');panel.classList.add('on');panel.style.setProperty('--x',100*u+'%');panel.style.setProperty('--y',100*v+'%');
 const lab=(name,t)=>{
  const span=create('span','',name),b=create('b','',t<0?'—':'a'+t);
  if(t>=0)b.style.color=rgb[t];span.append(b);return span;
 };
 $('probe').replaceChildren(create('span','mono','x '+(x+s.v.xy[0])+'   y '+(y+s.v.xy[1])),
  lab('回波',dots[ix]),lab('评测',maps[0][ix]),lab('训练',maps[1][ix]),lab('候选',maps[current()[3]][ix]));
}
$('prev').onclick=()=>select(s.n-1,true);$('next').onclick=()=>select(s.n+1,true);
$('less').onclick=()=>zoom(s.level-1);$('more').onclick=()=>zoom(s.level+1);$('reset').onclick=()=>zoom(0);
$('all').onclick=()=>{s.focus=false;paint()};$('focus').onclick=()=>{s.focus=true;paint()};
$('sides').onclick=()=>{s.conservative=true;paint()};$('fusion').onclick=()=>{s.conservative=false;paint()};
$('show').onchange=paint;$('laser').onchange=paint;$('alpha').oninput=paint;
window.addEventListener('keydown',ev=>{
 if(ev.target.tagName==='INPUT'||ev.metaKey||ev.altKey||ev.ctrlKey)return;
 if(ev.key==='ArrowLeft'||ev.key==='ArrowRight'){ev.preventDefault();select(s.n+(ev.key==='ArrowLeft'?-1:1),true)}
});
function route(){select(Math.max(0,samples.findIndex(v=>key(v)===location.hash.slice(1))))}
window.addEventListener('hashchange',route);route();
</script></body></html>"""

HARNESS=r"""
const assert=require('node:assert/strict');
class Elem{
 constructor(tag){
  this.tagName=tag.toUpperCase();this.style={setProperty:(k,v)=>{this.style[k]=v}};
  this.attrs={};this.dataset={};this.children=[];this.classList={add(){},remove(){},toggle(){}};
  this.ctx={arcs:0,pixels:null,clearRect(){this.arcs=0;this.pixels=null},createImageData(w,h){return{data:new Uint8ClampedArray(w*h*4)}},
    putImageData(q){this.pixels=q.data},beginPath(){},arc(){this.arcs++},fill(){},stroke(){}};
 }
 getContext(){return this.ctx}append(...args){this.children.push(...args)}
 replaceChildren(...args){this.children=[...args]}setAttribute(k,v){this.attrs[k]=v}
 setPointerCapture(){}getBoundingClientRect(){return{left:0,top:0,width:350,height:300}}
}
const ids=Object.fromEntries(input.ids.map(k=>[k,new Elem('div')]));
ids.samples.textContent=JSON.stringify(input.examples);ids.alpha.value=45;ids.show.checked=true;ids.laser.checked=false;
const document={getElementById:id=>ids[id],createElement:tag=>new Elem(tag),documentElement:new Elem('html')};
const location={hash:'#154_0'},window={addEventListener(){}};
"""
TESTS=r"""
assert.equal(plates.length,4);assert.equal(samples.length,10);
for(let j=0;j<samples.length;j++){
 const v=samples[j];
 location.hash='#'+key(v);route();assert.equal(s.n,j);
 assert.deepEqual(s.data.checks,input.checks[j]);assert.equal(s.id,input.checks[j].primary);
 assert.equal(plates[0].canvas.ctx.pixels,null);
 function compare(k,l){
  const a=plates[k].canvas.ctx.pixels,m=s.data.maps[l],w=s.data.w;
  for(let i=0;i<m.length;i++){
   const t=m[i],x=i%w,y=Math.floor(i/w),n=8*(x+2*y*w);
   for(const b of [n,n+4,n+8*w,n+8*w+4]){
    if(t<0||(s.focus&&t!==s.id))assert.equal(a[b+3],0);
    else{assert.equal(a[b],colors[t][0]);assert.equal(a[b+1],colors[t][1]);assert.equal(a[b+2],colors[t][2]);assert.ok(a[b+3]>0)}
   }
  }
 }
 compare(1,0);compare(2,1);compare(3,2);
 $('sides').onclick();compare(3,3);
 $('laser').checked=true;$('laser').onchange();assert.ok(plates.every(p=>p.canvas.ctx.arcs===v.returns.length/2));
 $('focus').onclick();compare(3,3);
 const ix=v.ids.indexOf(s.id);
 assert.equal(plates[0].canvas.ctx.arcs,input.checks[j].layers[0][ix][1]);
 $('legend').children[2].onclick();assert.equal(s.id,v.ids[1]);compare(1,0);
 $('show').checked=false;$('show').onchange();assert.ok(plates.every(p=>p.canvas.ctx.pixels===null));
 $('laser').checked=false;$('laser').onchange();assert.ok(plates.every(p=>p.canvas.ctx.arcs===0));
 $('more').onclick();
 const target={currentTarget:plates[2].frame,clientX:175,clientY:150};
 pointer({...target,type:'pointerdown'});pointer({...target,type:'pointermove',clientX:125});plates[2].frame.onpointerup();
 assert.ok(plates.every(p=>p.scene.style.transform===plates[0].scene.style.transform));
 assert.equal($('probe').children.length,5);
 $('reset').onclick();assert.equal(s.x+s.y,0);
 $('show').checked=true;$('all').onclick();$('fusion').onclick();
}
$('next').onclick();assert.equal(s.n,0);$('prev').onclick();assert.equal(s.n,9);
console.log('NODE_PASS 10 cases, 40 label layers, all return counts, 2x pixel mapping, controls and linked pan');
"""
def build():
    assert OUT.resolve()==OUT and DEST.resolve()==DEST
    free=min(shutil.disk_usage(p).free for p in (Path('/'),HERE,OUT))
    assert free>10_000_000_000
    print('FREE',free,flush=True)
    examples,checks=verify()
    page=PAGE.replace('@@DATA@@',packed(examples)).replace('@@SHA@@',sha(SRC)).replace('@@RGB@@',packed(COLORS))
    assert '@@' not in page and '<script src' not in page and 'http://' not in page and 'https://' not in page
    assert json.loads(page.split('id="samples">')[1].split('</script>')[0])==examples
    ids=re.findall(r' id="([^"]+)"',page)
    assert len(ids)==len(set(ids))
    source=page.split('<script>')[1].split('</script>')[0]
    data='const input='+packed(dict(ids=ids,examples=examples,checks=checks))+';\n'
    subprocess.run(['node','--v8-pool-size=1','-'],input=(data+HARNESS+source+TESTS).encode(),check=True)
    print('DATA_PASS',len(examples),sum(z['points'] for z in checks),'laser returns')
    return page.encode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    for k in ('check','write','verify'):
        g.add_argument('--'+k,action='store_true')
    a=p.parse_args()
    page=build()
    if a.write and not DEST.exists():
        with tempfile.NamedTemporaryFile(dir=OUT,prefix='.viewer-') as t:
            t.write(page);t.flush();os.fsync(t.fileno())
            os.link(t.name,DEST)
    if not a.check:
        assert DEST.read_bytes()==page
    print('PASS',len(page),hashlib.sha256(page).hexdigest(),'check only' if a.check else DEST,flush=True)
if __name__=='__main__':
    main()

