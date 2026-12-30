#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Offline scene-065 crop gallery using native physical RGB pixels.

./frames597.py --check      # actual U10 / V10 / Omni40 historical 117, no writes
./frames597.py --write      # full U10 / F10 / F25 / Omni40
./frames597.py --verify     # validate an existing gallery against source pixels
Directory overrides: --u10 DIR --f10 DIR --f25 DIR --omni DIR.
"""
import argparse,hashlib,io,json,os,runpy,shutil,subprocess,sys,tempfile
from pathlib import Path
if not __debug__:
    raise RuntimeError('Assertions required')
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
if os.nice(0)<19:
    os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont,features
cv2.setNumThreads(1)
SRC=Path(__file__).resolve()
HERE=SRC.parent
W=Path('/root/autodl-tmp/_wsjob')
WORK=W/HERE.name
OUT=WORK/'gallery'
EVAL=HERE/'full_eval.py'
CONT=HERE.parent/'s1_blackcar_20261230/continuity.json'
FR='CAM_FRONT'
RT='CAM_FRONT_RIGHT'
FONT=Path('/usr/share/fonts/truetype/dejavu')
ANCHOR='9bce45f938b52091fd30a36a50a25fd466ddebe3661a47ac8f3e8e24b5e0a19a'
PINS={EVAL:'f5a9cf2fc0ac5051edfa0747f3befe72fa954fe1efc2e3de67ea949ff02d66bf',
      CONT:'d7458d9b8138136a8ad3931e30e11c0efa1f793793261e0aee505798e02261cb'}
def digest(x):
    return hashlib.sha256(x).hexdigest()
def sha(p):
    return digest(p.read_bytes())
def encode(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def disk():
    for p in (Path('/'),HERE,WORK):
        free=shutil.disk_usage(p).free
        print('FREE',p,free,flush=True)
        assert free>10_100_000_000 and p.resolve()==p
    assert OUT.resolve()==OUT
def store(p,buf):
    assert p.parent==OUT and not p.is_symlink()
    if p.exists():
        assert p.read_bytes()==buf,('Preserve prior gallery',p)
        return
    with tempfile.NamedTemporaryFile(dir=OUT,prefix='.gallery-') as fp:
        fp.write(buf)
        fp.flush()
        os.fsync(fp.fileno())
        os.link(fp.name,p)
    assert sha(p)==digest(buf)

def cases():
    # Same windows on adjacent frames. The two cameras never share a crop.
    for t in (79,78,80,97):
        yield t,FR,'a3',(640,352,960,640)
        yield t,RT,'a3',((0,352,736,640) if t==97 else (0,352,320,640))
    yield 64,FR,'a3',(576,320,928,576)
    yield 79,FR,'a20',(310,284,630,524)
    yield 97,FR,'a9',(326,308,726,640)

def plans(f,s):
    c=f['read'](CONT)
    assert c['alias']=='a3' and c['train_id']==4
    output=[]
    for raw,cam,actor,xy in cases():
        x,y,right,bottom=xy
        assert 0<=x<right<=960 and 0<=y<bottom<=640
        row=s['rows'][raw,cam]
        support=list(f['samples'](row,s['valid'][cam],s['actors']))
        [(n,b,m)]=[(n,b,m) for a,n,b,m in support if a==actor]
        my,mx=np.nonzero(m)
        bb=[int(mx.min())+b[0],int(my.min())+b[1],int(mx.max())+1+b[0],int(my.max())+1+b[1]]
        assert n>=128 and x<=bb[0]<bb[2]<=right and y<=bb[1]<bb[3]<=bottom,(actor,raw,bb)
        camera='F' if cam==FR else 'R'
        role='control'
        if actor=='a3':
            a=c['views'][cam][raw]
            assert a['raw']==raw and a['external_blocked']==0
            role='full' if raw==64 else 'edge'
            assert a['fov']==('in' if role=='full' else 'clipped')
        output.append(dict(raw=raw,camera=cam,short=camera,actor=actor,role=role,
            file=f'{raw:03}_{camera}_{actor}.webp',xyxy=xy,
            proxy_bounds=bb,proxy_pixels=int(m.sum()),historical_split='held' if raw%5==4 else 'train'))
    assert len(output)==len({r['file'] for r in output})==11
    return output

def sources(f,s,opt):
    inputs=[('U10',10000,480,opt.u10),('F10',10000,597,opt.f10),
            ('F25',25000,597,opt.f25),('Omni40',40000,597,opt.omni)]
    if opt.check:
        inputs=[('U10',10000,480,W/'s1_vehicle_b6_20261229/score/U10'),
                ('V10',10000,480,W/'s1_vehicle_guarded_20261230/score/V10'),
                ('Omni40',40000,597,None)]
    models={}
    for tag,step,count,root in inputs:
        folder,keys,files,q=f['source'](root,s)
        assert q['step']==step and q['training_views']==count and keys==(f['HELD'] if opt.check else f['ALL'])
        if tag=='U10':
            assert q['checkpoint']==ANCHOR
        if tag=='Omni40':
            assert q['checkpoint']==f['OMNI']
        if not opt.check:
            m=f['read'](folder/'manifest.json')
            assert m.get('physical') is True and m.get('legacy_front') is False
            assert not m.get('corrected') and not m.get('calibrated')
            if tag=='U10':
                assert m['replay']['views']==117 and m['replay']['max']<=1 and m['replay']['worst_mae']<.0001
        models[tag]=(folder,files,q)
    assert len({v[2]['checkpoint'] for v in models.values()})==len(models)
    return models

def part(f,s,sources,r):
    key=(r['raw'],r['camera'])
    file=f['filename'](key)
    x,y,right,bottom=r['xyxy']
    gt=f['gt_at'](s,key)
    cuts=[np.ascontiguousarray(gt[y:bottom,x:right])]
    signed={'GT':digest(gt.tobytes())}
    for k,(folder,files,proof) in sources.items():
        cert=files[file]
        pixels=f['image'](folder/file,cert['native'],pixels=cert.get('rgb'))
        crop=np.ascontiguousarray(pixels[y:bottom,x:right])
        cuts.append(crop)
        signed[k]=cert['native']
    combined=np.concatenate(cuts,axis=1)
    buf=io.BytesIO()
    Image.fromarray(combined).save(buf,'WEBP',lossless=True,method=4)
    blob=buf.getvalue()
    with Image.open(io.BytesIO(blob)) as test:
        assert test.mode=='RGB' and np.array_equal(combined,np.asarray(test))
    info=dict(r,source_sha256=signed,crop_pixel_sha256=[digest(v.tobytes()) for v in cuts])
    return blob,info,cuts

def plate(labels,rows):
    w,h=320,288
    pad,gap,header,band=24,10,86,34
    W=2*pad+len(labels)*w+(len(labels)-1)*gap
    H=header+2*(band+h)+pad+6
    im=Image.new('RGB',(W,H),'#0b1118')
    g=ImageDraw.Draw(im)
    def typeface(size,bold=False,mono=False):
        return ImageFont.truetype(str(FONT/('DejaVuSans'+('Mono' if mono else '')+('-Bold' if bold else '')+'.ttf')),size)
    g.text((pad,16),'SCENE 065     /     FRAME 079',font=typeface(18,True,True),fill='#ecf5fa')
    g.text((W-pad,17),'960 x 640    /    NATIVE RGB',font=typeface(15,False,True),anchor='ra',fill='#97afb9')
    g.line((pad,51,W-pad,51),fill='#29404b')
    by={'GT':'Captured','U10':'B6   /   10K','F10':'Full   /   10K','F25':'Full   /   25K',
        'V10':'V   /   10K','Omni40':'OmniRe   /   40K'}
    for i,k in enumerate(labels):
        x=pad+i*(w+gap)
        g.text((x,61),by[k],font=typeface(18,True),fill='#edf4f9')
        g.text((x+w,64),k,font=typeface(15,True,True),anchor='ra',fill='#68e0cc' if k in ('F10','F25') else '#a4b6c5')
    for i,(r,cuts) in enumerate(rows):
        assert r['raw']==79 and r['camera']==(FR if i==0 else RT)
        y=header+i*(band+h+6)
        g.text((pad,y+8),'FRONT' if i==0 else 'FRONT RIGHT',font=typeface(15,True,True),fill='#86a7b9')
        g.text((W-pad,y+8),'x %d    y %d    /    %d x %d'%(*r['xyxy'][:2],w,h),anchor='ra',font=typeface(14,False,True),fill='#97afb9')
        for j,v in enumerate(cuts):
            assert v.shape==(h,w,3)
            im.paste(Image.fromarray(v),(pad+j*(w+gap),y+band))
    fp=io.BytesIO()
    im.save(fp,'PNG',compress_level=7)
    check=np.asarray(Image.open(io.BytesIO(fp.getvalue())))
    for i,(r,cuts) in enumerate(rows):
        y=header+i*(band+h+6)+band
        for j,v in enumerate(cuts):
            x=pad+j*(w+gap)
            assert np.array_equal(check[y:y+h,x:x+w],v)
    return fp.getvalue()

PAGE=r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark"><title>场景 065 · 车辆原色对照</title>
<style>
:root{font-family:system-ui,"PingFang SC","Microsoft YaHei",sans-serif;background:#0c1016;color:#edf2f6;--line:#2a3542;--muted:#9caebe;--a:#6ee2c8;--b:#ffc28b}
*{box-sizing:border-box}body{margin:0}main{width:min(1360px,100%);margin:auto;padding:26px 3.3vw 34px}
h1,h2,p{margin:0}h1{font-size:clamp(20px,2.2vw,31px);font-weight:660;letter-spacing:.02em}h2{font-size:17px;font-weight:600}
header,footer,.head,.toolbar,.selection,.bar{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{padding-bottom:18px;border-bottom:1px solid var(--line)}.eyebrow,small,.meta,footer{font-size:13px;color:var(--muted);line-height:1.65}
.eyebrow,.meta{font-family:ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums}.eyebrow{letter-spacing:.09em;color:var(--a);margin:0 0 4px}
button,select,a{color:#cdd8e1;font:inherit;font-size:14px}button,select{border:1px solid var(--line);background:#151d26;padding:8px 11px;border-radius:7px;cursor:pointer}
a{color:var(--a);text-underline-offset:4px}button:hover,select:hover{border-color:#7f93a6;color:white}button[aria-pressed=true]{color:#dffff7;background:#1b393a;border-color:#4bab9e}
button:focus-visible,a:focus-visible,select:focus-visible{outline:2px solid #65e0cd;outline-offset:3px}
nav{display:flex;align-items:center;flex-wrap:wrap;gap:6px;padding:18px 0}nav button{font-size:13px;white-space:nowrap;padding:7px 10px}
.head{padding:4px 0 16px}.head span{font-size:13px}.head small{margin-left:9px}
.main{display:grid;grid-template-columns:minmax(0,1.34fr) minmax(0,1fr);gap:24px;align-items:start}
.toolbar,.bar{min-height:42px;margin:0 0 10px}.selection{gap:8px;justify-content:flex-start}
.selection label{display:flex;gap:6px;align-items:center;font:600 14px ui-monospace,monospace;color:var(--a)}
.selection label:last-child{color:var(--b)}select{font-family:inherit;font-weight:400;min-width:96px}
#stage{position:relative;isolation:isolate;width:100%;aspect-ratio:320/288;background:#090c11;overflow:hidden;--cut:50%;line-height:0;border-radius:6px}
#stage canvas,#swipe{position:absolute;inset:0;width:100%;height:100%;margin:0}
#left{clip-path:inset(0 calc(100% - var(--cut)) 0 0)}#swipe{appearance:none;z-index:3;cursor:ew-resize;opacity:0;touch-action:pan-y}
#swipe::-webkit-slider-thumb{appearance:none;width:2px;height:100%;background:#fff}
#stage:focus-within{outline:2px solid var(--a);outline-offset:3px}
#hair{position:absolute;top:0;bottom:0;width:2px;left:var(--cut);transform:translateX(-1px);background:#fcfdfd;box-shadow:0 0 4px #0008;pointer-events:none}
#hair:after{content:"↔";font-size:17px;line-height:29px;text-align:center;position:absolute;left:-14px;top:48%;width:30px;height:30px;border:1px solid #fff9;border-radius:50%;background:#111924e0}
#status{position:absolute;inset:0;display:grid;place-content:center;color:#dce6ef;background:#121821;font-size:14px;line-height:1.6;z-index:4}#status:empty{display:none}
#thumbs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.thumb{display:block;overflow:hidden;text-align:left;padding:0;border-radius:7px;background:#141b23}
.thumb canvas{display:block;width:100%;height:auto}.thumb div{padding:8px 10px;display:flex;align-items:center;justify-content:space-between;gap:4px;flex-wrap:wrap}
.thumb span{font-weight:600}.thumb small{font-size:12px;color:#b9c7d3}
.thumb[aria-pressed=true]{border-color:var(--b);background:#39291e;color:#ffe5cd}
#tiles .bar small{font-size:13px}.footnote{margin-top:10px}.pixel canvas{image-rendering:pixelated}
footer{margin-top:25px;border-top:1px solid var(--line);padding-top:14px}footer a{font-size:13px}.meta{color:#b1bfcc}
@media(min-width:1000px){.wide .main{grid-template-columns:1fr}.wide #thumbs{grid-template-columns:repeat(5,1fr)}}
@media(max-width:920px){main{max-width:760px}.main{grid-template-columns:1fr;gap:14px}#thumbs{grid-template-columns:repeat(3,minmax(0,1fr))}.head small{display:block;margin:4px 0 0}nav{padding:12px 0}}
@media(max-width:580px){main{padding:16px 14px}.selection{width:100%}.selection label{flex:1}.selection select{width:100%;min-width:0}.toolbar{gap:8px}#thumbs{grid-template-columns:repeat(2,minmax(0,1fr))}.bar{margin:0 0 5px}header a{font-size:13px}nav button{font-size:12px;padding:7px 8px}}
</style></head>
<body><main>
<header><div><p class="eyebrow">SCENE 065 &nbsp; / &nbsp; 960 × 640</p><h1>车辆原色对照</h1></div><a href="079_FR.png" target="_blank" rel="noopener">打开第 079 帧双视角拼图 ↗</a></header>
<nav aria-label="帧与视角" id="frames"></nav>
<div class="head"><h2 id="title"></h2><span class="meta" id="coords"></span></div>
<section class="main">
<div>
<div class="toolbar">
<div class="selection"><label>A<select id="a" aria-label="左侧对照"></select></label><button id="swap" aria-label="交换左右图像" title="交换左右">⇄</button><label>B<select id="b" aria-label="右侧对照"></select></label></div>
<button id="pixel" aria-pressed="false">像素模式</button></div>
<div id="stage"><canvas id="right"></canvas><canvas id="left"></canvas><div id="hair"></div><input type="range" id="swipe" min="0" max="100" value="50" step=".1" aria-label="拖动比较两幅图像"><div id="status" role="status">正在读取图像</div></div>
<div class="bar footnote"><small>拖动分隔线比较同一位置</small><small id="split"></small></div>
</div>
<div id="tiles"><div class="bar"><h2>同位置裁剪</h2><small>选择图像替换 B</small></div><div id="thumbs"></div></div>
</section>
<footer><p>实拍和渲染均取物理相机原色图。U10 训练使用 480 个视图，F10、F25 和 OmniRe 使用全部 597 个视图。<br>历史留出帧只对 U10 属于未见视图。</p><a href="manifest.json">查看校验记录</a></footer>
</main><script>
'use strict';
const data=@@DATA@@;
const el=id=>document.getElementById(id), frames=data.frames, tags=data.tags;
const tagText={GT:'实拍',U10:'B6 · 10K',V10:'候选 · 10K',F10:'全帧 · 10K',F25:'全帧 · 25K',Omni40:'OmniRe · 40K'};
const cam=r=>r.short==='F'?'前视':'右前视';
const fmt=r=>String(r.raw).padStart(3,'0');
const key=r=>r.file.split('.')[0];
const set=(e,x)=>e.setAttribute('aria-pressed',String(x));
let active=-1, bitmap=null, serial=0;
const cards=tags.map((tag,i)=>{
  for(const side of ['a','b'])el(side).add(new Option(tag==='GT'?'GT 实拍':tag,i));
  const b=document.createElement('button'), cv=document.createElement('canvas'), lab=document.createElement('div');
  const title=document.createElement('span'), sub=document.createElement('small');
  title.textContent=tag;sub.textContent=tagText[tag];lab.append(title,sub);b.append(cv,lab);
  b.className='thumb';b.onclick=()=>{el('b').value=i;paint()};el('thumbs').append(b);
  return {b,cv};
});
const pills=frames.map((r,i)=>{
  const b=document.createElement('button');
  b.textContent=fmt(r)+' '+cam(r)+(r.role==='control'?' · '+r.actor:r.role==='full'?' · 全车':'');
  b.onclick=()=>select(i,true);el('frames').append(b);return b;
});
function tile(c,i){
  const [x,y,X,Y]=frames[active].xyxy,w=X-x,h=Y-y;
  c.width=w;c.height=h;const ctx=c.getContext('2d');
  ctx.imageSmoothingEnabled=false;ctx.drawImage(bitmap,i*w,0,w,h,0,0,w,h);
}
function paint(){
  if(!bitmap)return;
  const a=Number(el('a').value),b=Number(el('b').value);
  tile(el('left'),a);tile(el('right'),b);
  cards.forEach((v,i)=>set(v.b,i===b));
  el('swipe').setAttribute('aria-label','左侧 '+tags[a]+'，右侧 '+tags[b]);
}
function select(i,push){
  if(active===i)return;
  const r=frames[i], [x,y,X,Y]=r.xyxy,n=++serial;
  active=i;bitmap=null;
  if(push)location.hash=key(r);
  pills.forEach((e,j)=>set(e,i===j));
  document.body.classList.toggle('wide',(X-x)/(Y-y)>1.8);
  el('title').textContent=fmt(r)+'  /  '+cam(r)+'  ·  '+(r.role==='control'?'对照车辆 '+r.actor:'黑色轿车 a3')+(r.role==='full'?' · 完整入镜':'');
  el('coords').textContent='x '+x+'   y '+y+'   /   '+(X-x)+' × '+(Y-y)+' px';
  el('split').textContent=r.historical_split==='held'?'U10 留出帧':'U10 训练帧';
  el('stage').style.aspectRatio=(X-x)+' / '+(Y-y);
  el('status').textContent='正在读取图像';
  el('thumbs').style.visibility='hidden';
  const img=new Image();
  img.onerror=()=>{if(n===serial)el('status').textContent='请将图像与网页放在同一目录'};
  img.onload=()=>{
    if(n!==serial)return;
    if(img.naturalWidth!==(X-x)*tags.length || img.naturalHeight!==Y-y){el('status').textContent='图像尺寸不符';return}
    bitmap=img;cards.forEach((v,j)=>tile(v.cv,j));paint();
    el('status').textContent='';el('thumbs').style.visibility='visible';
  };
  img.src=r.file;
}
el('a').value=0;el('b').value=Math.max(1,tags.indexOf('F25'));
el('a').onchange=paint;el('b').onchange=paint;
el('swap').onclick=()=>{const old=el('a').value;el('a').value=el('b').value;el('b').value=old;paint()};
el('pixel').onclick=()=>set(el('pixel'),document.body.classList.toggle('pixel'));
el('swipe').oninput=()=>el('stage').style.setProperty('--cut',el('swipe').value+'%');
function route(){select(Math.max(0,frames.findIndex(r=>key(r)===location.hash.slice(1))),false)}
window.addEventListener('hashchange',route);route();
</script></body></html>"""

def gallery(f,s,models,opt):
    tags=['GT',*models]
    order=plans(f,s)
    blobs={}
    credits=[]
    rows=[]
    for rec in order:
        if opt.check and rec['historical_split']!='held':
            continue
        payload,row,cuts=part(f,s,models,rec)
        rows.append(row)
        blobs[rec['file']]=payload
        if rec['raw']==79 and rec['actor']=='a3':
            credits.append((rec,cuts))
    assert len(credits)==2 and len(rows)==(4 if opt.check else 11)
    blobs['079_FR.png']=plate(tags,credits)
    public=dict(tags=tags,frames=[{k:r[k] for k in ('file','raw','actor','role','short','historical_split','xyxy')} for r in rows])
    html=PAGE.replace('@@DATA@@',encode(public).decode())
    js=html.split('<script>')[1].split('</script>')[0]
    assert '@@DATA@@' not in js
    if shutil.which('node'):
        subprocess.run(['node','--v8-pool-size=1','--check','-'],input=js.encode(),check=True)
    blobs['index.html']=html.encode()
    add=dict(status='TEST_ONLY' if opt.check else 'PASS',scene='065',grid_wh=[960,640],
        script=sha(SRC),pins={str(k):v for k,v in PINS.items()},tags=tags,
        gt_manifest=f['PINS'][f['RGB']/'manifest.json'],views_manifest=f['PINS'][f['VIEWS']],
        models={k:q for k,(_,_,q) in models.items()},frames=rows,
        protocol=['All coordinates refer to the same native rectified 960x640 physical camera grid.',
        'RGB samples untouched. No color calibration, mask replacement, geometric warp or resizing of the stored crops.',
        'xyxy uses an exclusive right and bottom. Each WebP contains one horizontal strip in tags order.',
        'GT source_sha256 covers the original RGB byte array. Predicted source hashes cover native PNG files.',
        'All crop_pixel_sha256 values cover the decoded RGB bytes, one per column in tags order.',
        'Visibility at raw064 is based on the projected 3D box being inside the field of view and zero externally blocked projected returns.'],
        files={k:dict(bytes=len(v),sha256=digest(v)) for k,v in blobs.items()})
    for k,(folder,_,proof) in models.items():
        src=(f['G']/'complete.json' if opt.check and k=='Omni40' else folder/'manifest.json')
        assert sha(src)==proof['source_manifest']
    blobs['manifest.json']=encode(add)+b'\n'
    return blobs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    opts=p.add_mutually_exclusive_group(required=True)
    for arg in ('check','write','verify'):
        opts.add_argument('--'+arg,action='store_true')
    for option,model in [('u10','U10'),('f10','F10'),('f25','F25'),('omni','Omni40')]:
        p.add_argument('--'+option,type=Path,default=WORK/model)
    a=p.parse_args()
    disk()
    assert features.check('webp') and cv2.getNumThreads()==1
    assert all(sha(p)==v for p,v in PINS.items())
    f=runpy.run_path(str(EVAL))
    s=f['scene']()
    models=sources(f,s,a)
    blobs=gallery(f,s,models,a)
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']==''
    if not a.check:
        if a.write:
            disk()
            OUT.mkdir(exist_ok=True)
            assert set(p.name for p in OUT.iterdir())<=set(blobs)
            for name,buf in blobs.items():
                dest=OUT/name
                if dest.exists():
                    assert sha(dest)==digest(buf),('Preserve existing gallery',dest)
            for name,buf in blobs.items():
                store(OUT/name,buf)
        assert set(p.name for p in OUT.iterdir())==set(blobs)
        for name,buf in blobs.items():
            assert sha(OUT/name)==digest(buf) and not (OUT/name).is_symlink()
    print(json.dumps(dict(status='CPU_PASS' if a.check else 'VERIFIED',models=list(models),planned=11,
        actual=len(blobs)-3,total_bytes=sum(map(len,blobs.values())),plate_bytes=len(blobs['079_FR.png']),
        manifest=digest(blobs['manifest.json']),writes=bool(a.write),output=None if a.check else str(OUT))),flush=True)
if __name__=='__main__':
    main()

