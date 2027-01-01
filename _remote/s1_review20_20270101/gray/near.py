"""Read existing unedited renders, verify scores and export matched native pixels."""
from pathlib import Path
import sys, os, json, shutil, io
G=Path('/root/HypoRender/_remote/s1_geometry_20261231')
sys.path.insert(0,str(G))
import score_scan as sc
from score_scan import np,e,cv2,Image
N=sc.ROOT
R=N/'review20'
OUT=R/'gray20'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
assert min(shutil.disk_usage(x).free for x in ('/',R))>10**10
sc.cv2.setNumThreads(1)
ref=e.read(R/'score/summary.json')
pr=ref['provenance']
frames={}
for f,h in pr['blocks'].items():
    if f=='prior_summary':continue
    p=R/'score'/f
    doc=e.read(p)
    assert h==e.sha(p) and doc.pop('sha256')==sc.seal(doc)
    assert doc['fingerprint']==pr['fingerprint']
    for t in doc['frames']:
        frames[t['raw'],t['camera']]=t
assert len(frames)==597
def count(z):return int(z[1]+z[3])
def hits(k):return count(frames[k]['background']['F20']['gray'])
sums={c:sum(hits(k) for k in frames if k[1]==c) for c in sc.CAMS}
assert sum(sums.values())==ref['models']['F20']['background']['near']['gray']
sources={}
for tag,root in [('G10',N/'F10'),('F20',N/'F20'),('Omni40',e.WORK/'Omni40')]:
    f=root/'manifest.json'
    assert e.sha(f)==pr['contract']['manifests'][tag]
    sources[tag]=root,e.read(f)['files']
scene=sc.photo.check_inputs()
def save(name,arr):
    b=io.BytesIO()
    Image.fromarray(arr).save(b,'WEBP',lossless=True,method=4)
    assert np.array_equal(np.array(Image.open(io.BytesIO(b.getvalue()))),arr)
    (OUT/name).write_bytes(b.getvalue())
    return e.sha(OUT/name)
def points(a):
    y,x=np.where(a)
    return (y*a.shape[1]+x).tolist()
def peak(m):
    n=cv2.boxFilter(m.astype('f'),-1,(64,64),normalize=False,borderType=cv2.BORDER_CONSTANT)
    yy,xx=np.where(n>=n.max())
    i=np.argmin((xx-xx.mean())**2+(yy-yy.mean())**2)
    return int(xx[i]),int(yy[i]),int(n.max())
def analyze(k,export=False,focus=None):
    raw,cam=k
    pics=sc.cv.frame(scene,sources,k)
    grid,bg=sc.background(scene,k,pics)
    t=frames[k]
    assert t['gt_rgb']==e.digest(pics['real'].tobytes())
    assert all(bg[v]==t['background'][v] for v in ['F20','pixels'])
    near=(grid==1)|(grid==3)
    gray={z:sc.bg.error(pics['real'],pics[z])[2]&near for z in sources}
    assert all(count(bg[z]['gray'])==int(gray[z].sum()) for z in sources)
    x,y,density=peak(gray['F20'])
    if focus:x,y=focus
    print(cam,raw,'near',int(near.sum()),[int(g.sum()) for g in gray.values()],'unknown',bg['F20']['gray'][3],'xy',x,y,'peak',density,flush=True)
    if not export:return
    w,h=256,176
    l=int(np.clip(x-w//2,0,960-w));u=int(np.clip(y-h//2,0,640-h))
    cut=np.s_[u:u+h,l:l+w]
    sid=cam.lower().replace('cam_front','f')+'_'+str(raw)
    path=sid+'.webp'
    overview=sid+'_full.webp'
    im=np.concatenate([pic[cut] for pic in pics.values()],axis=1)
    return dict(cam=cam,raw=raw,xywh=[l,u,w,h],crop=path,context=overview,
        hashes={path:save(path,im),overview:save(overview,pics['F20'])},
        counts={z:count(bg[z]['gray']) for z in sources},unknown=bg['F20']['gray'][3],
        pixels=count(bg['pixels']),part=int(near[cut].sum()),points={z:points(g[cut]) for z,g in gray.items()},
        full=points(gray['F20']),peak=density)
peaks=[max((k for k in frames if k[1]==c),key=hits) for c in sc.CAMS]
if '--scan' in sys.argv:
    for k in peaks+[(i,'CAM_FRONT') for i in (20,35,36,49,79,128,154,189)]+[(40,'CAM_FRONT_RIGHT'),(198,'CAM_FRONT_LEFT')]:
        analyze(k)
else:
    cases=[analyze(k,True) for k in peaks]
    cases.append(analyze((40,'CAM_FRONT_RIGHT'),True))
    cases.append(analyze((79,'CAM_FRONT'),True,(843,530)))
    d=dict(summary=e.sha(R/'score/summary.json'),source=e.sha(Path(__file__)),sums=sums,unknown=sum(t['background']['F20']['gray'][3] for t in frames.values()),
        order=['real',*sources],cases=cases,
        total={z:ref['models'][z]['background']['near'] for z in sources})
    (OUT/'cases.json').write_text(json.dumps(d,separators=(',',':'),sort_keys=True)+'\n')
