"""Post-scaling acceptance only. Reuse all 150 frozen keys and the high-pass operator."""
import sys, os, json, io
from pathlib import Path
H=Path(__file__).resolve().parent
B=H.parent/'s1_surface_20261231'
sys.path[:0]=[str(H),str(B),str(H.parent/'s1_mechanism_20261231')]
from extract import N,sha,read,seal
from score_probes import e,maps,cores,view
from detail import measure,np,cv2
from PIL import Image
from shutil import disk_usage

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert min(disk_usage(f).free for f in ['/',N])>10**10
    prior=read(B/'detail.json')
    assert prior['source']==sha(B/'detail.py')
    d=read(N/'review20/done.json')
    m=read(N/'F20/manifest.json')
    assert d['manifest']==sha(N/'F20/manifest.json') and d['step']==20000 and m['checkpoint']==d['checkpoint']
    ctx=maps.data()
    os.sched_setaffinity(0,{cores[0]})
    cv2.setNumThreads(1)
    rec={};pics=[]
    dst=N/'review20/figures'
    dst.mkdir(exist_ok=True)
    chosen={}
    for a in ('a1','a10','a19','a23'):
        r=sorted(v['raw'] for v in prior['rows'] if v['group']=='left_only' and v['actor']==a)
        chosen[a]=r[len(r)//2]
    for v in prior['rows']:
        tag,i=v['actor'],v['raw']
        gt,pred,body,core,valid,_=view(ctx,tag,i)
        key=i,'CAM_FRONT_LEFT'
        row=ctx[2][key][tag][0]
        x0,y0,x1,y1=row['xyxy']
        f=e.filename(key)
        new=e.image(N/'F20'/f,m['files'][f]['native'])[y0:y1,x0:x1].copy()
        views={'G10':pred('G10'),'F20':new,'Omni40':pred('Omni40')}
        z=measure(gt,views,body,core)
        assert z['n']==v['n']
        for name in ('G10','Omni40'):
            for k,t in v[name].items():assert abs(z[name][k]-t)<1e-8
        rec.setdefault(v['group'],[]).append(dict(actor=tag,raw=i,**z['F20']))
        if i!=chosen.get(tag):continue
        cells=[gt,*views.values()]
        for im in cells:im[~body]=128
        yy,xx=np.where(body)
        cut=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
        frame=np.concatenate([im[cut] for im in cells],axis=1)
        bio=io.BytesIO()
        Image.fromarray(frame).save(bio,'WEBP',lossless=True,method=5)
        assert np.array_equal(np.asarray(Image.open(io.BytesIO(bio.getvalue()))),frame)
        f=dst/(tag+'.webp')
        if f.exists():assert f.read_bytes()==bio.getvalue()
        else:f.write_bytes(bio.getvalue())
        pics.append(dict(actor=tag,raw=i,file=f.name,width=frame.shape[1]//4,height=frame.shape[0],sha=sha(f)))
    assert len(pics)==4
    for tag,i,cam in [('a3',79,'CAM_FRONT'),('a7',154,'CAM_FRONT')]:
        key=(i,cam);name=e.filename(key)
        src=ctx[1]
        def rgb(label):
            root,files=src[label]
            return e.image(root/name,files[name]['native'])
        cells=[e.gt_at(ctx[0],key),rgb('G10'),e.image(N/'F20'/name,m['files'][name]['native']),rgb('Omni40')]
        x,y,u,v=ctx[2][key][tag][0]['xyxy']
        clip=np.s_[y:v,x:u]
        frame=np.concatenate([im[clip] for im in cells],axis=1)
        bio=io.BytesIO()
        Image.fromarray(frame).save(bio,'WEBP',lossless=True,method=5)
        assert np.array_equal(np.asarray(Image.open(io.BytesIO(bio.getvalue()))),frame)
        f=dst/(tag+'.webp')
        if f.exists():assert f.read_bytes()==bio.getvalue()
        else:f.write_bytes(bio.getvalue())
        pics.append(dict(actor=tag,raw=i,file=f.name,width=frame.shape[1]//4,height=frame.shape[0],sha=sha(f),camera=cam))
    assert len(pics)==6
    avg={}
    for g,vs in rec.items():
        assert len(vs)==75
        avg[g]={k:float(np.mean([x[k] for x in vs])) for k in vs[0] if k not in ['actor','raw']}
    seal(H/'details20.json',dict(avg=avg,samples=pics,rows=rec,prior=sha(B/'detail.json'),manifest=d['manifest'],
         code=sha(H/'details20.py'),order=['real','G10','F20','Omni40']))
    print(avg)
if __name__=='__main__':main()
