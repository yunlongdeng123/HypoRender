"""CPU-only checks of the raster inputs and base translations, before pose residuals."""
from isolate import *
import numpy as np
def raster():
    v=Path('/root/autodl-tmp/drivingeditor_repro/deps/diff-gaussian-rasterization/cuda_rasterizer')
    hashes={k:sha(v/k) for k in ('forward.cu','backward.cu','rasterizer_impl.cu')}
    for name in ('forward.cu','backward.cu'):
        s=(v/name).read_text()
        for axis in 'xy':
            assert f'lim{axis} = 1.3f * tan_fov{axis}' in s
            assert f'min(lim{axis}, max(-lim{axis}, t{axis}tz))' in s
            if name=='backward.cu':assert f't{axis}tz < -lim{axis} || t{axis}tz > lim{axis} ? 0 : 1' in s
    assert (v/'rasterizer_impl.cu').read_text().count('width / (2.0f * tan_fovx)')==2
    data=read(D/'fov/preflight.json')
    t0=np.array(data['tan_yx_original'])
    def probe(t,q):
        lim=1.3*np.array(t)
        r=np.minimum(lim,np.maximum(-lim,q))
        g=((q>=-lim)&(q<=lim)).mean(0)
        return dict(tan=list(t),focal=(np.array([240,160])/t).tolist(),slope_min=r.min(0).tolist(),
           slope_max=r.max(0).tolist(),fraction_xy_gradient=g.tolist())
    out={}
    for cam,t in data['tan_xy_physical'].items():
        q=np.linspace(-1,1,10001)[:,None]*t
        old=probe(t0,q)
        phys=probe(t,q)
        assert old['slope_min']==old['slope_max'] and old['fraction_xy_gradient']==[0,0]
        assert phys['fraction_xy_gradient']==[1,1]
        out[cam]=dict(legacy=old,physical=phys)
    return dict(dependencies=hashes,probe=out)
def clock():
    root,r=setup('clock')
    import ast
    data=ast.literal_eval((r/'base_code/clock_deltas.py').read_text().split('=',1)[1])
    cfg=read(r/'config_C.json')
    M=np.loadtxt(r/'inputs/transform_matrix.txt')
    scale=np.linalg.norm(M[:3,0])
    roster=read(r/'evidence/actor_roster.json')
    ids=cfg['dynamic_actor_ids']
    pos=np.zeros((199,len(ids),3),np.float32)
    av=np.zeros(pos.shape[:2],bool)
    for i in range(199):
        bxs=read(Path(cfg['editable_observations'])/f'observations/{i:03}.json')
        boxes={b['track']:b for b in bxs['boxes']}
        for j,a in enumerate(ids):
            b=boxes.get(roster[str(a)])
            if b is None:continue
            av[i,j]=True
            pos[i,j]=(M@np.array(b['world_from_actor']).reshape(4,4))[:3,3]
    for j in range(len(ids)):
        valid=np.flatnonzero(av[:,j])
        for i in np.flatnonzero(~av[:,j]):
            pos[i,j]=pos[valid[np.argmin(abs(valid-i))],j]
    groups={}
    for row in read(Path(cfg['front3_views'])):
        i,c=row['raw'],row['camera']
        train=i%5!=4
        group=('training/' if train else 'held/')+c
        f=i if train and c==CAMS[0] else np.clip((row['model_timestamp']+1.98)/.02,0,198)
        lo=int(f)
        w=float(f-lo)
        before=pos[lo]*(1-w)+pos[min(lo+1,198)]*w
        valid=av[int(round(float(f)))]
        after=np.where(av[i,:,None],pos[i]+np.array(data[i,c],np.float32),before)
        dist=np.linalg.norm(after[valid]-before[valid],axis=1)/scale
        groups.setdefault(group,[]).extend(dist.tolist())
    return {k:dict(n=len(x),p50_p95_max_m=np.percentile(x,[50,95,100]).tolist(),over_5cm=int(np.sum(np.array(x)>.05))) for k,x in groups.items()}
if __name__=='__main__':
    out=dict(raster=raster(),clock=clock(),source=sha(Path(__file__)))
    save(D/'operators.json',out)
    print(out['raster']['probe']['CAM_FRONT'])
    print(out['clock'])
