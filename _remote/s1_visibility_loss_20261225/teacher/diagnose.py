"""Spatial smoothness at a single instant. This does not measure video time consistency."""
from preview import *
import itertools
def differences(a,b,first,second):
    v,u=np.where(first['eligible'])
    z=first['depth_m'][v,u]
    m=np.linalg.inv(second['T_source_world_from_camera'])@first['T_source_world_from_camera']
    q=m[:3,:3]@np.linalg.solve(first['K'],np.stack([u,v,np.ones_like(u)]))*z+m[:3,3,None]
    p=second['K']@q
    x,y=p[:2]/np.maximum(1e-6,p[2])
    xx=x.astype(int).clip(0,478);yy=y.astype(int).clip(0,318)
    ok=(x>0)&(x<479)&(y>50)&(y<319)&(p[2]>1)
    rgb=[np.zeros((len(x),3)) for _ in range(2)]
    for i,j in itertools.product([0,1],repeat=2):
        ix=xx+i;iy=yy+j
        ok &= second['eligible'][iy,ix] & (np.abs(second['depth_m'][iy,ix]-p[2])<.15+.025*p[2])
        w=(1-np.abs(x-ix))*(1-np.abs(y-iy))
        for k,img in enumerate([second['rgb'],b]):
            rgb[k]+=w[:,None]*img[iy,ix]
    assert ok.any()
    err=np.stack([abs(src[v[ok],u[ok]]-t[ok]).mean(1) for src,t in zip([first['rgb'],a],rgb)])
    return dict(pixels=int(ok.sum()),mae=err.mean(1).tolist(),p95=np.percentile(err,95,axis=1).tolist())
def measure(query,run,rec,admitted):
    meta=read(query/'manifest.json')
    preview=read(run/'preview.json')
    assert preview['query_sha256']==sha(query/'manifest.json')
    geometry=[]
    frames=[]
    for i,f in enumerate(meta['frames']):
        v=view(query,f['views']['front'])
        v['eligible'][:50]=False
        image=np.asarray(Image.open(run/'target'/f'{i:03}.png'))
        assert image.shape==v['rgb'].shape
        if admitted:
            with np.load(run/'target'/f'{i:03}.npz') as mask:
                v['eligible'] &= mask['visible'] & mask['accepted']
        geometry.append(v)
        frames.append(image)
    rows=[]
    for i in range(15):
        a,b=frames[i:i+2];x,y=geometry[i:i+2]
        rows.append(dict(i=i,forward=differences(a,b,x,y),backward=differences(b,a,y,x)))
    val=np.array([[r[k]['mae'] for k in ('forward','backward')] for r in rows])
    out=dict(source=sha(__file__),routes=['student','teacher'],raw=77,rows=rows,mean=val.mean((0,1)).tolist(),
         improved_steps=int((val.mean(1)[:,1]<val.mean(1)[:,0]).sum()),first_to_last_m=2,
         criterion='unfiltered static student correspondences, no use of the SSIM admission mask, both directions, equal weight per adjacent pair')
    if admitted:out['criterion']='both endpoints admitted by side support and SSIM, with bilinear footprint inside the masks'
    save(rec/('admitted.json' if admitted else 'sweep.json'),out)
    print(out['mean'],out['improved_steps'])
if __name__=='__main__':
    for flag in (False,True):measure(*(Path(x) for x in sys.argv[1:]),flag)
