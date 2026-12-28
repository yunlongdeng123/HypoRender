"""Measure growth of the principal Z05 near-field lineage across both coordinate frames. Read-only."""
from cpu_data import *
from scipy.special import expit
def wrap(r):
    tab=identity(r);flags=road_flags(r,tab)
    seed=int(np.flatnonzero(tab['row']==148381).item())
    if r==R1:assert seed==135177
    assert tab['raw'][seed]==67
    mask=tab['eligible'][seed]
    pt=tab['pt'][seed]
    dist,neigh=cKDTree(tab['pt']).query(pt,k=4)
    sigma=float(np.sqrt(np.mean(dist[1:]**2)))
    views={(v['raw'],v['camera']):v for v in read(read(r/'config_C.json')['front3_views'])}
    pose=lambda raw:np.asarray(views[raw,'CAM_FRONT']['T_source_world_from_camera'])
    def camera(t,pos):return (pos-pose(t)[:3,3])@pose(t)[:3,:3]
    ctr={str(t):camera(t,pt).tolist() for t in [60,65,67,69,71,75]}
    print(seed,mask,tab['raw'][seed],sigma,ctr['69'],{k:bool(g[seed]) for k,g in flags.items()})
    return dict(seed=seed,row=148381,raw=67,kept=bool(mask),sigma=sigma,distances=dist.tolist(),neighbor_raw=tab['raw'][neigh].tolist(),
        xyz=pt.tolist(),camera=ctr,flags={k:bool(g[seed]) for k,g in flags.items()})
def inspect(path,r,info):
    p=Path(path);meta=read(p.with_suffix('.pt.json'))
    d=checkpoint(path,meta['step'],meta['method'],r,True)
    seed=info['seed'];q=d['lineage']==seed
    n=int(q.sum())
    assert n or not info['kept'] or seed not in d['uid']
    result=dict(checkpoint=meta['sha256'],step=meta['step'],survive=n,static=len(q),seed=seed)
    if n:
        pt=world(d['xyz'][q])-info['xyz']
        scale=np.exp(d['sd'][q])/np.linalg.norm(T[:3,0])
        def stats(v):return np.percentile(v,[0,10,50,90,100]).tolist()
        result.update(dz=stats(pt[:,2]),dxy=stats(np.linalg.norm(pt[:,:2],axis=1)),extent=stats(scale.max(1)),
          opacity=stats(expit(d['op'][q])),birth=stats(d['birth'][q]),rank=int(1+(np.bincount(d['lineage'])>n).sum()))
        print(meta['step'],seed,n,'median',*[round(result[k][2],4) for k in ('dz','dxy','extent','opacity')],result['rank'])
    return result
if __name__=='__main__':
    if len(sys.argv)==1:
        x={'D':wrap(R0),'Z':wrap(R1)}
        d={'D02':OLD,'D05':OLD.parents[1]/'formal_SH/complete_005000.pt','Z02':Z1,
           'Z04':Z1.parents[1]/'formal_SH/rolling/step_004000.pt','Z05':Z1.parents[1]/'formal_SH/complete_005000.pt'}
        vals={k:inspect(p,R0 if k[0]=='D' else R1,x[k[0]]) for k,p in d.items()}
        save(HERE/'origin67.json',dict(seeds=x,stages=vals,source=sha(__file__)))
    else:
        stage=int(sys.argv[1])
        i=read(HERE/'origin67.json')['seeds']['Z']
        result=inspect(J/'scale_z'/str(stage)/'run'/f'complete_{stage:06d}.pt',R1,i)
        save(HERE/f'origin67_{stage}.json',result)

