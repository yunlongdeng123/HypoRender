"""Separate agreement of two views from shared displacement along the reference rays."""
import numpy as np
import depth_score as d
from fixed import *
def run():
    prior=read(A/'records/depth_score.json')
    assert prior['source']==sha(d.__file__)
    maps=d.grids(d.load_meta())
    u={}
    for key,fields,_,_ in d.load_fields(False):
        i,k=key
        if i not in d.FOUR:continue
        p=maps[key]['native']
        x,y=p['x'],p['y']
        u[key]=dict(p,a=np.stack([q['static_alpha'][y,x] for q in fields],1),
            dz=np.stack([q['static_z'][y,x] for q in fields],1)-p['z'][:,None])
    parts=[]
    for i in d.FOUR:
        a,b=u[i,1],u[i,3]
        _,x,y=np.intersect1d(a['beam'],b['beam'],assume_unique=True,return_indices=True)
        parts.append((i,tuple({k:v[idx] for k,v in q.items()} for q,idx in [(a,x),(b,y)])))
    def analyze(pairs):
        f,r=[d.stack(list(c)) for c in zip(*pairs)]
        valid=((f['a']>=.5)&(r['a']>=.5)).all(1)
        df,dr=[q['dirs'][valid,None,:]*q['dz'][valid,:,None] for q in (f,r)]
        common=np.linalg.norm((df+dr)/2,axis=-1)
        disagreement=np.linalg.norm(df-dr,axis=-1)
        mean_abs=(np.linalg.norm(df,axis=-1)+np.linalg.norm(dr,axis=-1))/2
        np.testing.assert_allclose(common**2+disagreement**2/4,((df**2+dr**2)/2).sum(-1),atol=1e-9)
        closer=disagreement[:,1]<disagreement[:,0]
        worse=mean_abs[:,1]>mean_abs[:,0]
        return dict(n=int(valid.sum()),cross=disagreement.mean(0).tolist(),avg_per_camera=mean_abs.mean(0).tolist(),
            midpoint=common.mean(0).tolist(),closer=int(closer.sum()),closer_but_worse=int((closer&worse).sum()),
            front_signed=f['dz'][valid].mean(0).tolist(),right_signed=r['dz'][valid].mean(0).tolist())
    pooled=analyze([q for i,q in parts])
    cross=prior['primary']['static']['inside_both']
    np.testing.assert_allclose([x['disagreement_m'] for x in cross['by_method'].values()],pooled['cross'])
    result=dict(source=sha(__file__),pooled=pooled,by_frame={i:analyze([q]) for i,q in parts},
        leave_one_out={i:analyze([q for j,q in parts if j!=i]) for i,_ in parts},
        unit='Matched projected errors in meters. Midpoint is the norm of the mean of the two signed error vectors, not the 3D location of a measured surface.')
    save(A/'records/shared_error.json',result)
    print(pooled,result['leave_one_out'][79])
if __name__=='__main__':run()
