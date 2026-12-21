from pathlib import Path
import json,numpy as np,hashlib
H=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
a,b=[json.load(open(k+'.json'))for k in ('sensors','rolling')]
assert H('sensors.py')==a['script_sha256'] and H('sensors.json')==b['sensors_sha256'] and H('rolling.py')==b['script_sha256']
n=0; improve=0
for raw in range(198):
  f=Path('data')/f'{raw:03d}.npz'
  g=Path('corrected')/f.name
  assert H(f)==a['samples'][raw]['sha256'] and H(g)==b['samples'][raw]['sha256']
  with np.load(f) as u,np.load(g)as v:
    q=v['uv']; mask=(q[:,0]>=0)
    assert (q[~mask]==-1).all()
    cam=u['cam'][mask].astype(int);x,y=q[mask].T.astype(int)
    xyz=u['xyz'][mask]
    K,view=u['K'],u['view']
    z=v['depth'][cam,y,x]; points=(view[cam,:3,:3]@xyz[:,:,None])[:,:,0]+view[cam,:3,3]
    pix=(K[cam]@points[:,:,None])[:,:,0]
    assert np.all(np.round(pix[:,:2]/pix[:,2:3])==q[mask])
    assert np.array_equal(z,points[:,2].astype(np.float32))
    assert np.count_nonzero(v['depth'])==len(z) and v['valid'][cam,y,x].all() and v['trust'][cam,y,x].all()
    assert np.all(v['trust']<=v['valid']) and (v['rgb'][~v['valid']]==0).all()
    assert len(z)==sum(r['retained'] for r in b['samples'][raw]['views'])
    n+=len(z)
    improve+=sum(r['before_p95']>=r['after_p95'] for r in b['samples'][raw]['views'])
    if raw%20==0:print(raw,flush=True)
assert n==b['retained']
print('independently matched',n,'P95 wins or ties',improve)
