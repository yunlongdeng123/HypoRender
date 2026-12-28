"""Original vehicle seeds before and after topology. The 600-step sample is engineering-only."""
import json
import numpy as np
import gc
from offsets import centers
import seed_lineage as s
from scipy.spatial import cKDTree
t0,stamp,xyz,scale=centers()
d=s.HERE
job=s.J/'trials/z1/job'
cfg=s.read(s.D/'config_C.json')
def trace(stage):
    rows=[json.loads(row) for row in (job/stage/'steps.jsonl').read_text().splitlines()][:600]
    return [(r['step'],r['raw'],r['camera_name'],r['time_shift']) for r in rows]
assert trace('test_R')==trace('formal_R')
assert json.loads((job/'test_R/init_applied.json').read_bytes())['before_parameters']==json.loads((job/'formal_R/init_applied.json').read_bytes())['before_parameters']
s0=cfg['position_lr_init']*10
def calc(phase,stage,n):
    z,h,_=s.load_state(job/stage/f'complete_{n:06d}.pt')
    v=z['dynamic']
    u=z['unique_rows']['dynamic']['uid'].numpy().ravel()
    t=v[18].numpy().ravel()
    ids=v[14]['sgcm_lineage_v1']['lineage_ids'].numpy().ravel()
    orig=z['local']['dynamic']['birth'].numpy().ravel()==0
    assert np.array_equal(u[orig],ids[orig]) and np.array_equal(t[orig],t0[u[orig]])
    p=v[1].detach().numpy()/scale
    lr=next(g['lr'] for g in v[14]['param_groups'] if g['name']=='xyz')
    expect=np.exp(np.log(s0)*(1-n/cfg['position_lr_max_steps'])+np.log(cfg['position_lr_final'])*n/cfg['position_lr_max_steps'])
    assert abs(lr-expect)<1.e-9,(lr,expect)
    r=dict(phase=phase,sha=h,step=n,lr=lr,lr_cm=lr/scale*100,actors={})
    def q(v):return np.round(np.percentile(v,[10,50,90])*100,3).tolist()
    for tag in sorted(set(t0)):
        a=(t==tag)&orig
        x0=xyz[u[a]]
        now=p[a]
        shift=np.linalg.norm(now-x0,axis=1)
        near=cKDTree(xyz[t0==tag]).query(now,k=1)[0]
        r['actors']['a'+str(tag-1)]=dict(n=int(a.sum()),displacement_cm=q(shift),nearest_cm=q(near),
            moved_over_50cm=int((shift>.5).sum()),farther_20cm=int((near>.2).sum()))
    return r
res={}
for phase,stage,n in [('short_600','test_R',600),('formal_2k','formal_R',2000),('formal_5k','formal_SH',5000)]:
    x=res[phase]=calc(phase,stage,n)
    print(n,x['lr_cm'],x['actors']['a17'],x['actors']['a3'])
    gc.collect()
out=dict(source=s.digest(s.Path(__file__)),centers=s.digest(d/'offsets.py'),runtime=s.digest(s.D/'engine/scene/gaussian_model.py'),
  note='Baseline original surviving seeds only, positions after optimization in local metric coordinates. Reconstructed initialization from input trajectories and clamping. Raw 600 is a separate short run with same initialization and first 600 image and time-shift draws, not a formal checkpoint. LR is a nominal coefficient, not a displacement. All triplets p10,50,90.',
  initial_lr_cm=s0/scale*100,model_per_m=scale,records=res)
(d/'early.json').write_text(json.dumps(out,indent=1)+'\n')
