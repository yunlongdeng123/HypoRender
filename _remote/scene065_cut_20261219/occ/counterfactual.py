"""CPU diagnostics only. Alter optimizer inputs after inference without controlling a vehicle."""
import numpy as np
from pathlib import Path
import sys
O=Path(__file__).resolve().parent
J=O.parent
sys.path.insert(0,str(J))
from run import Scene,Tracker,rot,read,h,write
solver_path=J/'uniad/repo/projects/mmdet3d_plugin/uniad/dense_heads/planning_head_plugin'
assert h((solver_path/'collision_optimization.py').read_bytes())=='4aabdc6772953d5dd6ad31e1923a628a3c14b8cb085ad92eb8a95ea2cdf532c3'
assert h((solver_path.parent/'planning_head.py').read_bytes())=='dfe18db4cd8c89808f22d3bfc3db4d2dd544c465bfb8d71b10c489459041b459'
sys.path.insert(0,str(solver_path))
from collision_optimization import CollisionNonlinearOptimizer

def solve(pre,mask,use_float):
    sets=[]
    for t,p in enumerate(pre):
        rc=np.argwhere(mask[min(1+t,4)])
        xy=(rc[:,[1,0]]-100)*.5+.25
        xy=xy.astype(np.float32 if use_float else np.int64)
        keep=np.sum((xy.astype(np.float32)-p)**2,axis=1)<25.
        sets.append(xy[keep])
    if not any(len(x) for x in sets):return pre
    s=CollisionNonlinearOptimizer(6,.5,1.,5.,sets)
    s.set_reference_trajectory(pre)
    z=s.solve()
    return np.stack([z.value(s.position_x),z.value(s.position_y)],axis=-1).astype(np.float32)

def score(sc,name):
    cfg=read(O/(name+'_capture.json'))
    path=J/'work'/name/'L1'/'rollout.json'
    assert h(path.read_bytes())==cfg['source']
    seq=read(path)['states']
    g=np.arange(200)*.5-49.75
    xy=np.stack(np.meshgrid(g,g),axis=-1)
    records={}
    for rec in cfg['steps']:
        i=rec['raw']
        if i<60:continue
        r=seq[i]
        actor=r['actors']['ego']
        T=sc.rear(i,actor)
        origin=T[:2,3]
        axis=T[:2,:2]@np.array([[0.,1.],[-1.,0.]])
        with np.load(O/(name+f'_{i:03}.npz')) as z:mask=z['mask'].astype(bool)
        oracle=mask.copy()
        for t in range(1,5):
            j=i+5*t
            a=sc.cut[j];center=(a[:2]-origin)@axis
            rotation=rot(a[2]).T@axis
            half=.5*np.array(sc.dims[j]['a17'][:2])
            oracle[t]|=(abs((xy-center)@np.linalg.inv(rotation))<=half).all(-1)
        pre=np.array(rec['before'],np.float32)
        ref=np.array(rec['plan'],np.float32)
        cases={}
        for label,used in [('measured',mask),('plus_scripted_a17',oracle)]:
            for flt in (False,True):
                post=solve(pre,used,flt)
                tr=Tracker();tr.set_plan(post.tolist(),actor,r['speed'])
                tr.acc=seq[i-1]['applied']['accel']
                tr.steer=seq[i-1]['applied']['steer']
                ctrl=tr.command(actor,r['speed'],0,sc.t[i+1]-sc.t[i])
                if label=='measured' and not flt:
                    assert np.array_equal(post,ref)
                    assert abs(ctrl['accel']-r['applied']['accel'])<1e-8
                key=label+('_float' if flt else '_pinned')
                cases[key]=dict(near_m=float(np.linalg.norm((post-ref)[:3],axis=1).max()),
                    accel=ctrl['accel'],desired=ctrl['desired'],steer=ctrl['steer'],plan=post.tolist())
        records[str(i)]=cases
        print(name,i,*[(round(c['near_m'],3),round(c['accel'],4)) for c in cases.values()])
    return records
if __name__=='__main__':
    sc=Scene()
    arms={name:score(sc,name) for name in ['diff115','native115']}
    write(O/'counterfactual.json',dict(offline=True,driver_actions_committed=0,fixed_inputs=True,
        scope='first 100 ms command with previous state fixed, no feedback',
        oracle='OR the known scripted a17 footprint into predicted occupancy at +0.5/1/1.5/2 s after inference. Diagnostic only.',
        reference='measured_pinned reconstructed post-plans identical and original applied acceleration within 1e-8',
        arms=arms))
