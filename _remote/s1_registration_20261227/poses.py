"""Measure the change in bounded actor pose corrections on exposure timestamps, read only."""
from fixed import *
import gzip,torch,numpy as np
from scipy.spatial.transform import Rotation
B=Path(__file__).resolve().parent
O=W/B.name
def bank(path):
    verify(path,15000)
    with gzip.open(path,'rb') as f:
        q=torch.load(f,map_location='cpu',weights_only=False)
        x=q['static'];print('state',type(x),list(x.keys()) if isinstance(x,dict) else [(k,str(getattr(v,'shape',type(v)))) for k,v in enumerate(x)])
        print(list(q['bank']))
        return {k:v.numpy().copy() for k,v in q['bank'].items()}
def run():
    cfg=read(R/'config_C.json');actors=cfg['dynamic_actor_ids']
    low=bank(CONTROL);hi=bank(G/'15k/job/formal_SH/complete_015000.pt')
    for k in low:
        if k!='residual':np.testing.assert_array_equal(low[k],hi[k])
    train=[r for r in range(199) if r%5!=4]
    def at(b,i):
        v=b['residual']
        if i in train:return v[train.index(i)]
        return (v[train.index(i-1)]+v[train.index(i+1)])*.5
    def adj(b,t,j):
        f=np.clip((t+1.98)/.02,0,198);a=int(f);w=f-a
        u=np.tanh((at(b,a)*(1-w)+at(b,min(198,a+1))*w)[j].astype('d'))
        return u[:3]*cfg['editable_pose_translation_bound_m'],Rotation.from_quat(np.r_[u[3:]*math.radians(cfg['editable_pose_rotation_bound_deg'])/2,1.])
    views={(r['raw'],r['camera']):r for r in read(cfg['front3_views'])}
    cms=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']
    rows={}
    for q in read(O/'ref/index.json')['rows']:
        if q['usable']<30:continue
        samples=[]
        for k in (1,q['side']):
            c=cms[k-1];t=views[q['raw'],c]['model_timestamp'];j=actors.index(q['tag'])
            p,u=adj(low,t,j);r,v=adj(hi,t,j)
            samples.append(dict(camera=c,t=t,delta_mm=float(np.linalg.norm(r-p)*1e3),angle_deg=float(np.rad2deg((v.inv()*u).magnitude()))))
        rows[q['name']]=samples
    for k in ('delta_mm','angle_deg'):print(k,np.percentile([s[k] for ss in rows.values() for s in ss],[50,95,100]))
    save(B/'records/pose.json',dict(rows=rows,source=sha(__file__),bank=sha(R/'base_code/editable_models.py'),definition='Pose difference between trained checkpoints at each actual exposure, not error against ground truth.'))
if __name__=='__main__':run()
