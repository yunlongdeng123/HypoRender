"""Independent re-evaluation using the pose buffers and point timestamps from the short checkpoint."""
from offsets import centers
import seed_lineage as s
import json, numpy as np
from scipy.spatial.transform import Rotation
d=s.HERE
tag,stamp,ref,scale=centers()
cfg=s.read(s.D/'config_C.json')
z,h,_=s.load_state(s.J/'trials/z1/job/test_R/complete_000600.pt')
uid=z['unique_rows']['dynamic']['uid'].numpy().ravel()
mask=uid<len(tag)
u=uid[mask]
assert np.array_equal(z['dynamic'][7].detach().numpy().ravel()[mask],stamp[u])
n=z['dynamic'][1].detach().numpy()[mask]/scale
b=z['bank']
T=np.loadtxt(s.D/'inputs/transform_matrix.txt')
pts=np.vstack([s.read_cloud(p)['xyz'] for p in sorted((s.D/'inputs').glob('points3d_dynamic_*.ply'))])
x=(np.pad(pts[u].astype('d'),((0,0),(0,1)),constant_values=1)@T.T)[:,:3].astype('f')
i=np.rint((stamp[u]+1.98)/.02).astype(int).clip(0,198)
lookup={k:j for j,k in enumerate(cfg['dynamic_actor_ids'])}
a=np.array([lookup[k] for k in tag[u]])
pos=b['base_positions'].numpy()[i,a]
q=b['base_quaternions'].numpy()[i,a]
half=b['half_dims'].numpy()[a]+cfg['editable_init_box_margin_m']*scale
body=Rotation.from_quat(q[:,[1,2,3,0]]).inv().apply(x-pos).clip(-half,half)/scale
error=np.linalg.norm(body-ref[u],axis=1)
e=json.loads((d/'early.json').read_bytes())
assert h==e['records']['short_600']['sha'] and error.max()<.0001
out={}
for k in [18,4,8,10]:
    ad='a'+str(k-1)
    m=tag[u]==k
    dist=np.linalg.norm(n[m]-body[m],axis=1)
    check=e['records']['short_600']['actors'][ad]
    assert abs(np.median(dist)*100-check['displacement_cm'][1])<.002
    out[ad]=dict(n=int(m.sum()),median_cm=float(np.median(dist)*100),over_half_m=int((dist>.5).sum()))
result=dict(source=s.digest(s.Path(__file__)),short_sha=h,early=s.digest(d/'early.json'),seeds=int(len(u)),max_m=float(error.max()),actors=out)
(d/'crosscheck.json').write_text(json.dumps(result,indent=1)+'\n')
print(result)
