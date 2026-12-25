"""Scene-065 CPU audit. Reads only verification manifests, logs, labels and two 5K states.
Run with /root/autodl-tmp/envs/drivingeditor/bin/python -B budget.py.
"""
import sys, os, subprocess, hashlib, json, gzip, statistics
from pathlib import Path
from collections import Counter
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
A=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
B=W/'S1_front3_vehicle_box_only_20261210'
PREVIOUS=A.parent/'s1_camera_steps_20261223'/'records'
CASES={k:W/g/k for g,items in (
    ('s1_ablate_20261223',('camera','clock','prior','fov')),
    ('s1_camera_steps_20261223',('pose','readout'))) for k in items}
CAP=1000000-2048
VIEWS=W/'S1_full_scene_retrain_20261206/prepared/views.json'
CANDIDATES=W/'scene065_edit_20261213/metric/candidates.json'
MAPPING=W/'hugsim_alignment_20261206/data/actor_mapping.json'
def read(p):
    return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(2**20),b''):
            h.update(c)
    return h.hexdigest()
def digest(v):
    return hashlib.sha256(json.dumps(v,separators=(',',':'),sort_keys=True).encode()).hexdigest()
owners=read(MAPPING)['track_to_owner']
aliases={int(owners[t]):a for a,t in read(CANDIDATES)['aliases'].items() if t in owners}
assert aliases[8]=='a7' and aliases[20]=='a19'
def files(p):
    return {str(k):sha(k) for k in p}
def steps(folder):
    src=folder/'runtime'
    config=read(src/'config_C.json')
    assert config['dynamic_densify_until_num_points']==1000000
    assert config['ablation_densify_confidence']==.55 and config['thresh_opa_prune']==.005
    text=''.join((src/'code/train.py').read_text().split())
    assert 'args.dynamic_densify_until_num_points=1000000-2048' in text
    assert 'ifstep<untilandlen(model.get_xyz)<cap:' in ''.join((src/'base_code/train_pair.py').read_text().split())
    job=folder/'job'
    logs=[job/k/'steps.jsonl' for k in ('formal_R','formal_SH')]
    l=[json.loads(line) for log in logs for line in log.open()]
    assert [v['step'] for v in l]==list(range(1,5001))
    assert all(v['raw']%5!=4 for v in l)
    obs=Counter(v['observation_id'] for v in l)
    assert len(obs)==480 and min(obs.values())==10 and max(obs.values())==11
    first=next(v['step'] for v in l if v['dynamic_points']==CAP)
    assert all(v['dynamic_points']==CAP for v in l[first-1:])
    assert all(v['dynamic_points']<CAP for v in l[:first-1])
    cams={}
    for c in sorted({v['camera_name'] for v in l}):
        rows=[v for v in l if v['camera_name']==c]
        anchors=[v['stats']['depth_anchor_pixels'] for v in rows]
        cams[c]=dict(updates=len(rows),mean_static_anchor_pixels=statistics.mean(anchors),
                     unique_observations=len(set(v['raw'] for v in rows)))
    assert len(cams)==3 and all(x['unique_observations']==160 for x in cams.values())
    protocol=read(job/'formal_R/loaded_protocol.json')
    init={aliases[int(k)]:n for k,n in protocol['actor_seed_counts'].items()}
    assert len(init)==len(aliases) and sum(init.values())==l[0]['dynamic_points']
    timeline=[[v['step'],v['dynamic_points'],v['static_points']] for v in l
              if v['step'] in (1,500,600,700,800,900,1000,1100,1200,2000,3000,4000,5000)]
    return dict(source_sha256=files(logs+[job/'formal_R/loaded_protocol.json',src/'config_C.json',
                src/'code/train.py',src/'base_code/train_pair.py']),
                schedule_sha256=digest([[v['step'],v['observation_id'],v['time_shift']] for v in l]),
                cameras=cams,seed_counts=init,capacity_step=first,frozen_count_steps=5000-first,
                step_dynamic_static=timeline)
def sample_set():
    support=read(PREVIOUS/'support.json')['rows']
    joint=read(PREVIOUS/'joint.json')['rows']
    out={}
    for name in ('a7','a19'):
        train=sorted(v['raw'] for v in support if v['vehicle']==name)
        test=sorted(v['raw'] for v in joint if v['actor']==name and v['pair']=='FR')
        out[name]=dict(train=[train[round(i*(len(train)-1)/4)] for i in range(5)],held=test)
    return out
def checkpoint(case):
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from scipy.ndimage import maximum_filter
    from PIL import Image
    torch.set_num_threads(1)
    path=CASES[case]/'job/formal_SH/complete_005000.pt'
    proof=read(str(path)+'.json')
    assert proof['step']==5000 and proof['method']=='SH' and proof['status']=='COMPLETE_STATE_SAVED'
    assert path.stat().st_size==proof['bytes'] and sha(path)==proof['sha256']
    # torch.load may allocate the whole state. Require 3 GiB, excluding reclaimable cache.
    cgroup=Path('/sys/fs/cgroup')
    fields=dict(x.split() for x in (cgroup/'memory.stat').read_text().splitlines())
    limit=(cgroup/'memory.max').read_text().strip()
    if limit!='max':
        assert int(limit)-int((cgroup/'memory.current').read_text())+int(fields['inactive_file'])>3*2**30
    with gzip.open(path,'rb') as stream:
        s=torch.load(stream,map_location='cpu',weights_only=False)
    assert s['step']==5000 and s['method']=='SH' and not s['counters']['smoke']
    assert s['counters']['optimizer_updates']==5000
    assert len(s['dynamic'])==19
    xyz=s['dynamic'][1].numpy()
    actor=s['dynamic'][18].numpy().reshape(-1)
    opacity=s['dynamic'][6].sigmoid().numpy().reshape(-1)
    birth=s['local']['dynamic']['birth'].numpy()
    confidence=s['local']['dynamic']['confidence'].numpy()
    bank={k:v.numpy() for k,v in s['bank'].items()}
    assert len(actor)==CAP and set(np.unique(actor))==set(aliases)
    assert all(x.shape==(CAP,) and np.isfinite(x).all() for x in [opacity,confidence,birth])
    assert xyz.shape==(CAP,3) and np.isfinite(xyz).all()
    del s
    def describe(mask):
        o=opacity[mask]
        c=confidence[mask]
        b=birth[mask]
        return dict(points=len(o),below_005=int((o<.005).sum()),below_005_frac=float((o<.005).mean()),
                below_1over255=int((o<1/255).sum()),below_1over255_frac=float((o<1/255).mean()),
                confidence_ge_055_frac=float((c>=.55).mean()),mean_confidence=float(c.mean()),
                opacity_median=float(np.median(o)),birth_step_counts={int(i):int(n) for i,n in zip(*np.unique(b,return_counts=True))})
    actors={name:describe(actor==k) for k,name in aliases.items()}
    total=describe(np.ones(CAP,dtype=bool))
    assert sum(v['points'] for v in actors.values())==CAP
    config=read(CASES[case]/'runtime/config_C.json')
    assert sha(VIEWS)==config['front3_views_sha256']
    views={v['raw']:v for v in read(VIEWS) if v['camera']=='CAM_FRONT_RIGHT'}
    transform=CASES[case]/'runtime/inputs/transform_matrix.txt'
    T=np.loadtxt(transform)
    scale=np.linalg.norm(T[:3,0])
    assert T.shape==(4,4) and np.isclose(scale*config['editable_raster_unit_scale'],1)
    train=list(i for i in range(199) if i%5!=4)
    def residual(i,j):
        if i in train:return bank['residual'][train.index(i),j]
        return .5*(residual(i-1,j)+residual(i+1,j))
    def rot(q):
        return Rotation.from_quat(q[[1,2,3,0]])
    def pose(time,j):
        f=np.clip((time+1.98)/.02,0.,198.)
        lo=int(f)
        hi=min(lo+1,198)
        t=f-lo
        p=(1-t)*bank['base_positions'][lo,j]+t*bank['base_positions'][hi,j]
        q=(1-t)*bank['base_quaternions'][lo,j]+t*bank['base_quaternions'][hi,j]
        z=np.tanh((1-t)*residual(lo,j)+t*residual(hi,j))
        p=p+z[:3]*config['editable_pose_translation_bound_m']*scale
        qr=np.r_[1.,z[3:]*np.deg2rad(config['editable_pose_rotation_bound_deg'])/2]
        return (rot(q)*rot(qr)).as_matrix(),p,bool(bank['available'][round(f),j])
    def project(raw,k,points,opacity_k):
        v=views[raw]
        assert (v['W'],v['H'])==(480,320)
        for key in ('instance','semantic','valid'):
            assert sha(v[key])==v['input_sha256'][key]
        sem=np.load(v['semantic'],allow_pickle=False)
        target=(np.asarray(Image.open(v['valid']))>0)&(np.asarray(Image.open(v['instance']))==k)&np.isin(sem,range(13,19))
        pose_c=T@np.array(v['T_source_world_from_camera'])
        pose_c[:3,:3]/=scale
        w2c=np.linalg.inv(pose_c)
        R,p,av=pose(v['model_timestamp'],config['dynamic_actor_ids'].index(k))
        pc=points@(w2c[:3,:3]@R).T+(w2c[:3,:3]@p+w2c[:3,3])
        K=np.array(v['K'])
        i=(pc[:,2]>.2*scale)&av
        uv=pc[i]@K.T
        uv=np.floor(uv[:,:2]/uv[:,2:]).astype(int)
        x,y=uv.T
        inside=(x>=0)&(x<480)&(y>=0)&(y<320)
        active=inside & (opacity_k[i]>=1/255)
        x,y=uv[active].T
        filled=np.zeros((320,480),bool)
        filled[y,x]=True
        n=int(target.sum())
        assert n>0
        return dict(raw=raw,mask_pixels=n,centers_in=int(inside.sum()),centers_in_ge_1over255=len(x),
               centers_on_mask=int(target[y,x].sum()),unique_px=int(filled.sum()),
               mask_hit_fraction=float(filled[target].mean()),
               mask_hit_within_1px_fraction=float(maximum_filter(filled,size=3,mode='constant')[target].mean()))
    projections={}
    for name,groups in sample_set().items():
        k=next(k for k in aliases if aliases[k]==name)
        points=xyz[actor==k]
        o=opacity[actor==k]
        projections[name]={}
        for split,raws in groups.items():
            rows=[project(raw,k,points,o) for raw in raws]
            projections[name][split]=dict(rows=rows,mean={key:statistics.mean(r[key] for r in rows)
                for key in rows[0] if key!='raw'})
    return dict(file=str(path),sha256=proof['sha256'],transform_sha256=sha(transform),
                total=total,actors=actors,right_camera=projections)
def main():
    d={case:steps(folder) for case,folder in CASES.items()}
    assert len(set(i['schedule_sha256'] for i in d.values()))==1
    assert all(i['seed_counts']==d['fov']['seed_counts'] for i in d.values())
    result=dict(schema='s1_065_dynamic_budget.v1',capacity=CAP,logs=d,
              source_sha256=files([Path(__file__),MAPPING,CANDIDATES,VIEWS,PREVIOUS/'support.json',
                      PREVIOUS/'joint.json',B/'base_code/editable_models.py',B/'base_code/front3_data.py',
                      B/'engine/scene/gaussian_model.py',B/'base_code/confidence.py']),
              definitions=dict(
                frozen_count_steps='Updates after first reaching cap. The trainer skips the entire topology block at cap. Adam updates continue.',
                mean_static_anchor_pixels='Per sampled image. Static measured background after 2px erosion, depth between 0.5m and 80m.',
                below_005='Opacity sigmoid(logit) strictly below 0.005. below_1over255 uses 1/255. Neither measures visibility.',
                confidence_ge_055_frac='Final confidence at least 0.55. This is not a count of actual splits.',
                birth_step_counts='Final surviving points by assigned birth step. Zero indicates initialization.',
                right_camera='CAM_FRONT_RIGHT 480x320. Project actor centers at exposure with fitted pose residuals, z > 0.2m, pixel index floor(KX/Z).',
                samples='All held-out FR units for the two actors and five equally spaced order statistics from prior training support per actor.',
                mask='Valid sensor pixel with tracked instance ID and semantic 13..18. This is a supervision proxy, not independent ground truth.',
                centers_in='All centers inside frame. on-mask and unique pixels use only centers of opacity >=1/255.',
                mask_hit_fraction='Fraction of mask pixels occupied by >=1 projected center of opacity >=1/255. Within 1px uses the 3x3 neighborhood.',
                limits='No depth sorting, elliptical footprint, transmittance or occlusion test. Centers do not establish actual visible coverage, contributions or cause.'),
              checkpoints={})
    for case in ('fov','readout'):
        print('Checking',case,flush=True)
        rec=json.loads(subprocess.check_output([sys.executable,'-B',__file__,case],timeout=300))
        assert max(map(int,rec['total']['birth_step_counts']))==d[case]['capacity_step']
        result['checkpoints'][case]=rec
    out=A/'records/budget.json'
    payload=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)+'\n'
    out.write_text(payload)
    assert json.loads(payload)==read(out)
    print('OK',out,sha(out),out.stat().st_size)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:
        assert sys.argv[1] in ('fov','readout')
        print(json.dumps(checkpoint(sys.argv[1]),allow_nan=False))
