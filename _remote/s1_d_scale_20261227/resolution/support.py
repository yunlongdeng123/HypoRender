"""CPU feasibility probe for D's right-road median supervisor. No model or GPU.
Use 'nice -n 19 env CUDA_VISIBLE_DEVICES="" python -B support.py'.
"""
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
import hashlib,io,json
from pathlib import Path
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
R=HERE.parents[1]
W=Path('/root/autodl-tmp/_wsjob')
MV=W/'s1_multiview_a9_20261204/data'
CAM='CAM_FRONT_RIGHT'
SRC=R/'s1_directed_split_20261226'
PINS={
  W/'s1_a3_visibility_20261225/world_support.npz':'c001df31b8af518aed27602111f6d103a29f58bbd6f2b91e77f137b9eeb5dc99',
  W/'S1_full_scene_retrain_20261206/prepared/views.json':'193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4',
  MV/'calibration.json':'5b35e188afe80a86fb306733217b10af2e82eee7d3c18df21e7f368f0b04197a',
  MV.parent/'code/prepare_views.py':'d65436ad2e6cdc0c296828fa40c412c82b65eb2d10c32467518251bd11a829d6',
  R/'s1_side_audit_20261225/records/road.json':'3bee64d96d9bea80b0a2ae3e5acff6d2fba75964363cb73ab95b5b9d77b50ddb',
  SRC/'records/targets.json':'4f03c1c7a46de0f10c5ff48c0edac7b58691a7c627f6bade5a8d20f61a7ce1e9',
  SRC/'pixel.py':'9db2c812ba0e99bcdcce9ae8a2c4c2030c5b3be2788b095ed0efde86f927e2e5',
  R/'s1_a3_visibility_20261225/reveal.py':'6dc76c37e00e962e707c1d5c6030ac0c3a4215cc1ea9816840412f42e11e4e5c',
}
def sha(x):return hashlib.sha256(x).hexdigest()
def checked(path,pin):
    b=Path(path).read_bytes()
    assert sha(b)==pin,path
    return b
def count(x):return int(np.count_nonzero(x))
def project(points,K,w,h):
    z=points[:,2]
    uv=np.floor((points@K.T)[:,:2]/np.maximum(.1,z)[:,None]).astype('i8')
    x,y=uv.T
    inside=(x>=0)&(y>=0)&(x<w)&(y<h)&(z>1)&(z<65)
    return y*w+x,inside

def repeat_median(key,z,t,valid,w,h):
    # One nearest observation per source raw and current pixel. Across
    # different raws use the exact midpoint median and a 5-frame baseline.
    src=np.flatnonzero(valid)
    order=np.lexsort((z[src],t[src],key[src]))
    idx=src[order]
    keep=np.r_[True,(np.diff(key[idx])!=0)|(np.diff(t[idx])!=0)]
    idx=idx[keep]
    idx=idx[np.lexsort((z[idx],key[idx]))]
    px=key[idx]
    k,j,n=np.unique(px,return_index=True,return_counts=True)
    centre=np.full(w*h,1.e5)
    centre[k]=.5*(z[idx[j+n//2]]+z[idx[j+(n-1)//2]])
    good=abs(z[idx]-centre[px])<=.15+.025*centre[px]
    lo=np.full(w*h,199,dtype='i2')
    hi=np.zeros(w*h,dtype='i2')
    np.minimum.at(lo,px[good],t[idx[good]])
    np.maximum.at(hi,px[good],t[idx[good]])
    return np.where(hi-lo>=5,centre,0.)

def grid_counts(med,inside):
    return dict(cells=count(inside),repeated=count(inside&(med>0)))
def point_counts(t,med):
    hit=med>0
    return dict(query=len(t),covered=count(hit),correct=count(hit&(abs(med-t)<=.15+.025*t)))
def sample(i,v,scene,t,cal,road,tgt):
    key=f'{i:03}_{CAM}.npy'
    receipt=tgt['rows'][key]
    text=(W/'S1_front3_vehicle_box_only_20261210/inputs/calib'/f'0065{i:03}.txt').read_bytes()
    p2,=[x for x in text.decode().splitlines() if x.startswith('P2:')]
    native=np.fromstring(p2[3:],sep=' ').reshape(3,4)[:,:3]
    sw,sh=cal['source_size']
    assert (sw,sh)==(1920,1280)
    # P2 was printed in decimal scientific notation. Cross-check against
    # full-precision rectified intrinsics and the original exposure poses.
    assert np.max(abs(native-np.diag([sw/480,sh/320,1])@cal['K']))<1e-8
    assert np.array_equal(v['K'],cal['K'])
    pose=np.asarray(v['T_world_from_ego_exposure'])@cal['T_ego_from_camera']
    assert np.array_equal(v['T_source_world_from_camera'],pose)
    q=(scene-pose[:3,3])@pose[:3,:3]
    z=q[:,2]
    grids={}
    for width,height in ((480,320),(960,640)):
        K=np.diag([width/sw,height/sh,1])@native
        uv,visible=project(q,K,width,height)
        # No low-resolution pixel index, mask, or depth feeds the 960 projection.
        med=repeat_median(uv,z,t,visible&(abs(t-i)>=5),width,height)
        grids[width]=(uv,visible,med)
    # The benchmark region is loaded *after* both independent projections.
    # It fixes angular extent for reporting only. The new training masks must
    # later be made at 960 directly from semantics, instances and LiDAR.
    b=checked(Path(road['folder'])/key,road['masks'][key])
    mask=np.unpackbits(np.load(io.BytesIO(b),allow_pickle=False)).astype(bool)
    lab=checked(v['instance'],v['input_sha256']['instance'])
    owner=np.asarray(Image.open(io.BytesIO(lab))).ravel()
    roi=mask&(owner==4)
    assert count(roi)==receipt['mask']
    u,vis,low=grids[480]
    h,vis2,high=grids[960]
    assert np.array_equal(vis,vis2)
    expected=checked(Path(tgt['folder'])/key,receipt['sha'])
    old=np.load(io.BytesIO(expected),allow_pickle=False)
    ix=np.flatnonzero(roi&(low>0))
    out=np.column_stack((ix,low[ix])).astype('f')
    assert len(ix)==receipt['n'] and np.array_equal(out,old)
    # Aggregate the native high-resolution support field DOWN to fixed
    # angular footprints. This does not invent or resample a target.
    bins=(high.reshape(320,2,480,2)>0).sum(axis=(1,3)).ravel()
    hist=np.bincount(bins[roi],minlength=5)
    cells480=grid_counts(low,roi)
    cells960=dict(cells=4*count(roi),repeated=int(bins[roi].sum()))
    # Same-frame road returns did not participate in either median. Their
    # own locations are projected afresh to each grid. A road return from
    # the front camera is not necessarily unoccluded in the right camera.
    current=np.flatnonzero(vis&(t==i))
    subset=current[roi[u[current]]]
    assert len(subset)>0
    pa=low[u[subset]];pb=high[h[subset]]
    target=z[subset]
    return dict(raw=i,P2_sha=sha(text),target_sha=receipt['sha'],exact480=len(out),
        grid480=cells480,grid960=cells960,children=hist.tolist(),
        query480=point_counts(target,pa),query960=point_counts(target,pb),
        lost=count((pa>0)&(pb==0)),gained=count((pa==0)&(pb>0)),
        common=count((pa>0)&(pb>0)))

def summarize(rows):
    out={k:sum(r[k] for r in rows) for k in ('exact480','lost','gained','common')}
    out['children']=np.sum([r['children'] for r in rows],axis=0).tolist()
    for res in ('480','960'):
        for k in ('grid'+res,'query'+res):
            v=out[k]={field:sum(r[k][field] for r in rows) for field in rows[0][k]}
            if 'cells' in v:
                v['coverage']=v['repeated']/v['cells']
                v['frame_average']=float(np.mean([r[k]['repeated']/r[k]['cells'] for r in rows]))
            else:
                v['coverage']=v['covered']/v['query']
                v['correct_fraction']=v['correct']/v['query']
                v['conditional_accuracy']=v['correct']/v['covered']
    assert out['query480']['covered']==out['common']+out['lost']
    assert out['query960']['covered']==out['common']+out['gained']
    return out

def main():
    assert __debug__ and os.getpriority(os.PRIO_PROCESS,0)==19
    world=None
    inputs={}
    for path,pin in PINS.items():
        b=checked(path,pin)
        if path.suffix=='.json':inputs[path.name]=json.loads(b)
        if path.suffix=='.npz':
            with np.load(io.BytesIO(b),allow_pickle=False) as a:
                world,t=a['xyz'],a['raws']
    train={i for i in range(199) if i%5!=4}
    assert set(np.unique(t))==train and np.isfinite(world).all()
    cal=inputs['calibration.json'][CAM]
    views={v['raw']:v for v in inputs['views.json'] if v['camera']==CAM and v['raw'] in train}
    assert set(views)==train
    tgt=inputs['targets.json']
    active=sorted(v['raw'] for v in tgt['rows'].values() if v['n']>0)
    assert len(active)==108 and set(active)<=train
    sample_ids=[int(b[len(b)//2]) for b in np.array_split(active,4)]
    rows=[]
    for i in sample_ids:
        r=sample(i,views[i],world,t,cal,inputs['road.json'],tgt)
        print(i,r['grid480'],r['grid960'],r['query480'],r['query960'],flush=True)
        def centre(raw):
            return np.asarray(views[raw]['T_source_world_from_camera'])[:3,3]
        r['camera_displacement_m_minus5_plus5']=[float(np.linalg.norm(centre(i)-centre(i+delta))) for delta in (-5,5)]
        rows.append(r)
    report=dict(status='CPU_SAMPLE_ONLY',checkpoint_updates=0,training_samples=len(train),returns=len(t),
        sampled=sample_ids,selection='Middle raw of each quartile of active training times, in native order',
        camera=CAM,projection='P2 native 1920x1280 scaled per canvas, D exposure pose, optical Z, floor',
        region='Fixed D 480 right road and a3 box for accounting only. No 960 semantic mask inferred.',
        source='Training-only static world points from front or right, prefiltered by original training semantics.',
        query='Same-raw 3D road points, never part of their own temporal estimate. No new visibility filtering.',
        source_sha=sha(Path(__file__).read_bytes()),pins={str(p):v for p,v in PINS.items()},
        rows=rows,pooled=summarize(rows))
    print(report['pooled'])
    (HERE/'support.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
