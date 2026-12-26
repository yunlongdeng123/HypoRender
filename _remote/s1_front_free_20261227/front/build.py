"""Construct a frozen training-only veto on visible static mass in front of
repeated road observations behind the a3 body on the original S1 front rays."""
import os,sys,json,hashlib,io
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
import numpy as np,cv2
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
W=Path('/root/autodl-tmp/_wsjob')
R=W/'s1_surface_20261226/D/runtime'
OUT=W/HERE.parent.name/'front'
OLD=ROOT/'s1_d_scale_20261227'
SPL=ROOT/'s1_directed_split_20261226'
TRAIN=tuple(i for i in range(199) if i%5!=4)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def tol(z):return .15+.025*z
def n(x):return int(x.sum())
def immutable(p,data):
    if p.exists():
        assert p.read_bytes()==data,p
        return
    with p.open('xb') as f:
        f.write(data)

def other_static(cam,scale):
    # Only input background labels and raw, sparse depth. Do not consult
    # any rendered prediction. Keep even isolated measurements as vetoes.
    z=cam['depth'][0].astype(float)/scale
    ok=(z>.5)&(z<80)&(cam['labels']==0)&(cam['accepted_labels']==0)&~cam['sky']
    y,x=np.where(ok)
    points=(np.c_[x+.5,y+.5,np.ones(len(y))]@np.linalg.inv(cam['k'].astype(float)).T)*z[y,x,None]
    t=cam['w2c'].astype(float)
    return (points-t[:3,3]/scale)@np.linalg.inv(t[:3,:3]).T

def static_veto(xyz,raws,i,w2c,K):
    q=xyz@w2c[:3,:3].T+w2c[:3,3]
    z=q[:,2]
    x,y=np.floor((q@K.T)[:,:2]/np.maximum(.1,z)[:,None]).astype(int).T
    ids=(x>=0)&(x<480)&(y>=0)&(y<320)&(z>.5)&(z<80)&(abs(raws-i)>=5)
    v=np.full(480*320,np.inf)
    np.minimum.at(v,y[ids]*480+x[ids],z[ids])
    return v

def identify(raw,track,args,ix,direct,road,P):
    # Check the cached optical depth against raw same-frame lidar returns
    # with the exact K and Tr_velo_to_cam_0 used by the old loader.
    suffix=f'0065{raw:03}'
    base=R/'inputs'
    obsfile=Path(args['editable_observations'])/f'observations/{raw:03}.json'
    posefile=base/'pose'/(suffix+'.txt')
    calibfile=base/'calib'/(suffix+'.txt')
    ptsfile=base/'velodyne'/(suffix+'.bin')
    obs=read(obsfile)
    assert obs['raw']==raw
    ego=np.loadtxt(posefile)
    assert np.allclose(ego,np.array(obs['ego_world']).reshape(4,4),rtol=0,atol=1e-7)
    box,=[b for b in obs['boxes'] if b['track']==track]
    tr=np.linalg.inv(np.array(box['world_from_actor']).reshape(4,4))@ego
    half=np.array(box['dimensions'])/2
    extr=np.eye(4)
    c={s.split(':')[0]:np.fromstring(s.split(':')[1],sep=' ') for s in calibfile.read_text().splitlines() if ':' in s}
    extr[:3]=c['Tr_velo_to_cam_0'].reshape(3,4)
    K=np.diag([.25,.25,1])@c['P0'].reshape(3,4)[:,:3]
    assert np.allclose(K,P,rtol=0,atol=5e-5)
    raw_xyz=np.fromfile(ptsfile,dtype='f').reshape(-1,6)[:,:3]
    q=raw_xyz@extr[:3,:3].T+extr[:3,3]
    z=q[:,2]
    x,y=np.floor((q@K.T)[:,:2]/np.maximum(.1,z)[:,None]).astype(int).T
    ids=np.flatnonzero((x>=0)&(x<480)&(y>=0)&(y<320)&(z>.5)&(z<80))
    uv=y[ids]*480+x[ids]
    local=raw_xyz[ids]@tr[:3,:3].T+tr[:3,3]
    body=(abs(local)<=half).all(1)
    above=body&(local[:,2]>-half[2]+args['editable_contact_band_m'])
    likely=box.get('measured_lidar_points',0)>=5 and box['official_FRONT_visible']
    # Multiple returns can map to a pixel. Only an in-box return reproducing
    # the cached depth may authorize a penalty. Any non-a3 obstacle in a
    # 3x3 footprint before the road lower boundary vetoes it.
    replay=np.full(320*480,np.inf);other=replay.copy()
    np.minimum.at(replay,uv[above],abs(z[ids][above]-direct[uv[above]]))
    np.minimum.at(other,uv[~body],z[ids][~body])
    other=cv2.erode(other.reshape(320,480),np.ones((3,3),'B')).ravel()
    other_box=np.zeros(len(ids),bool)
    for b in obs['boxes']:
        if b['track']==track:continue
        t=np.linalg.inv(np.array(b['world_from_actor']).reshape(4,4))@ego
        other_box|=(abs(raw_xyz[ids]@t[:3,:3].T+t[:3,3])<=np.array(b['dimensions'])/2).all(1)
    duplicate=np.zeros(len(replay),bool)
    duplicate[uv[other_box]]=True
    good=likely&(replay[ix]<=1.e-4)&~duplicate[ix]
    clear=other[ix]>=road-tol(road)
    digest=hashlib.sha256(''.join(sha(p) for p in (obsfile,posefile,calibfile,ptsfile)).encode()).hexdigest()
    return good,clear,replay[ix],digest

def main():
    assert __debug__
    pin_file=OLD/'records/front_candidate.json'
    assert sha(pin_file)=='d2791f2ad1ae676b75db0194671635c09b3a957a659cf8ca62ad81ca9c9168e2'
    ref=read(pin_file)
    assert ref['source']==sha(OLD/'front_candidate.py')
    assert sha(SPL/'pixel.py')=='9db2c812ba0e99bcdcce9ae8a2c4c2030c5b3be2788b095ed0efde86f927e2e5'
    sys.path.insert(0,str(SPL))
    import pixel
    assert sha(R/'config_C.json')=='285304815b739942e77794f3516aa8e3299b63e44ee9aacb23787f1b2b5d1f53'
    args=read(R/'config_C.json')
    assert args['editable_contact_band_m']==.2
    candidates=ROOT/'scene065_edit_20261213/candidates.json'
    roster=R/'evidence/actor_roster.json'
    assert sha(candidates)=='e6f26d43c74b1c50fa0b94be21f2fe8b97d015d942547ccd6d994002ce836e80'
    assert sha(roster)=='f217eeb4d09d2f9a05b5d60dac0cacc496b50d90db0acb1e5c084a430399d7db'
    track=read(roster)['4']
    assert track==read(candidates)['aliases']['a3']=='FDoqPvKui7wiOzIdTqqYiw'
    world=W/'s1_a3_visibility_20261225/world_support.npz'
    mfile=R/'inputs/transform_matrix.txt'
    roadmap=R/'cache/road_map.npz'
    assert sha(world)==ref['world'] and sha(mfile)==ref['transform'] and sha(roadmap)==ref['map']
    with np.load(world) as h:xyz,raws=h['xyz'],h['raws']
    assert set(np.unique(raws))==set(TRAIN)
    M=np.loadtxt(mfile)
    with np.load(roadmap) as h:scale=float(h['scale']);road=h['xyz'].astype(float)
    assert np.allclose(np.linalg.norm(M[:3,:3],axis=0),scale)
    assert abs(scale*args['editable_raster_unit_scale']-1)<1.e-7
    wp=(xyz@M[:3,:3].T+M[:3,3])/scale
    digest=hashlib.sha256()
    gates=[];times=[]
    for i in TRAIN:
        pc=R/f'cache/camera_{i:03}.npz';rt=R/f'cache/road_target_{i:03}.npz'
        digest.update((sha(rt)+sha(pc)).encode())
        with np.load(pc) as cam:
            assert int(cam['raw'])==i
            pts=other_static(cam,scale)
            gates.append(pts);times.append(np.full(len(pts),i,dtype='i2'))
    assert digest.hexdigest()==ref['cache']
    static_xyz=np.vstack(gates);static_raw=np.concatenate(times)
    del gates,times
    rows={};data=[]
    for i in TRAIN:
        pc=R/f'cache/camera_{i:03}.npz';rt=R/f'cache/road_target_{i:03}.npz'
        with np.load(pc) as cam,np.load(rt) as target:
            mask=cam['accepted_labels']==4
            core=cv2.erode(mask.astype('B'),np.ones((5,5),'B'))>0
            if not core.any():
                assert str(i) not in ref['rows']
                continue
            hidden=np.zeros_like(mask)
            x,y=target['xy'][target['hidden']].T
            hidden[y,x]=True
            legacy=np.zeros(mask.shape)
            mat=cam['w2c'].astype(float);P=cam['k'].astype(float)
            legacy[y,x]=(road[target['ids'][target['hidden']]]@mat[2,:3]+mat[2,3])/scale
            mat[:3,3]/=scale
            direct=cam['depth'][0]/scale
        C=np.eye(4);C[:3,:3]=mat[:3,:3].T;C[:3,3]=np.linalg.solve(mat[:3,:3],-mat[:3,3])
        near,med=pixel.targets(wp,raws,i,dict(T_source_world_from_camera=C,K=P),0.)
        stable=core&(med>0)&(near>0)&(abs(near-med)<=tol(med))
        initial=stable&(direct>0)&((med-direct)>tol(direct))
        refrow=ref['rows'][str(i)]
        assert n(initial)==refrow['confirmed_gap'] and n(stable)==refrow['stable']
        ix=np.flatnonzero(initial)
        z=med.ravel()[ix];obs=direct.ravel()[ix]
        body,clear,err,check=identify(i,track,args,ix,direct.ravel(),z,P)
        separated=(z-obs)>tol(z)
        old=(~hidden|(abs(med-legacy)<=tol(med))).ravel()[ix]
        foreground=static_veto(static_xyz,static_raw,i,mat,P)
        veto=foreground[ix]<(z-tol(z))
        keep=body&separated&clear&old&~veto
        hit=ix[keep]
        row=dict(core=n(core),stable=n(stable),candidates=len(ix),in_body=n(body),
            separated=n(body&separated),unobstructed=n(body&separated&clear),
            compatible=n(body&separated&clear&old),retained=len(hit),
            conflicting_return=n(veto),legacy_overlap=n(hidden.ravel()[hit]),
            source_sha=check,replay_error_m=float(err[keep].max(initial=0)))
        rows[str(i)]=row
        if len(hit):data.append(np.column_stack((np.full(len(hit),i),hit,z[keep],obs[keep])))
        if len(rows)%10==0:print(i,row['candidates'],row['retained'],flush=True)
    totals={k:sum(r[k] for r in rows.values()) for k in next(iter(rows.values())) if k not in ('replay_error_m','source_sha')}
    totals['active']=sum(r['retained']>0 for r in rows.values())
    assert totals['candidates']==7558 and totals['stable']==41956 and totals['retained']>0
    a=np.vstack(data).astype('f')
    assert len(a)==totals['retained'] and np.isfinite(a).all()
    assert (a[:,2]-a[:,3]>tol(a[:,2])).all()
    OUT.mkdir(exist_ok=True,parents=True)
    buf=io.BytesIO()
    np.save(buf,a,allow_pickle=False)
    immutable(OUT/'train.npy',buf.getvalue())
    report=dict(source=sha(Path(__file__)),candidate_sha=sha(pin_file),target_sha=sha(OUT/'train.npy'),
        track=track,actor='a3',label=4,camera='CAM_FRONT',grid='legacy S1 training camera',
        columns=['raw','flat_pixel','road_OpticalZ_m','verified_a3_OpticalZ_m'],
        train_times=len(TRAIN),held_times=0,source_cache_sha=ref['cache'],world_sha=ref['world'],
        scale=scale,static_veto_points=len(static_raw),totals=totals,rows=rows)
    immutable(HERE/'targets.json',(json.dumps(report,allow_nan=False,indent=1)+'\n').encode())
    print('PASS',totals,sha(HERE/'targets.json'))
if __name__=='__main__':main()
