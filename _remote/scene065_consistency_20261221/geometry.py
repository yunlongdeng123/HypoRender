"""Scene 065. Shared first-return samples, independent of any evaluated RGB."""
import hashlib, io, json, os, struct, sys, zlib
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from waymo_open_dataset import dataset_pb2 as pb

cv2.setNumThreads(1)
A = Path(__file__).resolve().parent
W = Path('/root/autodl-tmp/_wsjob')
D = W / A.name
B = W / 'S1_front3_recam199_20261211/recam'
S = W / 's1_multiview_a9_20261204'
CAM = {1:'CAM_FRONT', 2:'CAM_FRONT_LEFT', 3:'CAM_FRONT_RIGHT'}
SIDES = {2:'LF', 3:'FR'}
FOUR = [45,78,118,145]
SETS = dict(four=FOUR, clip=list(range(39,52)), all=list(range(199)))
SOURCE = '286c3b2f627234a85a67005589b577bf4358e9a6a947aef2c42587807d1a1912'
def require(ok, why):
    if not ok:
        raise ValueError(why)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def check(p, pin=None):
    b = Path(p).read_bytes()
    require(pin is None or sha(b)==pin, f'file digest {p}')
    return b

def read(p, pin=None):
    return json.loads(check(p,pin))

def save(p, obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.part')
    temp.write_text(json.dumps(obj, allow_nan=False, indent=1)+'\n')
    temp.replace(p)

def dependency(d, name, pin):
    check(d/(name+'.py'),pin)
    sys.path.insert(0,str(d))
    m=__import__(name)
    sys.path.pop(0)
    return m

fast=dependency(S/'code','fast_matrix','c31fe4892d69cf1cdb2cc9106701fc260163a783ca86e493f8f6593813187ee3')
lidar=dependency(A.parent/'ego692_e2e_20261220','lidar692','716daa7486b3e425e65385d3ddf2a7848771d39143595b16def31b59925f5382')
keep=dependency(A.parent/'scene065_nvs_20261218/driving','keep_probe','442ab158b0ff59d3a281b74f4bdf3ebe65db0a31dee0462f04900430a8ad837e')

VIEWS=W/'S1_full_scene_retrain_20261206/prepared/views.json'
V={(v['raw'],v['camera']):v for v in read(VIEWS,'193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4')}
owners=read(W/'hugsim_alignment_20261206/data/actor_mapping.json','5c2e1e3c9f84fa0f2513703f595a6857b667577a099cd433c63d98e2a4527fb1')['track_to_owner']
candidates=read(W/'scene065_edit_20261213/metric/candidates.json')
require(sha(json.dumps(candidates,sort_keys=True,separators=(',',':')).encode())=='c77cb365ac601f84abeac68e127c2a37d14b69d05fcd6d65650109869e44aff8','candidate table')
aliases={owners[t]:a for a,t in candidates['aliases'].items() if t in owners}

def support(v,k):
    b=check(v[k],v['input_sha256'][k])
    if k=='semantic':
        a=np.load(io.BytesIO(b),allow_pickle=False)
    else:
        a=cv2.imdecode(np.frombuffer(b,np.uint8),-1)
    require(a.shape==(320,480),k)
    return a

def returns(frame, test):
    top=next(l for l in frame.lasers if l.name==1).ri_return1
    cal=next(l for l in frame.context.laser_calibrations if l.name==1)
    rng=fast.matrix(top.range_image_compressed,pb)
    poses=fast.matrix(top.range_image_pose_compressed,pb)
    if test:
        for blob,m in [(top.range_image_compressed,rng),(top.range_image_pose_compressed,poses)]:
            require(np.array_equal(m,lidar.matrix(blob).astype('f')),'float decode')
    cp=lidar.matrix(top.camera_projection_compressed,pb.MatrixInt32).reshape(*rng.shape[:2],2,3)
    y,x=np.nonzero((rng[:,:,0]>0)&(rng[:,:,3]<0)&np.isin(cp[:,:,:,0],[1,2,3]).any(-1))
    h,w=rng.shape[:2]
    M=lidar.pose(cal.extrinsic)
    el=np.array(cal.beam_inclinations)[::-1][y]
    az=np.pi*(1-(2*x+1)/w)-np.arctan2(M[1,0],M[0,0])
    r=rng[y,x,0]
    xyz=np.c_[np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)]*r[:,None]
    p=poses[y,x]
    world=Rotation.from_euler('xyz',p[:,:3]).apply(lidar.apply(M,xyz))+p[:,3:]
    return world, cp[y,x], y*w+x, .1*(x+.5)/w

def moving(frame,xyz):
    ego=lidar.apply(np.linalg.inv(lidar.pose(frame.pose)),xyz)
    speed=np.zeros_like(ego)
    ids=np.zeros(len(ego),dtype=int)
    for lab in frame.laser_labels:
        n=owners.get(lab.id)
        if n is None or lab.type!=1:
            continue
        b=lab.box
        delta=ego-[b.center_x,b.center_y,b.center_z]
        local=Rotation.from_euler('z',-b.heading).apply(delta)
        hit=(np.abs(local)<np.array([b.length,b.width,b.height])/2+.15).all(1)
        ids[hit]=np.where(ids[hit]==0,n,-1)
        speed[hit]=[lab.metadata.speed_x,lab.metadata.speed_y,0.]
    return ids,speed@lidar.pose(frame.pose)[:3,:3].T

def project(raw, frame, c, xyz, cp, sweep_t, velocity):
    v=V[raw,CAM[c.name]]
    im=next(im for im in frame.images if im.name==c.name)
    require(im.pose_timestamp==v['timestamp_s'] and frame.timestamp_micros==v['frame_timestamp_us'],'exposure')
    view=lidar.OPT @ np.linalg.inv(lidar.pose(c.extrinsic)) @ np.linalg.inv(lidar.pose(im.pose))
    require(np.max(abs(np.linalg.inv(view)-v['T_source_world_from_camera']))<1e-7,'pose')
    fx,fy,cx,cy,*dist=c.intrinsic
    native=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    K=np.array(v['K'])
    require(np.allclose(np.diag([480/c.width,320/c.height,1])@native,K,rtol=0,atol=1e-7),'rectified K')
    idx,slot=np.nonzero(cp[:,:,0]==c.name)
    idx,first=np.unique(idx,return_index=True)
    observed=cp[idx,slot[first],1:].astype('d')
    # Invert precisely the Brown remap used by prepare_views.py at native resolution.
    uv=cv2.undistortPoints(observed[:,None],native,np.array(dist),P=K)[:,0]
    optical=lidar.apply(view,xyz[idx])
    rolled=lidar.rolling_shutter(c,im,optical,view,uv,K,native,dist)
    def err(vec):
        return np.linalg.norm(uv-(vec@K.T)[:,:2]/vec[:,2:],axis=1)
    err0,err1=err(optical),err(rolled)
    # CP labels assume static world points. Add only the change from moving
    # each measured surface point between the scan and the camera readout.
    require(c.rolling_shutter_direction==pb.CameraCalibration.RIGHT_TO_LEFT,'readout direction')
    edge=np.array([[0.,c.height/2],[c.width,c.height/2]])
    e=cv2.undistortPoints(edge[:,None],native,np.array(dist),P=K)[:,0]
    readout=im.camera_readout_done_time-im.camera_trigger_time-im.shutter
    native_uv=uv.copy()
    q=rolled.copy()
    moving_ids=np.nonzero(np.linalg.norm(velocity[idx],axis=1)>.01)[0]
    if len(moving_ids):
        mi=moving_ids
        def pinhole(vec):
            return (vec@K.T)[:,:2]/vec[:,2:]
        u0=pinhole(rolled[mi])
        for _ in range(3):
            frac=1-native[0,2]/c.width-(uv[mi,0]-K[0,2])/(e[1,0]-e[0,0])
            dt=im.camera_trigger_time-frame.timestamp_micros*1.e-6+im.shutter/2+frac*readout-sweep_t[idx[mi]]
            displaced=optical[mi]+(velocity[idx[mi]]@view[:3,:3].T)*dt[:,None]
            q[mi]=lidar.rolling_shutter(c,im,displaced,view,uv[mi],K,native,dist)
            uv[mi]=native_uv[mi]+pinhole(q[mi])-u0
    z=q[:,2]
    pix=np.floor(uv+.5).astype(int)
    tx,ty=pix.T
    canvas=(uv+.5)*[832/480,555/320]-[.5,38.5]
    good=(tx>=1)&(tx<479)&(ty>=1)&(ty<319)&(z>1)&(z<80)
    good&=((canvas>=1)&(canvas<[831,479])).all(1)
    uncorrected=(native_uv+.5)*[832/480,555/320]-[.5,38.5]
    good&=((uncorrected>=1)&(uncorrected<[831,479])).all(1)
    rawuv=np.zeros((len(xyz),2),'f')
    rawuv[idx[good]]=uncorrected[good]
    idx,tx,ty,z,canvas,err0,err1=[a[good] for a in (idx,tx,ty,z,canvas,err0,err1)]
    require(np.median(err1)<1.0,('rolling projection',raw,c.name,np.median(err1)))
    depth=np.full((320,480),1e4,'f')
    np.minimum.at(depth,(ty,tx),z)
    kernel=np.ones((3,3),np.uint8)
    visible=(z<=cv2.erode(depth,kernel)[ty,tx]+.15+.025*z)&(err1<1.25)
    visible&=cv2.erode(support(v,'valid'),kernel)[ty,tx]>0
    seg=support(v,'semantic')
    owner=support(v,'instance')
    # Class supports are original observations, never computed on generated images.
    sta=(owner==0)&(seg<10)
    car=np.isin(seg,np.arange(13,19))&np.isin(owner,list(aliases))
    label=np.full(len(xyz),-2,'i')
    label[idx]=np.where(visible,np.where(sta[ty,tx],0,np.where(car[ty,tx],owner[ty,tx],-1)),-1)
    core=np.zeros(len(xyz),bool)
    core[idx]=((cv2.erode(sta.astype('B'),kernel)|cv2.erode(car.astype('B'),kernel))[ty,tx]>0)
    out=np.zeros((len(xyz),2),'f')
    out[idx]=canvas
    return out,label,core,rawuv,dict(total=int(len(idx)),p50_px=float(np.median(err1)),p95_px=float(np.percentile(err1,95)),central_p50_px=float(np.median(err0)))

def measure(raw,frame):
    require(frame.context.name==candidates['context_id'],'wrong segment')
    xyz,cp,beam,t=returns(frame,raw==0)
    owner,vel=moving(frame,xyz)
    cams={c.name:project(raw,frame,c,xyz,cp,t,vel) for c in frame.context.camera_calibrations if c.name in CAM}
    data={}
    stats={CAM[k]:cam[4] for k,cam in cams.items()}
    for side,pair in SIDES.items():
        xy,l,c,xy0,_=cams[1]
        uv,r,d,uv0,_=cams[side]
        ids=np.flatnonzero((l==r)&(l>=0)&(owner==l))
        core=c[ids]&d[ids]
        # Thin to one return per native front pixel. Prefer interior samples.
        front=np.floor((xy[ids]+[.5,38.5])/[832/480,555/320]).astype(int)
        key=front[:,1]*480+front[:,0]
        order=np.lexsort((beam[ids],~core,key))
        use=order[np.r_[True,np.diff(key[order])!=0]] if len(order) else order
        ids=ids[use]
        data[pair]=np.c_[xy[ids],uv[ids],l[ids],core[use],beam[ids],xy0[ids],uv0[ids]].astype('f')
        stats[pair]=dict(dual=int(((l!=-2)&(r!=-2)).sum()),points=len(ids),counts={aliases.get(n,'static'):int((l[ids]==n).sum()) for n in np.unique(l[ids])})
    return data,stats

def extract():
    source=Path(read(S/'data/receipt.json')['source'])
    path=D/'motion'
    path.mkdir(exist_ok=True,parents=True)
    h=hashlib.sha256()
    entries=[]
    with source.open('rb') as f:
        for i in range(199):
            header=f.read(12)
            size=struct.unpack('<QI',header)[0]
            require(0<size<64_000_000,'record')
            buf=f.read(size+4)
            h.update(header+buf)
            payload=buf[:-4]
            data,stats=measure(i,pb.Frame.FromString(payload))
            p=path/f'{i:03}.npz'
            with p.with_suffix('.part').open('wb') as file:
                np.savez(file,**data)
            p.with_suffix('.part').replace(p)
            entries.append(dict(raw=i,sha256=sha(p.read_bytes()),stats=stats))
            if i%20==0 or i in FOUR:
                print(i,stats['LF'],stats['FR'],stats[CAM[1]],flush=True)
        h.update(f.read())
    require(h.hexdigest()==SOURCE,'segment checksum')
    save(path/'index.json',dict(segment_sha256=SOURCE,script=sha(Path(__file__).read_bytes()),rows=entries))
    print('PASS 199, segment verified')

if __name__=='__main__':
    if 'probe' in sys.argv:
        with Path(read(S/'data/receipt.json')['source']).open('rb') as f:
            for raw in range(max(FOUR)+1):
                n=struct.unpack('<QI',f.read(12))[0]
                if raw in FOUR:
                    print(raw,measure(raw,pb.Frame.FromString(f.read(n)))[1],flush=True)
                    f.read(4)
                else:
                    f.seek(n+4,1)
    else:
        extract()

