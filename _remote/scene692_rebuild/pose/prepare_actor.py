"""Create 692 actor coordinates and associated rectified training crops on the CPU."""
import sys,json
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot

ROOT=Path(__file__).resolve().parent
E=ROOT.parents[1]/'ego692_e2e_20261220'
sys.path.insert(0,str(E))
from lidar692 import records, OPT, SOURCE, CAMERAS, sha
TARGET='9tWcSOmR5vZDNsHHEMTrJA'
STAGES={'four':[70,80,90,96],'clip':list(range(80,97)), 'all':list(range(198))}
N=198
HEIGHT=1.7

def put(path,data):
    if not path.exists():
        with path.open('xb') as f:f.write(data)
    if path.read_bytes()!=data:raise ValueError(f'Changed artifact {path}')

def dump(path,x):
    put(path,(json.dumps(x,indent=2,allow_nan=False)+'\n').encode())

def T(x):
    return np.asarray(x.transform,np.float64).reshape(4,4)

def Rz(heading):
    return Rot.from_euler('z',heading).as_matrix()

def actor(frame,box):
    centers=T(frame.pose)@np.array([box.center_x,box.center_y,box.center_z,1.])
    rot=T(frame.pose)[:3,:3]@Rz(box.heading)
    out=np.eye(4)
    out[:3,3]=centers[:3]
    out[:3,:3]=Rz(np.arctan2(rot[1,0],rot[0,0]))
    return out

def rect(box,K,d):
    x,y=box.center_x,box.center_y
    a,b=box.length/2,box.width/2
    corners=np.array([[x-a,y-b],[x+a,y-b],[x+a,y+b],[x-a,y+b],[x-a,y-b]])
    corners=np.linspace(corners[:-1],corners[1:],21).reshape(-1,1,2)
    xy=cv2.undistortPoints(corners,K,d,P=K).reshape(-1,2)
    return np.r_[xy.min(0),xy.max(0)]

def main():
    cv2.setNumThreads(1)
    out=ROOT/'inputs'
    out.mkdir(exist_ok=True)
    selected=[i for i in range(N) if i%5!=4]
    world=np.tile(np.eye(4),(N,1,1))
    train=np.zeros(N,bool)
    counting={name:dict(projected=0,linked=0,crops=0) for name in CAMERAS.values()}
    candidates=[]
    report=[]
    scans=[]
    origin=None
    for n,m in records(E/'scene.tfrecord',selected):
        assert n%5!=4
        if origin is None:
            assert n==0
            origin=T(m.pose)
        person,=[b for b in m.laser_labels if b.id==TARGET]
        assert person.type==2 and abs(person.box.height-HEIGHT)<1e-4
        train[n]=True
        world[n]=actor(m,person.box)
        views={b.name:b for b in m.images}
        links={c.name:a for c in m.camera_labels for a in c.labels if a.association.laser_object_id==TARGET and a.type==2}
        row=dict(raw=n,points=person.num_lidar_points_in_box,views={})
        scans.append(person.num_lidar_points_in_box)
        best=None
        for c in m.context.camera_calibrations:
            if c.name not in CAMERAS:continue
            name=CAMERAS[c.name]
            img=views[c.name]
            syn=person.most_visible_camera_name==name and person.HasField('camera_synced_box')
            local=actor(m,person.camera_synced_box) if syn else world[n]
            ext=OPT@np.linalg.inv(T(c.extrinsic))@np.linalg.inv(T(img.pose))
            fx,fy,cx,cy,*dist=c.intrinsic
            K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
            d=np.asarray(dist)
            mat=K@ext[:3]@local
            hit=mat[2,3]>1
            if hit:
                ctr=mat[:2,3]/mat[2,3]
                hit=0<=ctr[0]<c.width and 0<=ctr[1]<c.height
            v=dict(center_in_frame=bool(hit),linked=c.name in links)
            row['views'][name]=v
            if hit:
                counting[name]['projected']+=1
                v['center_px']=np.round(ctr,2).tolist()
            if c.name not in links:continue
            counting[name]['linked']+=1
            target=rect(links[c.name].box,K,d)
            v['rectified_xyxy']=target.round(2).tolist()
            if not hit:continue
            ends=np.array([[0,0,-HEIGHT*.5,1],[0,0,HEIGHT*.5,1]])@mat.T
            h=float(np.ptp(ends[:,1]/ends[:,2]))
            visible_fraction=(target[3]-target[1])/h
            v['body_height_px']=round(h,3)
            v['box_fraction']=round(float(visible_fraction),3)
            quality=min(visible_fraction,1)*h
            if h<22 or visible_fraction<.48 or (best and quality<=best[0]):continue
            best=(quality,name,syn,img,K,d,ctr,h,mat,target)
        report.append(row)
        if best is None:continue
        _,name,syn,img,K,d,ctr,h,mat,target=best
        counting[name]['crops']+=1
        row['selected']=name
        radius=round(h*1.35)
        x,y=np.maximum(np.rint(ctr).astype(int)-radius,0)
        rgb=cv2.imdecode(np.frombuffer(img.image,np.uint8),cv2.IMREAD_COLOR)
        w,ht=np.minimum(np.rint(ctr).astype(int)+radius,rgb.shape[1::-1])-[x,y]
        new=K.copy()
        new[:2,2]-=[x,y]
        mx,my=cv2.initUndistortRectifyMap(K,d,None,new,(w,ht),cv2.CV_32FC1)
        crop=cv2.remap(rgb,mx,my,cv2.INTER_LINEAR)
        ok,data=cv2.imencode('.png',crop,[cv2.IMWRITE_PNG_COMPRESSION,1])
        assert ok
        path=out/f'{n:03d}.png'
        put(path,data.tobytes())
        candidates.append(dict(raw=n,camera=name,camera_synced_box=syn,center=ctr.tolist(),height=h,
                               origin=[int(x),int(y)],projection=mat.tolist(),box=target.tolist(),sha=sha(path)))
        if n%20==0:print(n,counting,flush=True)
    assert train.sum()==159 and not train[4::5].any()
    held=~train
    assert ((np.flatnonzero(held)%5)==4).all()
    for i in np.flatnonzero(held):
        assert train[i-1] and train[i+1]
        world[i,:3,3]=(world[i-1,:3,3]+world[i+1,:3,3])*.5
        f=world[i-1,:2,0]+world[i+1,:2,0]
        world[i,:3,:3]=Rz(np.arctan2(f[1],f[0]))
    np.savez(ROOT/'poses.npz',T_source_actor=world,present=np.ones(N,bool),measured=train,
             T_source_ego0=origin,height=HEIGHT)
    dump(ROOT/'inputs.json',dict(source=SOURCE,target=TARGET,candidates=candidates))
    dump(ROOT/'cameras.json',dict(source=SOURCE,target=TARGET,calibration='native rectified 1920x1280, exposure pose',
         root='Waymo world XYZ and yaw about gravity, training box centre; validation raw%5==4 interpolated only',
         heldout_inputs=0,train=int(train.sum()),interpolated=int(held.sum()),height=HEIGHT,counts=counting,
         poses_sha=sha(ROOT/'poses.npz'),inputs_sha=sha(ROOT/'inputs.json'),script_sha=sha(Path(__file__)),
         train_lidar_box_count_min_median_max=np.percentile(scans,[0,50,100]).tolist(),frames=report))

if __name__=='__main__':main()

