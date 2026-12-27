"""Cache TOP first- and second-return evidence for S1 training times in the original Waymo world."""
import hashlib,json,os,sys,struct,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from waymo_open_dataset import dataset_pb2 as pb

W=Path('/root/autodl-tmp/_wsjob')
A=Path(__file__).resolve().parent
G=W/A.parent.name/'lidar'
C=G/'top'
ANCHOR=np.array([2288.,1367.,-18.6])
SOURCE='286c3b2f627234a85a67005589b577bf4358e9a6a947aef2c42587807d1a1912'
TRAIN=[i for i in range(199) if i%5!=4]
old=W/'s1_multiview_a9_20261204'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def save(p,obj):
    b=p.with_suffix('.json.tmp')
    b.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
    os.replace(b,p)
assert sha(old/'code/fast_matrix.py')=='c31fe4892d69cf1cdb2cc9106701fc260163a783ca86e493f8f6593813187ee3'
sys.path.insert(0,str(old/'code'))
from fast_matrix import matrix
sys.path.pop(0)
def pose(p):return np.asarray(p.transform).reshape(4,4)

def sweep(frame,i):
    top=next(l for l in frame.lasers if l.name==1)
    cal=next(l for l in frame.context.laser_calibrations if l.name==1)
    ret=matrix(top.ri_return1.range_image_compressed,pb)
    second=matrix(top.ri_return2.range_image_compressed,pb)
    poses=matrix(top.ri_return1.range_image_pose_compressed,pb)
    h,w=ret.shape[:2]
    assert h==64 and w==2650 and second.shape==ret.shape and poses.shape==(h,w,6)
    y,x=np.nonzero((ret[:,:,0]>0)|(second[:,:,0]>0))
    M=pose(cal.extrinsic)
    el=np.array(cal.beam_inclinations)[::-1][y]
    az=np.pi*(1-(2*x+1)/w)-np.arctan2(M[1,0],M[0,0])
    xyz=np.c_[np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)]
    p=poses[y,x]
    rot=Rotation.from_euler('xyz',p[:,:3])
    origin=rot.apply(M[:3,3])+p[:,3:]-ANCHOR
    unit=rot.apply(xyz@M[:3,:3].T)
    assert np.max(np.abs(np.linalg.norm(unit,axis=1)-1))<1e-6
    r=ret[y,x,0]; r2=second[y,x,0]
    allow=(ret[y,x,3]<0)&(r>0)
    if i==0:
        ref=rot.apply((xyz*r[:,None])@M[:3,:3].T+M[:3,3])+p[:,3:]
        assert np.max(abs(ref-(origin+ANCHOR+unit*r[:,None])))<1e-7
    boxes=[]
    for lab in frame.laser_labels:
        if lab.type not in (1,2,4):continue
        b=lab.box
        speed=np.hypot(lab.metadata.speed_x,lab.metadata.speed_y)
        boxes.append([b.center_x,b.center_y,b.center_z,b.heading,b.length,b.width,b.height,speed])
    ego=pose(frame.pose).copy()
    ego[:3,3]-=ANCHOR
    dst=C/f'{i:03}.npz'
    np.savez(dst,origin=origin.astype('f'),unit=unit.astype('f'),r=r,r2=r2,allow=allow,beam=(y*w+x).astype('i'),
        boxes=np.array(boxes).reshape(-1,8),ego=ego)
    return dict(raw=i,sha=sha(dst),first=int((r>0).sum()),second=int((r2>0).sum()),allowed=int(allow.sum()),boxes=len(boxes))
def main():
    assert not Path('/dev/nvidia0').exists()
    C.mkdir(exist_ok=True)
    p=Path(read(old/'data/receipt.json')['source'])
    h=hashlib.sha256(); t=time.monotonic()
    stats=[]
    with p.open('rb') as f:
        for i in range(199):
            header=f.read(12)
            n=struct.unpack('<QI',header)[0]
            buf=f.read(n+4);h.update(header);h.update(buf)
            if i not in TRAIN:continue
            frame=pb.Frame.FromString(buf[:-4])
            assert frame.context.name=='15021599536622641101_556_150_576_150'
            stats.append(sweep(frame,i))
            if i%20==0:print(i,stats[-1],round(time.monotonic()-t,2),flush=True)
        assert not f.read()
    assert len(stats)==160 and h.hexdigest()==SOURCE
    save(G/'sweeps.json',dict(source=SOURCE,anchor=ANCHOR.tolist(),extract=sha(__file__),frames=stats,seconds=time.monotonic()-t))
    print('PASS',len(stats),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':main()
