"""Read an individual WOD file at the server. Frames are record indices, starting at zero."""
from pathlib import Path
import argparse, hashlib, json, struct, math
import numpy as np

TRAIN = '14276116893664145886_1785_080_1805_080'
PIN = 'a0bd944830bae8a8878040501b69336b19d7c984129ce7989a0f17f5568050f4'
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def frames(src):
    from waymo_open_dataset import dataset_pb2 as pb
    with src.open('rb') as f:
        while True:
            header=f.read(12)
            if not header:break
            n,_=struct.unpack('<QI',header)
            assert 0<n<64000000
            buf=f.read(n)
            assert len(buf)==n and len(f.read(4))==4
            yield pb.Frame.FromString(buf)

def parse(src,stage):
    h=digest(src)
    data=[]
    for i,m in enumerate(frames(src)):
        ctx=m.context.name
        if not i:
            if ctx==TRAIN:assert h==PIN
            origin=np.linalg.inv(np.array(m.pose.transform).reshape(4,4))
            init=ctx
        assert ctx==init
        T=origin @ np.array(m.pose.transform).reshape(4,4)
        angle=math.atan2(T[1,0],T[0,0])
        labels={}
        for obj in m.laser_labels:
            if obj.type not in (1,2,4):continue
            b=obj.box
            pos=T @ [b.center_x,b.center_y,b.center_z,1.]
            labels[obj.id]=dict(kind=int(obj.type),box=[*pos[:3],angle+b.heading,b.length,b.width,b.height],
                xy=[b.center_x,b.center_y],points=obj.num_lidar_points_in_box,views={})
        cam={}
        for group in m.camera_labels:
            c=int(group.name)
            if c not in (1,2,3):continue
            cam[c]=[]
            for a in group.labels:
                b=a.box
                rect=[b.center_x-b.length/2,b.center_y-b.width/2,b.center_x+b.length/2,b.center_y+b.width/2]
                ref=a.association.laser_object_id
                if ref in labels and a.type==labels[ref]['kind']:labels[ref]['views'][c]=rect
                cam[c].append([a.type,ref,rect])
        data.append(dict(raw=i,us=m.timestamp_micros,pose=[*T[:3,3],angle],objects=labels,camera=cam,
           images={a.name:[len(a.image),a.pose_timestamp] for a in m.images if a.name in (1,2,3)}))
    assert len(data)>100 and all(len(r['images'])==3 for r in data)
    out=dict(context=init,sha256=h,frames=data)
    stage.mkdir(exist_ok=True)
    (stage/'tracks.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
    print(init,len(data),h)
    for r in data[::10]:
        print(r['raw'], np.round(r['pose'],2), ' '.join('%s:%+.1f,%+.1f'%(k[:4],*o['xy']) for k,o in r['objects'].items() if o['kind']==2 and 0<o['xy'][0]<50 and abs(o['xy'][1])<12))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('stage',type=Path)
    a=ap.parse_args()
    parse(a.source,a.stage)
