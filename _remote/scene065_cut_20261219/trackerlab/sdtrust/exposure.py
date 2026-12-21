"""Isolate exposure extrinsics. Images, image order, reference timestamp and vehicle history are fixed."""
import copy,struct,json,hashlib,sys,os
from pathlib import Path
D=Path(__file__).resolve().parent;J=D.parents[1];T=D.parent
def prepare():
    import dynamics
    import numpy as np
    import world as w
    record=w.read(dynamics.SOURCE/'receipt.json')
    sc=w.Scene();h=hashlib.sha256();poses={}
    with open(record['record'],'rb') as f:
        for i in range(199):
            header=f.read(12)
            raw=f.read(struct.unpack('<Q',header[:8])[0]);h.update(header);h.update(raw);h.update(f.read(4))
            if i%5 or i>75:continue
            frame=dynamics.pb.Frame.FromString(raw)
            E=sc.poses[i];poses[str(i)]={}
            for cam in frame.images:
                if not 1<=cam.name<=3:continue
                P=np.asarray(cam.pose.transform).reshape(4,4).copy()
                q=frame.map_pose_offset
                P[:3,3]+=[q.x,q.y,q.z]
                key=('front','front_left','front_right')[cam.name-1]
                poses[str(i)][key]=(E@np.linalg.inv(P)).tolist()
    assert h.hexdigest()==record['record_sha256']
    w.write(D/'state/pose_delta.json',dict(record=h.hexdigest(),delta=poses))
def sample():
    from layers import real,runtime,torch,np,sha,save,infer
    folder=Path(sys.argv[3]);folder.mkdir()
    poses=json.loads((D/'state/pose_delta.json').read_bytes())
    assert torch.cuda.mem_get_info()[0]>3000*2**20
    p=runtime.Policy('sd','cuda')
    torch.cuda.set_per_process_memory_fraction(1936*2**20/torch.cuda.get_device_properties(0).total_memory)
    f=real.frames(0)[:16];result=[];count=0
    def step(z,sync):
        nonlocal count
        frame=copy.deepcopy(z)
        if sync:
            for k,cam in frame['rig'].items():
                cam['T_map_camera']=(np.asarray(poses['delta'][str(frame['raw'])][k])@cam['T_map_camera']).tolist()
        x,r=p.sd.parse(frame,'real',f[0],p.rear)
        y=infer(p,x,r);count+=1
        return dict(plan=y['plan'],image=y['image'],speed=y['v_pred'])
    for mode in ('current','repeat','rig_sync'):
        p.reset()
        for i,z in enumerate(f):
            probe=mode=='current' and z['raw'] in [10,25,40,50]
            if probe:before=p.snapshot()
            row=step(z,mode=='rig_sync')
            if mode=='current':result.append(dict(raw=z['raw'],current=row))
            else:
                assert row['image']==result[i]['current']['image']
                result[i][mode]=row
            if probe:
                after=p.snapshot()
                for variant in ('same','change'):
                    p.restore(before)
                    isolated=step(z,variant=='change')
                    assert isolated['image']==row['image']
                    result[i][variant]=isolated
                p.restore(after)
            print(mode,z['raw'],count,flush=True)
    save(folder/'done.json',dict(weight=p.weight,calls=count,record=poses['record'],code=sha(Path(__file__)),rows=result))
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:sample()
