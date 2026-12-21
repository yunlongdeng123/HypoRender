"""Frozen SparseDrive-S, paired log RGB or archived closed-loop sensor streams."""
import sys,os,time,contextlib,hashlib,resource
from pathlib import Path
D=Path(__file__).resolve().parent
J=D.parents[1]
T=D.parent
sys.path[:0]=[str(T/'diag'),str(J),str(T)]
import cv2, numpy as np, torch
import real,runtime,world as w
from oracle import Capture

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def archived(sc,name):
    folder=J/'work/sd_live_native'/name
    rows=w.read(folder/'rollout.json')['states']
    out=[]
    for row in rows:
        if 'plan' not in row:continue
        i=row['raw']
        path=folder/f'raw{i:03d}'/'sensor.json'
        assert sha(path)==row['sensor']['receipt']
        receipt=w.read(path)
        assert receipt['raw']==i and receipt['actors']==row['actors']
        rig={}; views={}
        for k,cam in receipt['views'].items():
            rig[k]={n:cam[n] for n in ('K','T_map_camera')}
            image=path.parent/(k+'.png')
            assert sha(image)==row['sparsedrive']['camera_sha256'][k]
            views[k]=(image,sha(image))
        x=real.triplet(views)
        assert x['bgr']==row['sparsedrive']['bgr_sha256']
        out.append(dict(raw=i,timestamp_us=receipt['timestamp_us'],speed=row['speed'],yaw_rate=row['rate'],
            T_map_ego=sc.rear(i,row['actors']['ego']).tolist(),rig=rig,variants={name:x}))
    return out

def isotropic(frames,arm,root):
    # Same width as production, continuous pixel-centre mapping with centered crop.
    import copy
    frames=copy.deepcopy(frames)
    a=1600/480
    b=(900-a*320)/2
    A=np.array([[a,0,(a-1)/2],[0,a,(a-1)/2+b],[0,0,1.]])
    for f in frames:
        out={}
        for name,v in f['variants'][arm]['views'].items():
            p=J/v['path']
            assert sha(p)==v['sha256']
            im=cv2.imread(str(p))
            assert im.shape==(320,480,3)
            rgb=cv2.warpAffine(im,A[:2],(1600,900),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            dest=root/f"{f['raw']:03d}_{name}.png"
            assert cv2.imwrite(str(dest),rgb,[cv2.IMWRITE_PNG_COMPRESSION,1])
            f['rig'][name]['K']=(A@f['rig'][name]['K']).tolist()
            out[name]=(dest,sha(dest))
        h=hashlib.sha256()
        views={}
        for k in real.CV_ORDER:
            path,digest=out[k]
            im=cv2.imread(str(path))
            h.update(im)
            views[k]=dict(path=str(path.relative_to(J)),sha256=digest,bgr=hashlib.sha256(im).hexdigest())
        f['variants']={arm:dict(views=views,bgr=h.hexdigest())}
    return frames

def state_hash(s):
    h=hashlib.sha256()
    for k,v in sorted(s.items()):
        if k!='img' and hasattr(v,'numpy'):
            h.update(k.encode());h.update(v.numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def infer(policy,sample,receipt,cap=None,save=None):
    kw={k:[v] if k=='img_metas' else v.to(policy.device).unsqueeze(0) for k,v in sample.items()}
    model=policy.model
    bank=model.head.motion_plan_head.instance_queue
    t=time.monotonic()
    with cap if cap is not None else contextlib.nullcontext():
        pred=model.forward(kw.pop('img'),**kw)[0]['img_bbox']
    p=pred['final_planning'].detach().cpu()
    assert tuple(p.shape)==(6,2) and torch.isfinite(p).all()
    winner=cap.save(save,p) if cap else None
    plan=p.numpy()@policy.sd.M[:2,:2].T
    assert np.allclose(plan,np.array(policy.sd.result(pred)['plan'])-policy.sd.M[:2,3],atol=1e-8)
    status=bank.prev_ego_status.cpu().numpy().reshape(-1)
    assert len(status)>=7 and np.isfinite(status).all()
    return dict(raw=receipt['raw'],plan=plan.tolist(),mode=winner,v_pred=float(status[6]),status=status.tolist(),
        seconds=time.monotonic()-t,meta=state_hash(sample),bgr=receipt['bgr_sha256'],
        image=receipt['image_tensor_sha256'],proj_error=receipt['projection_check_px'])

def run(policy,arm,phase,exp,root,n):
    sc=w.Scene()
    out=root/(arm+str(phase)+'_'+exp)
    out.mkdir(parents=True)
    live=arm in ('base','L1')
    frames=(archived(sc,arm) if live else real.frames(phase))[:n]
    if exp=='iso':frames=isotropic(frames,arm,out)
    policy.reset()
    cap=Capture(policy.model)
    rows=[]
    for tick,f in enumerate(frames):
        i=f['raw']
        if policy.device=='cuda':assert torch.cuda.mem_get_info()[0]>4608*2**20
        sample,receipt=policy.sd.parse(f,arm,frames[0],policy.rear)
        assert abs(sample['ego_status'][6].item()-f['speed'])<1e-3
        assert receipt['bgr_sha256']==f['variants'][arm]['bgr']
        selected=exp=='ref' and i in (10,25,40,50)
        first=policy.snapshot() if selected else None
        if exp=='speed' and tick:
            # Separate internal intervention on the preceding ego state, applied persistently.
            policy.model.head.motion_plan_head.instance_queue.prev_ego_status[...,6]=frames[tick-1]['speed']
        row=infer(policy,sample,receipt,cap,out/f'raw{i:03d}.pt')
        row.update(speed=f['speed'],yawrate=f['yaw_rate'])
        if selected:
            last=policy.snapshot()
            def probe(a,b):
                r=infer(policy,a,b)
                return {k:r[k] for k in ('plan','v_pred','bgr','meta','image')}
            policy.restore(first)
            row['repeat']=probe(sample,receipt)
            if not live:
                policy.restore(first)
                pair=policy.sd.parse(f,('real' if arm=='native' else 'native'),frames[0],policy.rear)
                row['swap']=probe(*pair)
                assert row['swap']['meta']==row['meta']
            policy.restore(first)
            status=sample['ego_status'].clone()
            sample['ego_status'].zero_()
            row['zero_status']=probe(sample,receipt)
            sample['ego_status']=status
            policy.restore(first)
            policy.model.head.motion_plan_head.instance_queue.prev_ego_status[...,6]=frames[tick-1]['speed']
            row['prevspeed']=probe(sample,receipt)
            policy.restore(last)
        rows.append(row)
        print(out.name,i,round(row['v_pred'],3),np.round(row['plan'][0],3),round(row['seconds'],2),flush=True)
        w.write(out/f'step{i:03d}.json',row)
    assert len(frames)==n
    meta=dict(arm=arm,phase=phase,exp=exp,device=policy.device,weight=policy.weight,
        code={str(p.relative_to(J)):sha(p) for p in (D/'collect.py',T/'diag/real.py',T/'diag/runtime.py',T/'sparsedrive/adapter.py',T/'sparsedrive/model.py',T/'sparsedrive/parser_vendor.py')},
        inputs=sha(J/'work/sd_live_native'/arm/'rollout.json' if live else real.INDEX),
        steps=rows,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_vram=torch.cuda.max_memory_reserved() if policy.device=='cuda' else 0)
    w.write(out/'complete.json',meta)

if __name__=='__main__':
    device,net,dst,*args=sys.argv[1:]
    assert __debug__ and net=='sd'
    p=runtime.Policy(net,device)
    if device=='cuda':
        assert torch.cuda.mem_get_info()[0]>6200*2**20
        torch.cuda.set_per_process_memory_fraction(2688*2**20/torch.cuda.get_device_properties(0).total_memory)
    for item in args:
        arm,phase,exp,n=item.split('/')
        run(p,arm,int(phase),exp,D/dst,int(n))
