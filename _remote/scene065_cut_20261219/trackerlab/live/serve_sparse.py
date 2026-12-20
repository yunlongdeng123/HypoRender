"""Camera-only, causal SparseDrive service. No scene or evaluator imports."""
import sys, os, json, hashlib, traceback, time
from pathlib import Path

# Isolate protocol output before loading any third-party modules.
if __name__=='__main__':
    wire=os.fdopen(os.dup(1),'w',buffering=1)
    os.dup2(2,1)

import cv2,numpy as np,torch
from adapter import FRONT,J,V,parse,result,parser,build,sha,WEIGHTS_SHA,M
F=parser.FIXED_LIDAR_TOP_TO_EGO.astype(np.float64)
FIELDS={'op','raw','timestamp','speed','yaw_rate','T_map_ego','views'}

def preprocess(q,zero,rear):
    if set(q)!=FIELDS or set(q['views'])!=set(FRONT):raise ValueError('sensor-only fields required')
    views={}; bgr=hashlib.sha256()
    for name in FRONT:
        item=q['views'][name]
        if set(item)!={'path','K','T_map_camera'}: raise ValueError('extra sensor channel')
        p=Path(item['path']).resolve()
        if not p.is_relative_to(J/'work') or p.parent.name!=f"raw{q['raw']:03d}":
            raise ValueError('stale or unrelated camera frame')
        if p.name not in ([name+'.png','recam.png'] if name=='front' else [name+'.png']):
            raise ValueError('wrong camera')
        im=cv2.imread(str(p))
        if im is None:raise FileNotFoundError(p)
        image=cv2.resize(im,(1600,900),interpolation=cv2.INTER_LINEAR)
        bgr.update(image)
        views[name]=dict(path=str(p),sha256=sha(p),bgr=hashlib.sha256(image).hexdigest())
    row=dict(raw=q['raw'],timestamp_us=round(q['timestamp']*1e6),speed=q['speed'],yaw_rate=q['yaw_rate'],
             T_map_ego=q['T_map_ego'],rig=q['views'],variants={'live':dict(views=views,bgr=bgr.hexdigest())})
    sample,receipt=parse(row,'live',zero,rear)
    receipt.update(camera_sha256={name:x['sha256'] for name,x in views.items()})
    return sample,receipt

def plan_delta(native):
    # Training targets are sums of sensor displacements; translate points, never vectors.
    native=np.asarray(native,dtype=float)
    if native.shape!=(6,2) or not np.isfinite(native).all():raise ValueError('invalid native plan')
    return native@M[:2,:2].T

class Online:
    def __init__(self,device):
        self.device=device
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        torch.manual_seed(0);torch.set_num_threads(1);cv2.setNumThreads(1)
        if sha(V/'parser_vendor.py')!='fb027e9afa2f0c6f5925cf58c42df4df60a908002523da8dee5fc788ca3e871d':
            raise ValueError('unexpected parser')
        self.model,self.count=build(device)
        self.rear=json.loads((J/'uniad/rear.json').read_bytes())['rear']
        self.bank=self.model.head.det_head.instance_bank
        self.token=None

    def reset(self,token):
        self.bank.reset()
        self.model.head.map_head.instance_bank.reset()
        self.model.head.motion_plan_head.instance_queue.reset()
        self.token=token;self.prev=None;self.zero=None;self.raw=-5;self.time=None
        torch.manual_seed(0)
        return dict(ok=True,token=token,policy='SparseDrive-S Stage 2',device=self.device,
                    operators='native' if self.device=='cuda' else 'cpu_port',
                    n_finite_states=self.count,weight=WEIGHTS_SHA,plan_axes='right_forward_m',dt_s=.5,
                    control_reference='cumulative sensor displacement, no constant translation',
                    rear='black',lidar_to_common=M.tolist(),camera_order=list(parser.CAMERA_ORDER))

    @torch.inference_mode()
    def step(self,q):
        t=time.monotonic()
        if not self.token or q['raw']!=self.raw+5:raise ValueError('missing or out-of-order observation')
        if self.time is not None and not .45<q['timestamp']-self.time<.55:raise ValueError('clock')
        ego=np.asarray(q['T_map_ego'],float)
        if self.zero is None:self.zero=dict(timestamp_us=round(q['timestamp']*1e6),T_map_ego=q['T_map_ego'])
        sample,r=preprocess(q,self.zero,self.rear)
        history=self.bank.cached_anchor is not None
        if history!=(self.prev is not None):raise RuntimeError('stale temporal state')
        actual=expected=np.eye(4)
        if history:
            older=self.bank.metas['img_metas'][0]
            if abs(older['timestamp']-(self.time-self.zero['timestamp_us']/1e6))>1e-5:raise ValueError('stale timestamp')
            actual=sample['img_metas']['T_global_inv']@older['T_global']
            expected=np.linalg.solve(ego@F,self.prev@F)
        err=float(np.max(np.abs(actual-expected)))
        if not err<1e-4:raise ValueError(('temporal pose',err))
        batch={k:[v] if k=='img_metas' else v.to(self.device).unsqueeze(0) for k,v in sample.items()}
        out=self.model.forward(batch.pop('img'),**batch)[0]['img_bbox']
        if self.bank.cached_anchor is None or history and not self.bank.mask.all().item():raise RuntimeError('temporal cache missing')
        parsed=result(out)
        native=out['final_planning'].cpu().numpy()
        delta=plan_delta(native)
        if not np.allclose(delta,np.asarray(parsed['plan'])-M[:2,3],atol=1e-6):raise RuntimeError('translation')
        r.update(ok=True,policy='SparseDrive-S',speed=q['speed'],plan=delta.tolist(),
                 plan_native=native.tolist(),plan_streetworld=parsed['plan'],tracks=parsed['tracks'],
                 track_layout='gravity_center_right_forward_up,length,width,height,yaw,v_right,v_forward,vz_native',
                 pose_check=dict(raw=q['raw'],history=history,max_error=err,prev_to_current=actual.tolist(),
                                 expected=expected.tolist(),units='4x4 previous LiDAR to current LiDAR'),
                 seconds=time.monotonic()-t,reserved_MiB=torch.cuda.max_memory_reserved()/2**20 if self.device=='cuda' else 0.)
        self.prev=ego;self.raw=q['raw'];self.time=q['timestamp']
        return r

if __name__=='__main__':
    if sys.argv[1] not in ('cpu','gpu'):raise ValueError('invalid mode')
    policy=Online('cuda' if sys.argv[1]=='gpu' else 'cpu')
    for line in sys.stdin:
        try:
            q=json.loads(line)
            if q['op']=='stop':break
            if q['op']=='reset':response=policy.reset(q['token'])
            elif q['op']=='step':response=policy.step(q)
            else:raise ValueError('unknown op')
            print(json.dumps(response,allow_nan=False,separators=(',',':')),file=wire,flush=True)
        except Exception as e:
            traceback.print_exc()
            print(json.dumps(dict(ok=False,error=str(e))),file=wire,flush=True)
            raise
