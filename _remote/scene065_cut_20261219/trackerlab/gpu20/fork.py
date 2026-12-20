"""Repeated one-step comparisons from the same input history. Never feed a score to the driver."""
import sys,hashlib,copy,random,os,json
from pathlib import Path
import numpy as np
import torch
D=Path(__file__).resolve().parent
T=D.parent
sys.path[:0]=[str(T/'sparsedrive'),str(T)]
from adapter import build,parse,result,M,sha,WEIGHTS_SHA
from benchmark import actors,world,read,J
def digest(a):
    h=hashlib.sha256()
    def visit(x):
        h.update(str(type(x)).encode())
        if torch.is_tensor(x):visit(x.detach().cpu().numpy())
        elif isinstance(x,np.ndarray):h.update(repr((x.shape,x.dtype)).encode());h.update(x.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x):visit(k);visit(x[k])
        elif isinstance(x,(list,tuple)):
            for v in x:visit(v)
        else:h.update(str(x).encode())
    visit(a)
    return h.hexdigest()
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(0);random.seed(0);np.random.seed(0)
    torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
    src=T/'inputs.json'
    assert sha(src)==read(T/'preflight.json')['code']['trackerlab/inputs.json']
    rows=read(src)['frames']
    rear=read(J/'uniad/rear.json')['rear']
    model,_=build('cuda')
    attrs=[(model.head.det_head.instance_bank,'cached_feature cached_anchor metas mask confidence temp_confidence instance_id prev_id'),
           (model.head.map_head.instance_bank,'cached_feature cached_anchor metas mask confidence temp_confidence instance_id prev_id'),
           (model.head.motion_plan_head.instance_queue,'metas prev_instance_id prev_confidence period instance_feature_queue anchor_queue prev_ego_status ego_period ego_feature_queue ego_anchor_queue')]
    def get():return [{n:getattr(b,n) for n in names.split()} for b,names in attrs]
    def forward(sample):
        kw={k:[v] if k=='img_metas' else v.cuda().unsqueeze(0) for k,v in copy.deepcopy(sample).items()}
        o=model.forward(kw.pop('img'),**kw)[0]['img_bbox']
        return result(o)
    history=[]
    for row in rows[:15]:
        x,w=parse(row,'actual',rows[0],rear)
        assert w['bgr_sha256']==row['variants']['nine']['bgr']
        history.append(w['bgr_sha256'])
        forward(x)
    fixed=copy.deepcopy(get())
    token=digest(fixed)
    samples={k:parse(rows[15],k,rows[0],rear) for k in ('actual','nine','clean','native')}
    saved=(torch.get_rng_state(),torch.cuda.get_rng_state(),np.random.get_state(),random.getstate())
    records=[]
    for r in range(6):
        for k in (list(samples) if r%2==0 else list(samples)[::-1]):
            for (obj,names),f in zip(attrs,copy.deepcopy(fixed)):
                for n,v in f.items():setattr(obj,n,v)
            assert digest(get())==token
            torch.set_rng_state(saved[0]);torch.cuda.set_rng_state(saved[1]);np.random.set_state(saved[2]);random.setstate(saved[3])
            sample,w=samples[k]
            records.append((k,w,forward(sample)))
    sc=world.Scene()
    state=read(J/'work/diff115/L1/rollout.json')['states'][75]
    gt=actors(sc,state)
    logs=[]
    for arm,w,v in records:
        track=max([t for t in v['tracks'] if t['label']==0 and t['id']==7],key=lambda t:t['score'])
        p=np.array(track['box'][:2])
        err=float(np.linalg.norm(gt['a17']-p))
        nearest=min(gt,key=lambda n:np.linalg.norm(gt[n]-p))
        assert nearest=='a17' and err<2.5 and track['score']>=.30
        logs.append(dict(arm=arm,input=w['bgr_sha256'],error=err,id=track['id'],score=track['score'],plan=(np.array(v['plan'])-M[:2,3]).tolist()))
    data={}
    for k in samples:
        a=np.array([[x['error'],x['score'],x['plan'][0][1]] for x in logs if x['arm']==k])
        data[k]=dict(mean=a.mean(0).tolist(),min=a.min(0).tolist(),max=a.max(0).tolist())
    record=dict(history=history,cache_sha=token,arm_order='alternating',model=WEIGHTS_SHA,code=sha(Path(__file__)),repeats=6,forwards=39,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,metrics=['error_m','score','forward_half_s_m'],stats=data,ticks=logs)
    world.write(D/'fork.json',record)
    print(data)
if __name__=='__main__':main()
