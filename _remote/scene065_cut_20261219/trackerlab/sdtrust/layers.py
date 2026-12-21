"""Matched SparseDrive probes. CUDA for model only. CPU tensors used for comparison stay in memory."""
from pathlib import Path
import sys,time,hashlib,json,copy,os
D=Path(__file__).resolve().parent
T=D.parent
J=T.parent
sys.path[:0]=[str(T/'diag'),str(T/'sdvalid'),str(T),str(J)]
import torch,numpy as np,cv2
import runtime,real
from sdvalid.collect import infer
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,j):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(j,separators=(',',':'),allow_nan=False))
    temp.replace(p)
def parts(out):
    if torch.is_tensor(out):
        yield out.detach().cpu().clone()
    elif isinstance(out,(list,tuple)):
        for v in out:yield from parts(v)
    elif isinstance(out,dict):
        for k in sorted(out):yield from parts(out[k])
def stats(a,b):
    assert len(a)==len(b)>0
    peak=total=changed=count=0
    for x,y in zip(a,b):
        assert x.shape==y.shape,(x.shape,y.shape)
        d=(x.double()-y.double()).abs() if x.dtype==torch.float64 or y.dtype==torch.float64 else (x.float()-y.float()).abs()
        if d.numel():
            assert torch.isfinite(d).all()
            count+=d.numel();peak=max(peak,d.max().item());total+=d.sum(dtype=torch.float64).item();changed+=d.count_nonzero().item()
    return dict(max=peak,mae=total/count,n=count,changed=changed)
def norm(s):
    return dict(image=[s['img']],projection=[s['projection_mat']],speed=[s['ego_status']],time=[s['timestamp']],
        pose=[torch.as_tensor(s['img_metas'][k]) for k in ('T_global','T_global_inv')])
def run():
    stage=sys.argv[3]
    assert stage in ('probe','reference','continuous')
    out=Path(sys.argv[4]);out.mkdir(exist_ok=False,parents=True)
    assert torch.cuda.mem_get_info()[0]>2850*2**20
    p=runtime.Policy('sd','cuda')
    torch.cuda.set_per_process_memory_fraction(1936*2**20/torch.cuda.get_device_properties(0).total_memory)
    f=real.frames(0);n=11 if stage!='continuous' else 16
    model=p.model;h=model.head
    capture={}
    def hook(name):
        def observe(mod,inp,value):
            if name=='motion':
                for stream,val in zip(('motion','planning'),value):
                    capture[stream]=list(parts({k:v for k,v in val.items() if k in ('classification','prediction','status')}))
            else:capture[name]=list(parts(value))
        return observe
    handles=[m.register_forward_hook(hook(name)) for name,m in [('backbone',model.img_backbone),('neck',model.img_neck),
                    ('detection',h.det_head),('map',h.map_head),('motion',h.motion_plan_head)]]
    if stage!='probe':
        import official
    calls=0; rows=[]
    def step(sample,receipt,save_layers):
        nonlocal calls
        capture.clear()
        r=infer(p,sample,receipt)
        calls+=1
        print("forward",stage,calls,r["raw"],r["plan"][0],flush=True)
        features={**norm(sample),**capture,'output':[torch.tensor(r['plan'])]} if save_layers else {}
        return dict(plan=r['plan'],estimated=r['v_pred'],input_v=sample['ego_status'][6].item()),features
    def compare(ref,cur):
        r,a=ref;s,b=cur
        e=np.linalg.norm(np.array(s['plan'])-r['plan'],axis=1)
        return dict(forward=s['plan'][0][1],right=s['plan'][1][0],estimated=s['estimated'],input_v=s['input_v'],
                    mean_m=float(e.mean()),max_m=float(e.max()),layers={k:stats(a[k],b[k]) for k in a})
    # Full independent history for both reference and current pipeline. Probes restore the original state.
    targets={10,25,40,50} if stage!='continuous' else set(range(0,5*n,5))
    p.reset()
    ref={}
    for frame in f[:n]:
        i=frame['raw'];on=i in targets
        sample,r=p.sd.parse(frame,'real',f[0],p.rear)
        prev=p.snapshot() if on and stage!='continuous' else None
        native=step(sample,r,on)
        if not on:continue
        entry=dict(raw=i,native=native[0],changes={})
        if stage!='probe':ref[i]=native
        if stage!='continuous':
            post=p.snapshot()
            for key in (['repeat','zero_status','neutral_rear','invalid_rear','cold'] if stage=='probe' else ['repeat','official']):
                p.restore(prev)
                x=copy.deepcopy(sample)
                if key=='zero_status':x['ego_status'].zero_()
                if key=='neutral_rear':x['img'][3:].zero_()
                if key=='invalid_rear':
                    x['projection_mat'][3:,:3,:]=0
                    x['projection_mat'][3:,2,3]=-1
                if key=='cold':p.reset()
                if key=='official':x=official.sample(frame,'real',f[0],p.rear)
                entry['changes'][key]=compare(native,step(x,r,True))
            p.restore(post)
        print('completed',stage,i,calls,flush=True)
        rows.append(entry)
        save(out/'progress.json',dict(calls=calls,raw=i))
    if stage!='probe':
        p.reset()
        for frame in f[:n]:
            i=frame['raw']
            x=official.sample(frame,'real',f[0],p.rear)
            s=step(x,dict(raw=i,bgr_sha256='',image_tensor_sha256='',projection_check_px=0.),i in targets)
            if i in targets:
                r=next(z for z in rows if z['raw']==i)
                r['changes']['official_history']=compare(ref.pop(i),s)
                save(out/'progress.json',dict(calls=calls,raw=i))
    for hook in handles:hook.remove()
    result=dict(stage=stage,code=sha(Path(__file__)),weight=p.weight,calls=calls,rows=rows,
                gpu_mib=torch.cuda.max_memory_reserved()/2**20,official_sha=sha(D/'official.py') if stage!='probe' else None)
    save(out/'done.json',result)
    print(stage,calls,result['gpu_mib'])
if __name__=='__main__':run()
