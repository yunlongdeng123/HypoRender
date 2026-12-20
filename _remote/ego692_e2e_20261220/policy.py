"""One model, one clean history. The evaluator runs separately after this exits."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, random, resource, sys, time
import numpy as np
from observation import BASE, load, FRONT
import torch

MODELS=('stp3','vad','uniad','sparsedrive')
PROBES=(70,80,90,96)
SEED=692

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def open_model(name,device):
    folder=BASE/name
    file=folder/'adapter.py'
    spec=importlib.util.spec_from_file_location('drive_'+name,file)
    adapter=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=adapter
    sys.path.insert(0,str(folder))
    spec.loader.exec_module(adapter)
    policy=adapter.build(device=device)
    return policy,np.asarray(adapter.ORIGIN_XY,dtype=float)

def check_plan(output,origin):
    x=np.asarray(output,dtype=float)
    if x.shape!=(6,2) or not np.isfinite(x).all() or origin.shape!=(2,):
        raise ValueError('expected six finite forward/left waypoints')
    return x,x-origin

def run(a):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if a.device=='cuda':
        assert torch.cuda.is_available()
        torch.cuda.reset_peak_memory_stats()
    stamp=time.monotonic()
    model,offset=open_model(a.model,a.device)
    init=time.monotonic()-stamp
    inputs=BASE/'full'
    results=[]
    if a.anchor==0:
        ids=list(range(40,121,5)) # two historical observations and 15 decisions
    else:
        ids=[a.anchor-10,a.anchor-5,a.anchor]
    np.random.seed(SEED)
    random.seed(SEED)
    torch.manual_seed(SEED)
    with torch.no_grad():
        for i,raw in enumerate(ids):
            pkt=inputs/('raw%03d.json'%raw)
            assert json.loads(pkt.read_bytes())['projection']=='full-height-v2'
            img,info=load(raw,inputs)
            if a.blind:
                for c in FRONT:img[c].fill(0)
            now=time.monotonic()
            out=model.predict_action(img,info)
            if a.device=='cuda':torch.cuda.synchronize()
            row=dict(raw=raw,packet=sha(pkt),seconds=time.monotonic()-now,history=i<2)
            if out is None:
                assert i<2
            else:
                native,plan=check_plan(out,offset)
                row.update(native=native.tolist(),xy=plan.tolist())
            results.append(row)
            print(raw,round(row['seconds'],3),row.get('xy',[None])[-1],flush=True)
    result=dict(model=a.model,seed=SEED,device=a.device,anchor=a.anchor,blind=a.blind,
        observations='v2_full_height',torch=str(torch.__version__),sampling_hz=2,plan_dt=.5,
        frame='ego_forward_left',offset=offset.tolist(),adapter=sha(BASE/a.model/'adapter.py'),
        script=sha(Path(__file__)),loader=sha(BASE/'observation.py'),init_seconds=init,
        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None,steps=results)
    path=a.output.resolve()
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x') as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.flush()
        os.fsync(f.fileno())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=MODELS)
    parser.add_argument('anchor',type=int,choices=PROBES+(0,))
    parser.add_argument('output',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--blind',action='store_true')
    run(parser.parse_args())
