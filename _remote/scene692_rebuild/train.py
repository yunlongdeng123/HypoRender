"""Scene 692 pilot. GPU actions are gated by launch.py and a verified CPU manifest."""
import argparse, json, time, hashlib, os, math, random, sys
from pathlib import Path
import numpy as np
import torch
from network import Bank, render, loss, packet, B
from initialize import FOUR,CLIP,CROSS,TRAIN,VALID
import torch.nn.functional as F

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()

def atomic(path,content):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as fd:
        if isinstance(content,bytes):fd.write(content)
        else:torch.save(content,fd)
        fd.flush()
        os.fsync(fd.fileno())
    os.replace(tmp,path)

def write(path,obj):
    atomic(path,(json.dumps(obj,indent=2,allow_nan=False)+'\n').encode())

def draw(step):
    epoch,i=divmod(step-1,len(TRAIN)*3)
    j=np.random.default_rng(692+epoch).permutation(len(TRAIN)*3)[i]
    return TRAIN[j//3],int(j%3)

def save(path,net,opt,step,binding,phase,elapsed):
    state=dict(step=step,phase=phase,binding=binding,elapsed=elapsed,
        model=net.state_dict(),optimizer=opt.state_dict(),numpy=np.random.get_state(),
        rng=random.getstate(),torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if next(net.parameters()).is_cuda else None)
    atomic(path,state)
    write(path.with_suffix('.json'),dict(step=step,binding=binding,phase=phase,sha=digest(path),bytes=path.stat().st_size))

def restore(path,net,opt,binding,phase):
    meta=json.loads(path.with_suffix('.json').read_bytes())
    if (meta['binding']!=binding or meta['phase']!=phase or path.stat().st_size!=meta['bytes']
        or digest(path)!=meta['sha']):raise ValueError('unbound or damaged checkpoint')
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert all(meta[k]==state[k] for k in ('binding','phase','step'))
    net.load_state_dict(state['model'],strict=True)
    opt.load_state_dict(state['optimizer'])
    np.random.set_state(state['numpy'])
    random.setstate(state['rng'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:torch.cuda.set_rng_state(state['cuda'])
    return state['step'],state['elapsed']

def step_once(model,opt,step,device,renderer=render):
    n,c=draw(step)
    cam=packet(n,c,device)
    opt.zero_grad(set_to_none=True)
    bg,ped,count=loss(model,cam,renderer(model,cam))
    # The local objective is differentiated only into the articulated bank.
    params=list(model.person.parameters())
    grads=None
    if ped is not None:grads=torch.autograd.grad(ped,params,retain_graph=True)
    bg.backward()
    for i,p in enumerate(params):p.grad=None if grads is None else grads[i]
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
    pn=0. if grads is None else float(torch.stack([g.norm() for g in grads]).sum())
    row=dict(step=step,raw=n,cam=c,background=float(bg.detach()),person=None if ped is None else float(ped.detach()),
        norm=float(norm),ped_norm=pn,ped_pixels=count,pose_supported=n in model.person.supported)
    json.dumps(row,allow_nan=False)
    opt.step()
    return row

@torch.no_grad()
def evaluate(model,out,stage,device='cuda',renderer=render):
    ids={'four':FOUR,'clip':CLIP,'handoff':CROSS,'validation':VALID}[stage]
    result=[]
    for n in ids:
        for c in range(3):
            cam=packet(n,c,device,evaluation=True)
            rgb,depth,mass,alpha=renderer(model,cam)
            assert torch.isfinite(torch.stack([*rgb,depth,mass,alpha])).all()
            mask=cam['mask']
            ok=cam['valid']
            diff=(rgb-cam['rgb']).abs().mean(0)
            r=dict(raw=n,camera=c,split='val' if n%5==4 else 'train',pixels=int(mask.sum()),
                supported=n in model.person.supported,mae=float(diff[ok].mean()),
                psnr=float(-10*((rgb-cam['rgb'])[:,ok].square().mean().clamp_min(1e-10)).log10()),
                target_mass=float(mass.sum()))
            if mask.any():
                minus,_,ghost,_=renderer(model,cam,delete=True)
                restored=renderer(model,cam)[0]
                assert float(ghost.abs().max())==0 and float((restored-rgb).abs().max())<=1e-5
                r.update(person_mae=float(diff[mask].mean()),visible=float(mass[mask].mean()),
                    spill=float(mass[~cam['guard']].sum()/mass.sum().clamp_min(.01)),
                    delete_change=float((minus-rgb).abs()[:,mask].mean()),restore_max=float((restored-rgb).abs().max()))
            if stage in ('four','handoff','clip'):
                # Always include all three cameras, even outside the target's measured mask.
                if not mask.any():
                    minus,_,ghost,_=renderer(model,cam,delete=True)
                    assert float(ghost.abs().max())==0
                import cv2
                img=torch.cat([cam['rgb'],rgb,minus],2).clamp(0,1).permute(1,2,0)
                r['comparison']=f'{stage}_{n:03}_{c}.png'
                assert cv2.imwrite(str(out/r['comparison']),(img.cpu().numpy()*255).round().astype('uint8')[:,:,::-1])
            result.append(r)
    write(out/(stage+'.json'),result)
    return result

def execute(args):
    if not __debug__ or os.environ.get('SCENE692_BINDING')!=args.binding or not torch.cuda.is_available():
        raise RuntimeError('Use launch.py on the assigned GPU')
    out=args.output
    out.mkdir(exist_ok=False)
    torch.manual_seed(692)
    random.seed(692)
    np.random.seed(692)
    model=Bank().cuda()
    opt=model.optimizer()
    step,total=0,0.
    if args.resume:step,total=restore(args.resume,model,opt,args.binding,args.phase)
    initial=step
    formal=args.phase=='formal'
    target=5000 if formal else 477
    if args.replay:target=initial+12
    if formal:
        assert json.loads((out.parent/'passed.json').read_bytes())['binding']==args.binding
    if args.evaluation:
        assert args.resume and not args.replay
        if args.evaluation=='clip':evaluate(model,out,'handoff')
        evaluate(model,out,args.evaluation)
        return
    import time
    torch.cuda.synchronize()
    start=time.monotonic()
    with (out/'trace.jsonl').open('x') as log:
        while step<target or (not formal and not args.replay and total<600):
            step+=1
            t0=torch.cuda.Event(enable_timing=True)
            t1=torch.cuda.Event(enable_timing=True)
            t0.record()
            rec=step_once(model,opt,step,'cuda')
            t1.record()
            t1.synchronize()
            rec.update(cuda_ms=t0.elapsed_time(t1),peak_mib=torch.cuda.max_memory_allocated()/2**20)
            total+=rec['cuda_ms']/1000.
            log.write(json.dumps(rec,allow_nan=False)+'\n')
            log.flush()
            if step%200==0 and not args.replay:
                tag=f'keep_{step}' if step in [200,2000,5000] else 'rolling_'+str(step//200%2)
                save(out/(tag+'.pt'),model,opt,step,args.binding,args.phase,total)
            if step%50==0:print(step,round(total,1),round(rec['background'],4),rec['peak_mib'],flush=True)
    if not args.replay:
        save(out/'final.pt',model,opt,step,args.binding,args.phase,total)
        evaluate(model,out,'four')
    else:
        evaluate(model,out,'handoff')
    write(out/'finished.json',dict(initial=initial,final=step,phase=args.phase,cuda_seconds=total,
        wall_s=time.monotonic()-start,replay=args.replay,binding=args.binding))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('--phase',choices=['smoke','formal'],required=True)
    ap.add_argument('--binding',required=True)
    ap.add_argument('--resume',type=Path)
    ap.add_argument('--replay',action='store_true')
    ap.add_argument('--evaluation',choices=['four','handoff','clip','validation'])
    execute(ap.parse_args())
