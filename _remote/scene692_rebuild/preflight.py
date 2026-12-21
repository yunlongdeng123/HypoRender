"""Real data and state checks. CPU raster below tests wiring only; CUDA is a separate gate."""
import cv2,json,math,tempfile,inspect
import torch
import numpy as np
from pathlib import Path
from torch.nn import functional as F
from train import save,restore,step_once,write,draw
from network import Bank,packet,matrices,B,ACTOR,PIN,sha
from initialize import FOUR,CLIP,CROSS,TRAIN,VALID
from launch import manifest

def projection(x,cam):
    v,p,center=matrices(cam['view'],cam['K'])
    h=torch.cat((x,torch.ones_like(x[:,:1])),dim=1)
    t=h@p
    z=t[:,3]
    uv=(t[:,:2]/z[:,None].clamp_min(.01)+1)*t.new_tensor([240,160])-.5
    return uv,z

def splat(x,rgb,s,a,q,cam,person):
    # Order-independent footprint, CPU diagnostic only.
    uv,z=projection(x,cam)
    idx=torch.where((z>.35)&(uv[:,0]>-6)&(uv[:,1]>-6)&(uv[:,0]<486)&(uv[:,1]<326))[0]
    uv=uv[idx]
    if not len(idx):return x.new_zeros((5,320,480))
    off=torch.arange(-5,6) if person else torch.arange(-1,2)
    loc=uv.round()[:,None]+torch.cartesian_prod(off,off)[None]
    xy=loc.long()
    sz=(s[idx].mean(1)*cam['K'][0,0]/z[idx]).clamp(.55,6.)
    # Orientation participates only in CUDA. Keep a connected zero term here.
    weight=(-.5*(loc-uv[:,None]).square().sum(2)/sz[:,None].square()).exp()*(a[idx]+0*q[idx,:1])
    valid=(xy[:,:,0]>=0)&(xy[:,:,0]<480)&(xy[:,:,1]>=0)&(xy[:,:,1]<320)
    coord=xy[:,:,1]*480+xy[:,:,0]
    feature=torch.cat([rgb[idx],z[idx,None],torch.ones_like(a[idx])],1)
    scores=weight[:,:,None]*feature[:,None,:]
    return scores.new_zeros((320*480,5)).index_add(0,coord[valid],scores[valid]).T.reshape(5,320,480)

def proxy(net,cam,delete=False):
    v,p,center=matrices(cam['view'],cam['K'])
    state,enabled=net.state(cam['raw'],center,delete=delete)
    n=len(net.initial)
    idx=torch.where(enabled[:n])[0][::8]
    bg=splat(*[a[idx] for a in state],cam,False)
    ped=splat(*[a[n:] for a in state],cam,True)
    m=1-(-ped[4]).exp()
    b=1-(-bg[4]).exp()
    sky=net.sky.mean((0,2,3))[:,None,None].sigmoid()
    c=bg[:3]/bg[4:].clamp_min(1e-6)*b+(1-b)*sky
    rgb=c*(1-m)+m*ped[:3]/ped[4:].clamp_min(1e-6)
    return rgb,(bg[3]+ped[3])/(bg[4]+ped[4]).clamp_min(.001),m,m+(1-m)*b

@torch.no_grad()
def inspect_views(net):
    out={}
    for phase,ids in [('four',FOUR),('clip',CLIP),('handoff',CROSS)]:
        rows=[]
        for n in ids:
            assert n in net.person.supported
            original=net.walker(n)
            moved=net.walker(n,[.25,0,0])
            torch.testing.assert_close(moved[0]-original[0],torch.tensor([.25,0.,0.]).expand_as(original[0]),atol=1e-5,rtol=0)
            for c in range(3):
                cam=packet(n,c,evaluation=True)
                uv,z=projection(original[0],cam)
                direct=(original[0]@cam['view'][:3,:3].T+cam['view'][:3,3])@cam['K'].T
                expected=direct[:,:2]/direct[:,2:].clamp_min(.01)
                inside=(z>.35)&(uv>=0).all(1)&(uv<torch.tensor([480,320])).all(1)
                delta=float((uv[inside]-expected[inside]).abs().max()) if inside.any() else 0.
                assert delta<.005
                a=splat(*original,cam,True)[4]
                coverage=(1-(-a).exp())
                mask=cam['mask']
                hit=int(mask.sum())
                value=float((coverage[mask]>.05).float().mean()) if hit else None
                rows.append(dict(raw=n,cam=c,hits=hit,inside=int(inside.sum()),projection_error_px=delta,
                    support_recall=value,weighted_area=float(coverage.sum())))
                if c==2:assert hit==0 and not inside.any()
        useful=[x['support_recall'] for x in rows if x['hits']>=100]
        assert useful and min(useful)>.35,(phase,useful)
        out[phase]=dict(frames=len(ids),views=len(rows),min_recall=min(useful),
                        median_recall=float(np.median(useful)),samples=rows)
        print(phase,len(useful),min(useful),np.median(useful),flush=True)
    return out

def main():
    if not __debug__:raise RuntimeError('enable assertions')
    import diff_gaussian_rasterization as raster
    assert {'features','colors_precomp','mask','rotations'}<=set(inspect.signature(raster.GaussianRasterizer.forward).parameters)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(692)
    rec=manifest()
    assert len({draw(i) for i in range(1,478)})==477
    for n in VALID:
        try:packet(n,0)
        except ValueError:pass
        else:raise AssertionError('heldout accepted')
    print('manifest',rec['binding'],flush=True)
    bank=Bank()
    assert torch.isfinite(bank.person.initial_rgb).all()
    assert not set(VALID).intersection(bank.person.ranges)
    checks=inspect_views(bank)
    opt=bank.optimizer()
    assert bank.n==json.loads((B/'init_all.json').read_bytes())['static']+json.loads((B/'facade_all.json').read_bytes())['count']
    with torch.no_grad():
        cam=packet(90,0)
        center=matrices(cam['view'],cam['K'])[2]
        full,_=bank.state(90,center)
        less,_=bank.state(90,center,delete=True)
        for a,b in zip(full,less):assert torch.equal(a[:len(b)],b)
        assert len(full[0])-len(less[0])==len(bank.person.rest)
        other=bank.walker(90,pose_index=80)
        assert (bank.walker(90)[0]-other[0]).abs().max()>.01
    probe=[]
    with tempfile.TemporaryDirectory(dir=B) as path:
        ck=Path(path)/'cpu_probe.pt'
        for raw,c in [(90,0),(130,1)]:
            j=next(i for i in range(1,478) if draw(i)==(raw,c))
            row=step_once(bank,opt,j,'cpu',proxy)
            print('probe',row,flush=True)
            assert row['ped_norm']>0
            probe.append(row)
            if raw==90:save(ck,bank,opt,j,rec['binding'],'cpu',0)
        state={k:x.clone() for k,x in bank.named_parameters()}
        bank=Bank()
        opt=bank.optimizer()
        restore(ck,bank,opt,rec['binding'],'cpu')
        replay=step_once(bank,opt,j,'cpu',proxy)
        assert replay==probe[-1]
        for k,x in bank.named_parameters():assert torch.equal(x,state[k]),k
        rec.update(checkpoint_bytes=ck.stat().st_size,exact_next_update=True,probe=probe)
    rec.update(verified=True,torch=torch.__version__,pinned_065=PIN,
        method='CPU projection / proxy loss / backward / fresh model and optimizer restore. No CUDA calls.',
        canonical=len(bank.person.rest),supported=len(bank.person.supported),invalid=list(sorted(set(range(198))-bank.person.supported)),
        actor_train_frames=len(bank.person.ranges),projection=checks,train=159,validation=39,draws=477)
    write(B/'cpu.json',rec)
    print('CPU PASS',rec['binding'])
if __name__=='__main__':main()
