"""Inference only. Replay frozen models, sample the measured vehicle rays, decompose road failures."""
import sys,time,os
from pathlib import Path
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B.parent/'s1_d_hires_20261227'))
from fixed import *
from types import SimpleNamespace
import numpy as np,cv2,native_eval as n
O=W/B.name
def terms(b,cam,queries,label):
    import torch
    from pair_render import raster
    s=b.states(cam)[0]
    z=s['features'][:,-2]/b.scale
    tmp=dict(s,colors_precomp=torch.zeros_like(s['means3D']),shs=None)
    out=[]
    for start in range(0,len(queries),3):
        batch=queries[start:start+3]
        ft=z.new_zeros((len(z),24))
        for j,(row,q) in enumerate(batch):
            diff=z-q['gt'];tol=q['tolerance']
            cat=(diff>=-tol).long()+(diff>tol).long()+(diff>2*tol).long()
            ft[:,8*j:8*j+4].scatter_(1,cat[:,None],s['features'][:,-1:])
            ft[:,8*j+4:8*j+8].scatter_(1,cat[:,None],(diff*s['features'][:,-1])[:,None])
        tmp['features']=ft
        _,feat,_,_=raster(cam,b.args,b.static.active_sh_degree,tmp,retain=False)
        for j,(row,q) in enumerate(batch):
            x,y=q['xy']
            vec=feat[8*j:8*j+8,y,x].cpu().double().numpy()
            a=vec[:4].sum();vec/=a
            assert abs(a-q[label]['alpha'])<1e-4 and abs(vec[4:].sum()-q[label]['dz'])<.001,(a,vec,q[label])
            out.append(dict(raw=row['raw'],camera=cam.camera_name,beam=row['beam'],state=row['state'],direction=q['H15']['state'],
                alpha=a,mass=vec[:4].tolist(),dz=vec[4:].tolist(),reference=q['gt']))
    return out
def run(label):
    t=time.monotonic()
    ref=O/'ref';index=read(ref/'index.json');road=read(B/'road/road_960.json')
    assert len(index['paths'])==73 and len(road['changes'])==27
    ck=dict(D15=CONTROL,H15=G/'15k/job/formal_SH/complete_015000.pt')[label]
    h=verify(ck,15000)['sha256']
    manifest=n.validate(G/'hires'/label,label,h)
    assert sha(R/'code/train.py')==TRAIN
    out=O/label
    if (out/'pass.json').exists():raise RuntimeError('already complete')
    out.mkdir(exist_ok=True)
    work=out/f'job_{time.time_ns()}';work.mkdir()
    loaders(work)
    sys.path.insert(0,str(R/'code'))
    import train,torch
    from phase_barrier import phase
    from common import ACTORS
    torch.set_num_threads(2)
    cli=SimpleNamespace(method='SH',phase='formal',until=15000,resume=str(ck),shared=False,evaluate_only=True,
        shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
    _,b,_,counts,_,step,_=train.setup(cli,work,write_restore_probe=False)
    assert step==15000 and not counts['smoke'] and b.shadow_variant=='domain' and b.handoff is None
    views=n.cap.views()
    records={};replay=[];parts=[]
    grid=torch.stack(torch.meshgrid(torch.arange(640,dtype=torch.float32,device='cuda'),torch.arange(960,dtype=torch.float32,device='cuda'),indexing='ij')[::-1],dim=-1)
    with torch.no_grad(),phase(True,'vehicle_registration_probe'):
        for stem,files in index['paths'].items():
            i,c=stem.split('_',1);i=int(i)
            cam=n.hi_camera(b.scene.get_physical(i,c),grid,views[i,c])
            pkg=b.render(cam,aux=False)
            im=n.to8(pkg['render'].permute(1,2,0).cpu().numpy())
            src=G/'hires'/label/'pred'/(stem+'.png')
            assert sha(src)==manifest['files'][stem+'.npz']['prediction']
            err=cv2.absdiff(im,cv2.imread(str(src))[:,:,::-1])
            assert err.max()<=1 and err.mean()<.0001,(stem,err.max(),err.mean())
            replay.append(dict(view=stem,max=int(err.max()),mae=float(err.mean())))
            for key,pin in files.items():
                assert sha(ref/key)==pin
                with np.load(ref/key) as q:
                    tag=int(q['tag'])
                    xx=np.floor(q['uv'][:,None,:]+np.array([.5,0])[None,:,None]).astype(int)
                x,y=torch.as_tensor(xx,device='cuda').unbind(-1)
                def values(v):return v[y,x].cpu().numpy()
                a=values(pkg['alpha'][0])
                depth=values(pkg['depth'][0])/np.maximum(a,1e-6)/b.scale
                own=values(pkg['feature'][5+ACTORS.index(tag)])
                static=values(pkg['feature'][4])
                assert np.isfinite(depth).all() and np.max(own+static-a)<.0001
                solo=b.independent(cam,tag)
                np.savez(out/key,z=depth,alpha=a,owner=own,static=static,solo_z=values(solo['depth'][0])/b.scale,solo_alpha=values(solo['alpha'][0]))
                records[key]=sha(out/key)
            del pkg
            side={'CAM_FRONT':'front','CAM_FRONT_RIGHT':'right'}.get(c)
            if side:
                qs=[(r,r[side]) for r in road['changes'] if r['raw']==i]
                if qs:parts.extend(terms(b,cam,qs,label))
            if len(replay)%15==1:print(label,stem,len(replay),len(parts),round(time.monotonic()-t,1),flush=True)
    assert len(records)==108 and len(parts)==54 and read(work/'transform.json')['float32_equal']
    save(out/'pass.json',dict(files=records,source=sha(__file__),checkpoint=h,ray_index=sha(ref/'index.json'),replay=replay,road_terms=parts,
         elapsed=time.monotonic()-t,optimizer_updates=0,boot=boot(),gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()))
    print('PASS',label,len(records),len(replay),len(parts),time.monotonic()-t)
if __name__=='__main__':run(sys.argv[1])
