"""Render the complete unedited calibrated tri-camera sequence from the dense 40K bank."""
import os, sys, json, hashlib, time, argparse
from pathlib import Path
import cv2
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
HI=HERE.parent/'hires'
sys.path.insert(0,str(HI))
from views import render
from train import write, digest, atomic
from density import Density
from network import Bank

OUT=HERE/'native'
ROOT=HI/'output/dense'
CHECKPOINT='77235fc9a48599c3686f8d3eb419332bf300a66df710a458d2080b4c21b3ca63'
CAM=['front','front_left','front_right']


def read(path):
    return json.loads(path.read_bytes())


def build(device):
    card=read(ROOT/'ready.json')
    plan=read(HI/'output/plan.json')
    archive=read(ROOT/'archive.json')
    assert archive['verified'] and card['binding']==archive['binding']==plan['binding']
    assert card['step']==40000 and card['group']=='dense'
    assert digest(ROOT/'final.pt')==CHECKPOINT==card['sha']==archive['sha']
    for name,sha in plan['files'].items():
        assert digest(HI/name)==sha
    assert read(HI/'output/audit.json')['verified']
    samples=read(HI/'data.json')['samples']
    assert [x['n'] for x in samples]==list(range(198))
    assert np.all(np.abs(np.diff([x['front_s'] for x in samples])-.1)<.01)
    state=torch.load(ROOT/'final.pt',map_location='cpu',weights_only=False)
    assert state['group']=='dense' and state['step']==5000 and state['binding']==card['binding']
    model=Bank().to(device)
    opt=model.optimizer()
    ctl=Density(model,enabled=True)
    ctl.load_state_dict(state['density'],model,opt)
    model.load_state_dict(state['model'],strict=True)
    assert (model.n,len(model.index),len(model.person.rest))==(604960,93115,457)
    assert all(torch.isfinite(x).all() for x in model.state_dict().values())
    model.eval()
    return model,samples,card


def path_for(sample):
    n=sample['n']
    path=HI/'prepared'/sample['split']/f'{n:03d}.npz'
    assert digest(path)==sample['packet']
    return path


def camera(z,n,c,device):
    return dict(raw=n,cam=c,view=torch.tensor(z['view'][c],dtype=torch.float32,device=device),
                K=torch.tensor(z['K'][c],dtype=torch.float32,device=device),
                valid=torch.tensor(z['valid'][c],dtype=torch.bool,device=device))


def prior(card):
    found={}
    for label in ('four','handoff'):
        path=ROOT/(label+'.json')
        assert digest(path)==card['files'][path.name]
        for row in read(path):
            panel=ROOT/row['comparison']
            assert digest(panel)==row['sha256']==card['files'][panel.name]
            found[(row['raw'],row['camera'])]=panel
    assert len(found)==24
    return found


def check_frame(rgb,panel):
    expected=cv2.imread(str(panel))[:,960:1920,::-1]
    delta=np.abs(rgb.astype(np.int16)-expected)
    assert delta.mean()<=.005 and delta.max()<=2, (str(panel),delta.mean(),delta.max())
    return dict(mean=float(delta.mean()),maximum=int(delta.max()))


def publish(path,rgb):
    path.parent.mkdir(exist_ok=True,parents=True)
    ok,buf=cv2.imencode('.png',rgb[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,3])
    assert ok
    data=buf.tobytes()
    if path.exists():
        assert path.read_bytes()==data
    else:
        atomic(path,data)
    assert np.array_equal(rgb,cv2.imread(str(path))[:,:,::-1])
    return dict(path=str(path),sha256=digest(path),rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())


@torch.inference_mode()
def main(stage):
    device='cpu' if stage=='check' else 'cuda'
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    # Bank builds trainable tensors and sizes its static seed buffers before inference.
    with torch.inference_mode(False):
        model,samples,card=build(device)
    panels=prior(card)
    start=time.time()
    rows=[]
    count=0
    for s in samples:
        n=s['n']
        with np.load(path_for(s),allow_pickle=False) as z:
            for c in range(3):
                cam=camera(z,n,c,device)
                assert cam['valid'].shape==(640,960) and torch.isfinite(cam['K']).all()
                count+=1
                if stage=='check':
                    continue
                (image,depth,mass,alpha),_,_=render(model,cam)
                assert torch.isfinite(torch.stack([*image,depth,mass,alpha])).all()
                rgb=(image.clamp(0,1).permute(1,2,0)*255).round().byte().cpu().numpy()
                assert rgb.shape==(640,960,3) and rgb.std()>5
                compare=check_frame(rgb,panels[n,c]) if (n,c) in panels else None
                record=publish(OUT/str(c)/f'{n:03d}.png',rgb)
                rows.append(dict(camera=c,raw=n,split=s['split'],front_s=s['front_s'],same_view=compare,
                    packet=s['packet'],mass=float(mass.sum()),**record))
        if stage!='check' and (n%10==9 or n==197):
            print('native',len(rows),flush=True)
            write(HERE/'native_progress.json',dict(rows=len(rows),elapsed=time.time()-start))
    assert count==594
    meta=dict(scene=read(HI/'data.json')['scene'],cameras=CAM,checkpoint=CHECKPOINT,step=40000,
              size=[960,640],views=count,times=198,binding=card['binding'],script=digest(Path(__file__)),
              poses=digest(HI/'data.json'),source='dense_40k',rgb_reference=False)
    if stage=='check':
        assert not torch.cuda.is_initialized()
        write(HERE/'native_check.json',dict(**meta,verified=True,prior_panels=len(panels)))
    else:
        assert len(rows)==len({x['rgb_sha256'] for x in rows})==594
        assert sum(x['same_view'] is not None for x in rows)==24
        write(OUT/'manifest.json',dict(**meta,rows=rows))
    print(stage,meta,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['check','formal'])
    main(parser.parse_args().stage)
