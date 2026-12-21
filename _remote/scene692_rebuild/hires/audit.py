"""Independently check the four 692 arms, including recovery metadata and camera handoff."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import torch

from density import Density
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent))
from network import Bank
from train import draw, digest, write

OUT=HOME/'output'
GROUPS=['base','low','high','dense']


def read(path):
    return json.loads(path.read_bytes())


def sequence(rows):
    return hashlib.sha256(json.dumps([[r['raw'],r['camera']] for r in rows]).encode()).hexdigest()


def check_state(root, card):
    name=card['group']
    assert name!='base'
    path=root/'final.pt'
    assert digest(path)==card['sha']==card['files'][path.name]
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['step']==len(state['rows'])==card['updates']==5000
    assert state['binding']==card['binding'] and state['group']==name
    assert all((r['raw'],r['camera'])==draw(35000+i) and r['raw']%5!=4
               and i==r['step'] for i,r in enumerate(state['rows'],1))
    net=Bank().cpu()
    opt=net.optimizer()
    ctl=Density(net,enabled=(name=='dense'))
    ctl.load_state_dict(state['density'],net,opt)
    net.load_state_dict(state['model'],strict=True)
    opt.load_state_dict(state['optimizer'])
    assert ctl.last==5000 and net.n==card['static']
    assert len(net.index)==card['rigid'] and len(net.person.rest)==card['actor']
    for k,t in net.state_dict().items():
        assert torch.isfinite(t).all(),k
    count=0
    for group in opt.param_groups:
        for p in group['params']:
            if p in opt.state:
                for k,t in opt.state[p].items():
                    assert torch.isfinite(t).all()
                    assert (t.numel()==1 if k=='step' else t.shape==p.shape)
                    count+=1
    assert count>0
    return dict(model_tensors=len(net.state_dict()),adam_tensors=count,draw_hash=sequence(state['rows']),
                updates=len(state['rows']),static=net.n,restored=True)


def spill(rows):
    # Include cameras with no mask. Never average percentages from partial views.
    total=sum(x['target_mass'] for x in rows)
    outside=sum(x['mass_off_guard'] for x in rows)
    return dict(mass=total,outside=outside,
                valid_outside=sum(x['valid_mass_off_guard'] for x in rows),
                ratio=outside/total if total>0 else None,
                unsupported_camera_mass=sum(x['target_mass'] for x in rows if not x['pixels']))


def summarize(rows):
    obs=[r for r in rows if r['pixels']]
    total=sum(x['pixels'] for x in obs)
    return dict(views=len(rows),observed=len(obs),target_pixels=total,
        person_mae=sum(x['pixels']*x['person_mae'] for x in obs)/total if total else None,
        restore_max=max((r['restore_max'] for r in obs),default=None),
        mean_psnr=mean(r['psnr'] for r in rows),ssim=mean(r['ssim'] for r in rows),
        upper_psnr=mean(r['upper_psnr'] for r in rows),spill=spill(rows))


def paired(a,b):
    assert [(r['raw'],r['camera'],r['pixels']) for r in a]==[(r['raw'],r['camera'],r['pixels']) for r in b]
    res={}
    for key in ['psnr','upper_psnr','ssim']:
        diff=np.asarray([x[key]-y[key] for x,y in zip(a,b)]).reshape(39,3)
        temporal=diff.mean(1)
        res[key]=dict(delta=float(temporal.mean()),positive_times=int((temporal>0).sum()),
                      camera_delta=diff.mean(0).tolist(),
                      windows_of_five=[float(t.mean()) for t in np.array_split(temporal,[5,10,15,20,25,30,35])],
                      worst_raw=a[int(temporal.argmin())*3]['raw'],worst_change=float(temporal.min()))
    return res


def main():
    torch.set_num_threads(2)
    plan=read(OUT/'plan.json')
    assert digest(HOME.parent/'continuation/35000/final.pt')==plan['source']['sha']
    summary={'binding':plan['binding'],'arms':{},'changes':{},'order':['front','front_left','front_right']}
    validation={}
    draws=set()
    for group in GROUPS:
        path=OUT/group
        card=read(path/'ready.json')
        assert card['binding']==plan['binding'] and card['group']==group and card['source']==plan['source']['sha']
        archive=read(path/'archive.json')
        assert archive['verified'] and archive['sha']==card['sha'] and archive['binding']==card['binding']
        records={x['name']:x['sha256'] for x in archive['files']}
        assert all(records[n]==sha and digest(path/n)==sha for n,sha in card['files'].items())
        assert records['ready.json']==digest(path/'ready.json')
        val=validation[group]=read(path/'validation.json')
        assert [(r['raw'],r['camera']) for r in val]==[(n,c) for n in range(4,198,5) for c in range(3)]
        edge=read(path/'boundary.json')
        row=dict(sha=card['sha'],archive_sha=digest(path/'archive.json'),cloud=archive['cloud'],
                 validation=summarize(val),boundary=summarize(edge),
                 per_time={str(n):spill([x for x in edge if x['raw']==n]) for n in sorted({x['raw'] for x in edge})},
                 raw125=[{k:v for k,v in r.items() if k in ('camera','pixels','spill','target_mass','mass_off_guard',
                         'valid_mass_off_guard','visible','person_mae')} for r in edge if r['raw']==125])
        if group!='base':
            row['reload']=check_state(path,card)
            draws.add(row['reload']['draw_hash'])
        summary['arms'][group]=row
        print(group,row['validation']['mean_psnr'],row['boundary']['spill']['ratio'],flush=True)
    assert len(draws)==1 and not torch.cuda.is_initialized()
    for a,b in [('low','base'),('high','low'),('dense','high'),('dense','base')]:
        summary['changes'][a+'-vs-'+b]=paired(validation[a],validation[b])
    write(OUT/'audit.json',dict(summary,verified=True))


if __name__=='__main__':
    main()
