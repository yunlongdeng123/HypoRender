"""Isolated, fixed-state test of two distinct ReCam video inputs. Never feeds future frames to a decision."""
import argparse, time, sys
from pathlib import Path
import numpy as np
from PIL import Image
R=Path(__file__).resolve().parent
J=R.parent
sys.path.insert(0,str(J))
from reuse import L, native, MODEL
from world import read,write,h

def pairs(folder,t,count):
    assert folder.parent==J/'fullq' and folder.resolve()==folder
    report=read(folder/'summary.json')
    geometry=read(folder/'geometry.json')
    landmarks={r['raw']:r for r in geometry['frames']}
    assert geometry['case']==folder.name
    assert report['checkpoint']==MODEL and report['seed']==42 and report['actor']=='a17'
    assert report['source']=='work/diff115/L1'
    lookup={k['raw']:k for k in report['outputs']}
    assert len(lookup)==len(report['outputs'])
    assert count in (1,17) and 10<=t-count+1 and t<=95
    for i in range(t-count+1,t+1):
        stem=f'raw{i:03d}'
        d=L/stem
        item=lookup[i]
        proof=read(folder/(stem+'.json'))
        sensor=read(d/'sensor.json')
        assert sensor['raw']==i and sensor['checkpoint']==MODEL
        assert proof['receipt_sha256']==h((d/'sensor.json').read_bytes())
        assert item['reference_raw']==10 and item['steps']==8 and item['binding']['pe_sha256']==h((J/'fullq'/'prompts'/(stem+'.json')).read_bytes())
        if not (item['applied'] and item['shape']['accepted'] and landmarks[i]['passes_both']):
            raise ValueError(f'{folder.name}/{stem} fails the silhouette or lamp checks')
        assert item['source_sha256']==h((d/'front.png').read_bytes())==sensor['views']['front']['sha256']
        assert item['path']==str(folder/'completed'/stem/'front.png')
        source=Path(item['path'])
        assert h(source.read_bytes())==item['sha256']
        assert not np.array_equal(pixels(source),pixels(d/'front.png'))
        condition=native(d,'front')
        assert condition.name==source.name=='front.png' and stem in condition.parts
        yield dict(raw=i,source=source,control=d/'front.png',condition=condition,
                   sensor=proof['receipt_sha256'],source_sha256=item['sha256'],condition_sha256=h(condition.read_bytes()))

def pixels(path):
    with Image.open(path) as im:
        assert im.mode=='RGB' and im.size==(480,320)
        return np.asarray(im)

def denoise(pipe,rows,which,length,steps):
    import torch
    from serve import grid,FlowMatchScheduler,tensor_to_frames,sdpa_kernel,SDPBackend
    n=(length+3)//4
    pad=(length-len(rows))//2
    assert pad>=0 and length%4==1
    idx=np.clip(np.arange(length)-pad,0,len(rows)-1)
    def encode(key):
        imgs=np.stack([pixels(p[key]) for p in rows])
        vid=torch.from_numpy(imgs).permute(3,0,1,2).float().div_(255).mul_(2).sub_(1).to(pipe.dtype)
        z=pipe.vae.encode(vid[:,idx].unsqueeze(0).contiguous(),device=pipe.device,tiled=False).to(pipe.device,dtype=pipe.dtype)
        assert tuple(z.shape)==(1,16,n,40,60) and torch.isfinite(z).all()
        return z
    with torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        source=encode(which)
        cond=encode('condition')
        pose=torch.eye(4,dtype=pipe.dtype,device=pipe.device)[:3].reshape(1,1,12).repeat(1,2*n,1)
        x=torch.randn(source.shape,generator=torch.Generator('cpu').manual_seed(0),dtype=torch.float32).to(pipe.device,dtype=pipe.dtype)
        scheduler=FlowMatchScheduler(num_inference_steps=steps,shift=5.)
        with grid(pipe.model,n),sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
            for t in scheduler.timesteps:
                v=pipe.model(torch.cat((x,source),dim=2),t.unsqueeze(0).to(pipe.device,dtype=pipe.dtype),pose,cond)
                assert v.shape==x.shape and torch.isfinite(v).all()
                x=scheduler.step(v,t,x)
        pred=pipe.vae.decode(x,device=pipe.device,tiled=False)
        assert tuple(pred.shape)==(1,3,length,320,480) and torch.isfinite(pred).all()
        images=tensor_to_frames(pred[0,:,pad:pad+len(rows)])
        return images,torch.cuda.max_memory_reserved()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('variant');p.add_argument('name')
    p.add_argument('--raw',nargs='+',type=int,default=[45,60,75,95])
    p.add_argument('--count',type=int,choices=[1,17],default=1)
    p.add_argument('--grid',type=int,choices=[17,121],default=17)
    p.add_argument('--steps',type=int,choices=[12,50],default=12)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    folder=J/'fullq'/a.variant
    dest=R/a.name
    assert dest.resolve()==dest and dest.parent==R and not dest.exists()
    variants=[folder if a.variant!='visibility' else J/'fullq'/('anchor' if read(J/'fullq'/'pe'/f'raw{t:03}.json')['clipped'] else 'pe') for t in a.raw]
    if a.variant=='visibility': assert a.count==1
    jobs=[list(pairs(variant,t,a.count)) for variant,t in zip(variants,a.raw)]
    if a.check:
        print('verified input pairs',len(jobs)*a.count)
        return
    import serve
    pipe=serve.load()
    dest.mkdir()
    for folder,rows in zip(variants,jobs):
        i=rows[-1]['raw']
        for key in ('control','source'):
            start=time.monotonic()
            images,peak=denoise(pipe,rows,key,a.grid,a.steps)
            out=dest/f'end{i:03}'/key
            out.mkdir(parents=True)
            outputs=[]
            assert len(images)==len(rows)
            for item,img in zip(rows,images):
                path=out/('raw%03d.png'%item['raw'])
                img.save(path)
                corr=np.corrcoef(np.array(img).ravel(),pixels(item['condition']).ravel())[0,1]
                outputs.append(dict(raw=item['raw'],latest_input=i,uses_future=item['raw']<i,
                               sha256=h(path.read_bytes()),correlation=float(corr)))
            receipt=dict(offline=True,actions=0,inputs=[dict(raw=r['raw'],sensor=r['sensor'],
                    source=h(r[key].read_bytes()),condition=r['condition_sha256']) for r in rows],outputs=outputs,
                    source=key,variant=folder.name,selection=a.variant,steps=a.steps,grid=a.grid,seed=0,peak_reserved=peak,
                    seconds=time.monotonic()-start,weights=serve.EXPECTED,code=h(Path(__file__).read_bytes()),
                    qwen_receipt=h((folder/'summary.json').read_bytes()),model=MODEL)
            write(out/'receipt.json',receipt)
            print(i,key,receipt['seconds'],outputs[-1]['correlation'],flush=True)
if __name__=='__main__':main()
