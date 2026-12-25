"""CPU-only original-trajectory scoring. Inputs are raw 480x320 physical PNGs."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import hashlib, io, json, subprocess, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent/'s1_unified_20261223'))
import compare065 as m
from assemble import read,save,sha, W,PY
import geometry as geom
cv2.setNumThreads(1)

PAIRED=W/'s1_unified_20261223/gpu/paired'
HELD=range(4,199,5)
KEYS=[(i,c) for i in HELD for c in m.CAM.values()]
PINS={Path(m.__file__):'bd241c43b1d28d7a11282fe88d82fe35f5f35a47ff85c8c35aafa5d6981f5e0d',
      m.V/'geometry.py':'81b235429bf73e04cfbed89c0a15d91a208c5e9be436278b991c37491aab77cf',
      m.V/'evaluate.py':'086f3a63dab65c2869e59a55b9d4979735f96637ee2895530e33a184ea52092d',
      m.V/'alignment.py':'44a2b7a1a637c0ea8b0556aea53e609e90a0ffc085b33e7890f9fbf001defc65',
      m.V/'control.py':'33ad85444ae1762406fc32d57568979be0873339e698956c885ba9e2c40a293b',
      m.V/'summarize.py':'3e2e7cf254f9ccf0bb17f5b9c161251d871b8c553ddb049c0c4fd265efc6c6bd',
      PAIRED/'inputs.json':'d522b2b2ba96166000286067126175a2e1dc066a7a560e3a7af2f8d1d4bb5ad2',
      PAIRED/'rows.json':'7040aaaba695462d75810cad6843936107467d86b7cb4a921e644ce1c488bdef',
      PAIRED/'visual.json':'154bf209c25938a5af26554f00131d487ee77ac93bf3a747940f3435f58bff79',
      PAIRED/'proof.json':'4a270049d8aa83e1610baf4a402a74a0f02a7137bb9bf54058e82b0ef54162d9',
      m.Z/'motion/index.json':'f96e8ad24707aa235c7d98c477b20a4c50347eae0b0ba2aaf52e27f800e7d4eb',
      m.V/'omni/visual.py':'6b7f82f6e29d28457c50bc97a3d67d919ff29429c0e4d4e9d65ccd2f9ee42aad'}


def png(p):
    with Image.open(p) as f:
        assert (f.mode,f.size,f.format,f.n_frames)==('RGB',(480,320),'PNG',1),p
        return np.asarray(f)


def psnr(x,y,valid):
    err=np.mean((x[valid].astype('d')-y[valid])**2)
    return float(-10*np.log10(max(err/255**2,1.e-12)))


def prepare(src,out):
    assert src.is_dir() and src!=out and src not in out.parents
    assert set(x.name for x in src.glob('*.png'))=={f'{i:03d}_{c}.png' for i,c in KEYS}
    for p,pin in PINS.items():assert sha(p)==pin,p
    proof=read(PAIRED/'proof.json')
    assert proof['views']==proof['gt_canvas_exact']==117 and proof['psnr_max_abs']==0
    assert proof['input_hash']==PINS[PAIRED/'inputs.json']
    out.mkdir(exist_ok=True,parents=True)
    old=read(PAIRED/'inputs.json')
    rows=[]
    assert KEYS==[(r['raw'],r['camera']) for r in old['rows']]
    native=[]
    h=hashlib.sha256()
    for (i,c),r in zip(KEYS,old['rows']):
        filename=f'{i:03d}_{c}.png'
        p=src/filename
        v=geom.V[i,c]
        trial=png(p)
        h.update(trial.tobytes())
        archived=png(PAIRED.parent/'archive5'/filename)
        assert sha(v['image'])==v['sha256']
        real=png(v['image'])
        valid=geom.support(v,'valid')>0
        native.append(dict(raw=i,camera=c,path=str(p),sha256=sha(p),
            valid_psnr=[psnr(x,real,valid) for x in (archived,trial)]))
        dest=out/'canvas'/filename
        dest.parent.mkdir(exist_ok=True)
        frame=Image.fromarray(trial).resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518))
        if not dest.exists():
            frame.save(dest,compress_level=1)
        with Image.open(dest) as check:
            assert check.size==frame.size and check.mode=='RGB' and check.tobytes()==frame.tobytes(),dest
        rec=dict(path=str(dest),sha256=sha(dest))
        rows.append(dict(raw=i,camera=c,images=dict(r['images'],trial=rec)))
    payload=dict(routes=['real','legacy','trial'],rows=rows)
    if (out/'inputs.json').exists():
        assert read(out/'inputs.json')==payload and read(out/'native.json')==native
    else:
        save(out/'native.json',native)
        save(out/'inputs.json',payload)
    assert abs(np.mean([v['valid_psnr'][0] for v in native])-proof['old_psnr'])<1.e-9
    print('117 views ready',h.hexdigest(),flush=True)
    return payload,native,h.hexdigest()


def start_visual(out):
    return subprocess.Popen([str(PY),'-Bu',str(m.V/'omni/visual.py'),str(out),'--threads','2'],
                            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1'))



def geometry(out,payload):
    old=iter(read(PAIRED/'rows.json'))
    motion=read(m.Z/'motion/index.json')['rows']
    index={(r['raw'],r['camera']):r['images'] for r in payload['rows']}
    rows=[]
    for i in HELD:
        ims={}
        for j,c in m.CAM.items():
            ims[j]=[]
            for route in payload['routes']:
                rec=index[i,c][route]
                buf=m.check(rec['path'],rec['sha256'])
                im=cv2.imdecode(np.frombuffer(buf,np.uint8),-1)
                assert im.shape==(480,832,3) and im.dtype==np.uint8
                ims[j].append(im)
        with np.load(io.BytesIO(m.check(m.Z/f'motion/{i:03}.npz',motion[i]['sha256']))) as pack:
            for side,pair in m.SIDES.items():
                p=pack[pair]
                if not len(p):continue
                x,y=p[:,:2],p[:,2:4]
                both=list(zip(ims[1],ims[side]))
                mae=np.stack([abs(m.sample(a,x)-m.sample(b,y)).mean(1) for a,b in both],1)
                difference=np.stack([m.interp(a,x)-m.interp(b,y) for a,b in both],1)
                for owner in np.unique(p[:,4]):
                    sel=p[:,4]==owner
                    if sel.sum()<30:continue
                    actor=m.aliases.get(int(owner),'static')
                    raw=next(old)
                    assert (i,pair,actor,int(sel.sum()))==tuple(raw[k] for k in ('raw','pair','actor','n'))
                    px=None
                    if actor!='static':
                        z=m.shifts(ims,side,p,sel)
                        if 'estimates' in z:
                            px=[a['px'] if a['ok'] else None for a in z['estimates']]
                    row=dict(raw=i,pair=pair,actor=actor,n=int(sel.sum()),px=px,
                        mae=mae[sel].mean(0,dtype='d').tolist(),
                        residual=abs(difference[sel]-difference[sel,:1]).mean((0,2)).tolist())
                    for key in ['mae','residual','px']:
                        actual,prev=row[key],raw[key]
                        if prev is None:
                            assert actual is None
                        else:
                            for a,b in zip(actual[:2],prev[:2]):
                                if b is None:assert a is None
                                else:assert abs(a-b)<1.e-7,(key,i,pair,actor,a,b)
                    rows.append(row)
    assert next(old,None) is None
    save(out/'rows.json',rows)
    return rows


def difference(rows,x):
    d=x[:,-1]-x[:,-2]
    return dict(n=len(d),mean=x.mean(0).tolist(),delta=float(d.mean()),ci=m.interval(rows,d),
        lower=int((d<0).sum()),higher=int((d>0).sum()),blocks=len({r['raw']//10 for r in rows}))


def group(rows):
    out=dict(units=len(rows),frames=len({v['raw'] for v in rows}),points=sum(v['n'] for v in rows))
    for key in ['mae','residual','px']:
        pool=[v for v in rows if v[key] is not None]
        if not pool:continue
        good=np.array([[z is not None for z in v[key]] for v in pool])
        common=[v for v in pool if None not in v[key]]
        stats=dict(eligible=len(pool),matched=good.sum(0).tolist(),common=len(common),rate=good.mean(0).tolist())
        if common:
            values=np.asarray([v[key] for v in common],float)
            stats.update(difference(common,values),p95=np.percentile(values,95,axis=0).tolist())
        if key=='px':
            hits=good[:,2].astype(float)-good[:,1]
            stats.update(rate_delta=float(hits.mean()),rate_ci=m.interval(pool,hits))
        out[key]=stats
    return out


def actors_equal(rows):
    # Bootstrap the time blocks jointly. Ignore draws missing an entire
    # represented actor, rather than changing the target roster in that draw.
    out={}
    picks=np.random.default_rng(65021).integers(20,size=(5000,20))
    for key in ['mae','residual','px']:
        r=[v for v in rows if v[key] is not None and None not in v[key]]
        if not r:continue
        actors=sorted({v['actor'] for v in r})
        means=[]
        delta=[]
        for actor in actors:
            data=[v for v in r if v['actor']==actor]
            x=np.asarray([v[key] for v in data],float)
            means.append(x.mean(0))
            k=np.array([v['raw']//10 for v in data])
            n=np.bincount(k,minlength=20)[picks].sum(1)
            total=np.bincount(k,weights=x[:,2]-x[:,1],minlength=20)[picks].sum(1)
            delta.append(np.divide(total,n,out=np.full(len(n),np.nan),where=n>0))
        d=np.mean(delta,axis=0)
        d=d[np.isfinite(d)]
        mu=np.mean(means,axis=0)
        blocks=len({v['raw']//10 for v in r})
        out[key]=dict(n=len(actors),actors=actors,mean=mu.tolist(),delta=float(mu[-1]-mu[-2]),
                      ci=np.percentile(d,[2.5,97.5]).tolist() if len(d)>=200 and blocks>=4 else None,
                      bootstrap_full_roster=len(d),units=len(r),blocks=blocks)
    return out


def groups(rows):
    pools={}
    for row in rows:
        actor=row['actor']
        kind='static' if actor=='static' else 'vehicle'
        keys={kind,actor,kind+'_'+row['pair']}
        if kind=='vehicle':
            if actor!='a19':keys.add('without_a19')
            if actor!='a7':keys.add('without_a7')
            if actor not in ('a19','a7'):keys.add('without_a19_a7')
        for key in keys:pools.setdefault(key,[]).append(row)
    g={key:group(pools[key]) for key in sorted(pools)}
    assert g['vehicle']['units']==54 and g['vehicle']['px']['eligible']==48
    assert g['vehicle']['px']['matched'][1]==14
    return g,actors_equal(pools['vehicle'])


def visual_summary(out,native):
    old=read(PAIRED/'visual.json')
    result=read(out/'visual.json')
    assert result['routes']==['real','legacy','trial'] and len(result['rows'])==117
    assert result['signature']['inputs_sha256']==sha(out/'inputs.json')
    for key in ['weights','lpips','torch','script_sha256']:
        assert result['signature'][key]==old['signature'][key]
    rows=[]
    for new,prior,ref in zip(result['rows'],old['rows'],native):
        assert all(new[k]==prior[k]==ref[k] for k in ['raw','camera'])
        data=dict(raw=new['raw'],camera=new['camera'],valid_psnr=ref['valid_psnr'])
        for k in ['lpips','psnr','ssim']:
            x=[new['scores'][route][k] for route in ('legacy','trial')]
            assert abs(x[0]-prior['scores']['legacy'][k])<2.e-6,(k,x,prior)
            data[k]=x
        rows.append(data)
    save(out/'quality.json',rows)
    result={}
    for c in ['all',*m.CAM.values()]:
        pool=[v for v in rows if c=='all' or v['camera']==c]
        result[c]={k:difference(pool,np.asarray([v[k] for v in pool],float))
                   for k in ('lpips','psnr','ssim','valid_psnr')}
    return result


def main(src,out):
    payload,native,pixelsha=prepare(src,out)
    proc=start_visual(out)
    try:
        rows=geometry(out,payload)
        g,actors=groups(rows)
    finally:
        status=proc.wait()
    if status:raise RuntimeError(f'CPU image scoring exited {status}')
    vis=visual_summary(out,native)
    identity=pixelsha==read(PAIRED/'proof.json')['old_pixels']
    if identity:
        assert all(abs(z['delta'])<2.e-6 for view in vis.values() for z in view.values())
        for v in rows:
            for k in ['mae','residual','px']:
                if v[k] is not None:assert v[k][1]==v[k][2],(v,k)
    summary=dict(views=117,times=39,trial_pixels=pixelsha,self_comparison=identity,
        visual_routes=['legacy','trial'],routes=payload['routes'],visual=vis,groups=g,actor_equal=actors,
        protocol=dict(canvas='832x480 PIL bilinear to 832x555 crop y38:518; RGB8 full image',
            valid_psnr='480x320 valid pixels at original physical grid',
            unit='one raw, adjacent pair, vehicle or static, >=30 common beams; equal unit weights',
            residual='abs((front-side)-(real_front-real_side)), 8-bit channel mean',
            px='bidirectional local shift in pixels on triple success; rate per eligible unit',
            delta='trial minus legacy',ci='95% percentile paired 10-raw blocks, 5000 replicates seed 65021; null if <4 blocks',
            actor_equal='each represented actor equally weighted. CI keeps full roster draws only, min 200'),
        source=sha(Path(__file__)),frozen={str(k):v for k,v in PINS.items()},
        files={k:sha(out/k) for k in ('inputs.json','native.json','visual.json','rows.json','quality.json')},
        gpu=False)
    save(out/'summary.json',summary)
    print('VERIFIED',out,identity,vis['all'],g['vehicle'],flush=True)


if __name__=='__main__':
    assert __debug__
    if len(sys.argv)!=3:raise SystemExit('score.py INPUT_117_PNG OUTPUT_DIRECTORY')
    main(*(Path(p).resolve() for p in sys.argv[1:]))

