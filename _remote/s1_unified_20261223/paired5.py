"""Independent 5K vs 5K paired supplement, evaluated on reserved times only."""
import hashlib,sys,os,io,subprocess
import cv2
import numpy as np
from PIL import Image
from assemble import A,B,D,W,PY,sha,save,read,Path
from milestone import g,out,root
import compare065 as m
import geometry as geom

dest=g/'paired'
src=m.Z/'omni/all/inputs.json'
held=range(4,199,5)
keys=[(i,c) for i in held for c in m.CAM.values()]
oldpin='916344ee175e300a6926aa1a82d4af4ca2bd2ccdc1ef2f7ea64c714b4d104c8b'
gtpin='c45f1c3d98fbf67ab680e02a337b14b1b81b11c056f8a51fc63d51653d961e04'

def image(p):
    with Image.open(p) as f:
        assert f.mode=='RGB'
        return np.array(f)

def psnr(x,y,k):
    return float(-10*np.log10(np.mean((x[k].astype('d')-y[k])**2)/255**2))

def convert(a):
    return Image.fromarray(a).resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518))

def prep():
    assert len(keys)==117 and sha(src)==read(m.V/'records/consistency.json')['inputs']
    artifact=B/'extension40/historical_scores.json'
    log=read(artifact)['5000']
    assert log['sha256']=='92849861f7c9467f9503076e41de48b53d497240d461698197cf4e9b280bc164'
    validps={(r['raw'],r['camera']):r['psnr'] for r in log['rows']}
    frames={(r['raw'],r['camera']):r['images']['real'] for r in read(src)['rows']}
    raw,real=hashlib.sha256(),hashlib.sha256()
    (dest/'pred').mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,c in keys:
        f=f'{i:03d}_{c}.png'
        v=geom.V[i,c]
        assert not v['train']
        a,b=image(g/'archive5'/f),image(v['image'])
        assert a.shape==b.shape==(320,480,3)
        raw.update(a.tobytes())
        real.update(b.tobytes())
        delta=abs(psnr(a,b,geom.support(v,'valid')>0)-validps[i,c])
        assert delta<1e-9,(i,c,delta)
        ref=frames[i,c]
        assert sha(ref['path'])==ref['sha256']
        assert np.array_equal(image(ref['path']),np.asarray(convert(b)))
        path=dest/'pred'/f
        convert(a).save(path)
        rows.append(dict(raw=i,camera=c,images=dict(real=ref,legacy=dict(path=str(path),sha256=sha(path))),db_delta=delta))
    assert raw.hexdigest()==oldpin and real.hexdigest()==gtpin
    save(dest/'inputs.json',dict(routes=['real','legacy'],rows=rows))
    check=dict(views=len(rows),psnr_max_abs=max(v['db_delta'] for v in rows),
        gt_canvas_exact=117,old_pixels=oldpin,gt_pixels=gtpin,reference=sha(artifact),old_weights=log['sha256'],
        input_hash=sha(dest/'inputs.json'),old_psnr=log['summary']['all']['psnr'])
    save(dest/'proof.json',check)
    print(check)


def group(rows):
    pools={}
    for r in rows:
        a=r['actor']
        name='static' if a=='static' else 'vehicle'
        labels={name,name+'_'+r['pair'],a}
        if name=='vehicle' and a!='a19': labels.add('without_a19')
        for k in labels: pools.setdefault(k,[]).append(r)
    return {k:m.stats(pools[k]) for k in sorted(pools)}

def geometry():
    """Add the legacy 5k predictions to the frozen four-way results."""
    proof=read(dest/'proof.json')
    assert proof['input_hash']==sha(dest/'inputs.json')
    old={(r['raw'],r['camera']):r['images'] for r in read(dest/'inputs.json')['rows']}
    index=read(m.Z/'motion/index.json')
    assert read(out/'score/summary.json')['motion']==sha(m.Z/'motion/index.json')
    rows=iter([r for r in read(out/'score/rows.json') if r['raw']%5==4])
    all5,subset=[],[]
    for i in held:
        ims={}
        for j,c in m.CAM.items():
            ims[j]=[]
            for name in ('real','legacy'):
                f=old[i,c][name]
                a=cv2.imdecode(np.frombuffer(m.check(f['path'],f['sha256']),np.uint8),-1)
                assert a.shape==(480,832,3)
                ims[j].append(a)
        with np.load(io.BytesIO(m.check(m.Z/f'motion/{i:03}.npz',index['rows'][i]['sha256']))) as pack:
            for side,pair in m.SIDES.items():
                p=pack[pair]
                if not len(p): continue
                x,y=p[:,:2],p[:,2:4]
                both=list(zip(ims[1],ims[side]))
                mae=np.stack([abs(m.sample(a,x)-m.sample(b,y)).mean(1) for a,b in both],1)
                d=np.stack([m.interp(a,x)-m.interp(b,y) for a,b in both],1)
                for owner in np.unique(p[:,4]):
                    sel=p[:,4]==owner
                    if sel.sum()<30: continue
                    label=m.aliases.get(int(owner),'static')
                    t=next(rows)
                    assert (t['raw'],t['actor'],t['pair'],t['n'])==(i,label,pair,int(sel.sum()))
                    s=dict(t,mae=mae[sel].mean(0,dtype='d').tolist(),
                           residual=abs(d[sel]-d[sel,:1]).mean((0,2)).tolist(),px=None)
                    if label!='static':
                        z=m.shifts(ims,side,p,sel)
                        if 'estimates' in z:s['px']=[v['px'] if v['ok'] else None for v in z['estimates']]
                    a,b=t.copy(),t.copy()
                    for k in ['mae','residual','px']:
                        if t[k] is None:
                            assert s[k] is None
                            continue
                        assert len(t[k])==4 and s[k][0]==t[k][0]
                        a[k]=s[k]+t[k][1:]
                        b[k]=s[k]+t[k][-1:]
                    all5.append(a)
                    subset.append(b)
    assert next(rows,None) is None
    save(dest/'rows.json',all5)
    return dict(three=group(subset),all5=group(all5),routes=['real','legacy','native','omni','updated'],
                primary=['real','legacy','updated'],source=sha(dest/'rows.json'))

def paired_stats(rows):
    a=np.array([r['scores'] for r in rows],dtype='d')
    d=a[:,1]-a[:,0]
    return dict(n=len(a),mean=a.mean(0).tolist(),delta=float(d.mean()),ci=m.interval(rows,d),
                lower=int((d<0).sum()),higher=int((d>0).sum()))

def by_camera(rows):
    return {c:paired_stats([r for r in rows if c=='all' or r['camera']==c])
            for c in ['all',*m.CAM.values()] if c=='all' or any(r['camera']==c for r in rows)}

def visual():
    assert read(dest/'proof.json')['input_hash']==sha(dest/'inputs.json')
    subprocess.run([PY,'-Bu',m.V/'omni/visual.py',dest,'--threads','2'],check=True,
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    new=read(out/'score/visual.json')
    prev=read(dest/'visual.json')
    for key in ['weights','lpips','torch','script_sha256']:
        assert new['signature'][key]==prev['signature'][key]
    assert new['count']==597 and prev['count']==117
    table={(r['raw'],r['camera']):r['scores'] for r in new['rows']}
    result={}
    for k in ('lpips','psnr','ssim'):
        rows=[dict(raw=x['raw'],camera=x['camera'],scores=[x['scores']['legacy'][k],
              table[x['raw'],x['camera']]['updated'][k]]) for x in prev['rows']]
        result[k]=by_camera(rows)
    return result

def diagnostic():
    """Symmetrically interpolate both old-K predictions to the corrected K grid."""
    new={(r['raw'],r['camera']):r for r in read(g/'same5/images.json')}
    assert len(new)==117
    y,x=np.indices((320,480),dtype='f')
    validpix=(x<479)&(y<319)
    metrics={k:[] for k in ['native_psnr','central_psnr','vehicle_mae','static_mae']}
    sha_old=hashlib.sha256()
    for i,c in keys:
        v=geom.V[i,c]
        im=new[i,c]
        assert im['sha256']==sha(im['path'])
        preds=[image(g/'archive5'/f'{i:03d}_{c}.png'),image(im['path'])]
        sha_old.update(preds[0].tobytes())
        ref=image(v['image'])
        ok=geom.support(v,'valid')>0
        metrics['native_psnr'].append(dict(raw=i,camera=c,scores=[psnr(a,ref,ok) for a in preds]))
        j=list(m.CAM.values()).index(c)+1
        with np.load(D/f'obs/065/{i:03d}_{j}.npz') as data:
            assert np.allclose(np.array(v['K'])[:2,2]-data['K'][:2,2],.375,atol=1e-8,rtol=0)
            center=[cv2.remap(a.astype('f'),x+.375,y+.375,cv2.INTER_LINEAR) for a in preds]
            ok=data['support']&validpix
            gt=data['rgb']
            metrics['central_psnr'].append(dict(raw=i,camera=c,scores=[psnr(a,gt,ok) for a in center]))
            label=data['labels']
            for k,sel in [('vehicle_mae',(label>0)&(label!=255)),('static_mae',label==0)]:
                z=ok&sel
                if z.sum()<30:continue
                pair=[float(np.abs(a[z]-gt[z]).mean(dtype='d')) for a in center]
                metrics[k].append(dict(raw=i,camera=c,scores=pair))
    assert sha_old.hexdigest()==oldpin
    result={k:by_camera(rows) for k,rows in metrics.items()}
    assert abs(result['native_psnr']['all']['mean'][0]-read(dest/'proof.json')['old_psnr'])<1e-9
    save(dest/'diagnostic_rows.json',metrics)
    return result

def run():
    assert read(root/'passed_5000.json')['sha256']==read(g/'confirmed.json')['sha256']
    x=geometry()
    print('registered',x['three']['vehicle'],flush=True)
    u=diagnostic()
    y=visual()
    save(dest/'result.json',dict(**x,diagnostic=u,visual=y,legacy=read(dest/'proof.json'),source_code=sha(Path(__file__)),
         main_score=sha(out/'score/summary.json'),main_visual=sha(out/'score/visual.json'),old_visual=sha(dest/'visual.json')))
    print('paired',y['lpips']['all'])

if __name__=='__main__':
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    {'prep':prep,'score':run}[sys.argv[1]]()
