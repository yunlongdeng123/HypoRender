"""Five physical 5K time points. Run hyporender-cpu/bin/python -B five_pair.py after finish.py."""
import io
import os
import sys
import subprocess
import json
import hashlib
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
ROOT=Path(__file__).resolve().parent
AUDIT=ROOT.parent/'s1_side_audit_20261225'
ROUTES=['real','legacy','fov','road','omni']
RAWS=(4,39,119,134,194)


def photometry():
    # The CPU environment runs the historical motion protocol. The other
    # existing interpreter has the exact skimage release needed for five.py.
    sys.path.insert(0,str(AUDIT))
    import five as f
    assert f.RAWS==RAWS and Path(f.__file__).resolve()==AUDIT/'five.py'
    out=[]
    for row in json.load(sys.stdin):
        result=dict(raw=row['raw'],view=row['view'],scores={},sha256={},canvas={})
        for name in ROUTES:
            rgb,digest=f.read(row['paths'][name])
            result['sha256'][name]=digest
            result['canvas'][name]=hashlib.sha256(rgb.astype('uint8').tobytes()).hexdigest()
            if name=='real':
                gt=rgb
            else:
                result['scores'][name]=f.score(gt,rgb)[0]
        out.append(result)
    print(json.dumps(dict(rows=out,versions=dict(pillow=f.PIL.__version__,
          skimage=f.skimage.__version__,numpy=f.np.__version__)),allow_nan=False))


def main():
    import score as s
    from score import W, m, np, sha, read, save, cv2, Image
    pins={**s.PINS,
          AUDIT/'five.py':'7e5650e95f6930f7a7aed05f795703d2a3e72cad4fecba5c1b1589fba5d1ec90',
          AUDIT/'records/five.json':'3adbffe809b95596896b61fc1d1e4d5ba042e52cf9c28886ed97301c53050bd7'}
    for path,pin in pins.items():
        assert sha(path)==pin,path
    prior=read(AUDIT/'records/five.json')
    bykey=lambda data:{(r['raw'],r['camera']):r for r in data}
    files={'fov':W/'s1_ablate_20261223/fov','road':W/'s1_road_fov_20261225/road'}
    inputs,native,quality,geo,signatures={},{},{},{},{}
    for name,folder in files.items():
        src=folder/'score_pred'
        signatures[name]=sha(src/'summary.json')
        assert signatures[name]==read(folder/'result.json')['scores']['pred']
        report=read(src/'summary.json')
        assert report['views']==117 and report['routes']==['real','legacy','trial']
        for path,digest in report['files'].items():
            assert sha(src/path)==digest,path
        native[name]=bykey(read(src/'native.json'))
        quality[name]=bykey(read(src/'quality.json'))
        inputs[name]=bykey(read(src/'inputs.json')['rows'])
        assert set(native[name])==set(quality[name])==set(inputs[name])==set(s.KEYS)
        geo[name]=[r for r in read(src/'rows.json') if r['raw'] in RAWS]
    assert signatures['fov']=='5257753417cc814cf02951a9bc1db496a166101905e62c0a451c4e3f08b8e0d5'
    cameras=prior['source']['cameras']
    assert set(cameras.values())==set(m.CAM.values())
    specs=[]
    for r in prior['rows']:
        i,v=r['raw'],r['view']
        c=cameras[v]
        key=(i,c)
        paths={'real':s.geom.V[key]['image'],
               'legacy':str(s.PAIRED.parent/'archive5'/f'{i:03d}_{c}.png'),
               'omni':str(W/AUDIT.name/'omni5'/f'{i:03d}_{v}.png')}
        for k in files:
            rec=native[k][key]
            assert sha(rec['path'])==rec['sha256']
            paths[k]=rec['path']
        specs.append(dict(raw=i,view=v,paths=paths))
    assert len(specs)==15 and {(r['raw'],r['view']) for r in specs}=={(i,v) for i in RAWS for v in cameras}
    run=subprocess.run([str(s.PY),'-B',str(Path(__file__).resolve()),'--photometry'],
        check=True,text=True,input=json.dumps(specs),stdout=subprocess.PIPE,timeout=300)
    photo=json.loads(run.stdout)
    rows=photo['rows']
    assert len(rows)==len(specs)
    canvases={}
    for item,r,ref in zip(specs,rows,prior['rows']):
        i,v=r['raw'],r['view']
        key=(i,cameras[v])
        assert (i,v)==(ref['raw'],ref['view'])==(item['raw'],item['view'])
        for name,old in [('real','gt'),('legacy','s1'),('omni','omni')]:
            assert r['sha256'][name]==ref['sha256'][old],(i,v,name)
            if name!='real':
                for metric in ('psnr','ssim','mse'):
                    assert abs(r['scores'][name][metric]-ref[old][metric])<1e-7,(i,v,name,metric)
        for k in files:
            for metric in ('psnr','ssim'):
                values=[r['scores'][n][metric] for n in ('legacy',k)]
                np.testing.assert_allclose(values,quality[k][key][metric],atol=2e-6,rtol=0)
        images=[]
        for k in ROUTES:
            with Image.open(item['paths'][k]) as f:
                rgb=f.convert('RGB').resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518))
            assert hashlib.sha256(rgb.tobytes()).hexdigest()==r['canvas'][k]
            bgr=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2BGR)
            if k!='omni':
                for arm in (files if k in ('real','legacy') else [k]):
                    src=inputs[arm][key]['images'][k if k in ('real','legacy') else 'trial']
                    raw=m.check(src['path'],src['sha256'])
                    assert np.array_equal(bgr,cv2.imdecode(np.frombuffer(raw,np.uint8),-1))
            images.append(bgr)
        canvases[key]=images

    def aggregate(pool):
        return dict(n=len(pool),**{k:{metric:float(np.mean([r['scores'][k][metric] for r in pool]))
                    for metric in ('psnr','ssim','mse')} for k in ROUTES[1:]})
    visual={'all':aggregate(rows)}
    visual.update({v:aggregate([r for r in rows if r['view']==v]) for v in cameras})
    by_raw={str(i):aggregate([r for r in rows if r['raw']==i]) for i in RAWS}
    units=[]
    motion=read(m.Z/'motion/index.json')['rows']
    for i in RAWS:
        images={j:canvases[i,c] for j,c in m.CAM.items()}
        with np.load(io.BytesIO(m.check(m.Z/f'motion/{i:03d}.npz',motion[i]['sha256']))) as pack:
            for side,pair in m.SIDES.items():
                p=pack[pair]
                if not len(p):continue
                x,y=p[:,:2],p[:,2:4]
                both=list(zip(images[1],images[side]))
                mae=np.stack([abs(m.sample(a,x)-m.sample(b,y)).mean(1) for a,b in both],1)
                diff=np.stack([m.interp(a,x)-m.interp(b,y) for a,b in both],1)
                for owner in np.unique(p[:,4]):
                    sel=p[:,4]==owner
                    if sel.sum()<30:continue
                    actor=m.aliases.get(int(owner),'static')
                    px=None
                    if actor!='static':
                        z=m.shifts(images,side,p,sel)
                        if 'estimates' in z:
                            px=[v['px'] if v['ok'] else None for v in z['estimates']]
                    row=dict(raw=i,pair=pair,actor=actor,n=int(sel.sum()),px=px,
                        mae=mae[sel].mean(0,dtype='d').tolist(),
                        residual=abs(diff[sel]-diff[sel,:1]).mean((0,2)).tolist())
                    for name in files:
                        ref=geo[name][len(units)]
                        assert all(row[k]==ref[k] for k in ('raw','actor','pair','n'))
                        for metric in ('mae','residual','px'):
                            if row[metric] is None:
                                assert ref[metric] is None
                                continue
                            for h,b in zip((0,1,ROUTES.index(name)),ref[metric]):
                                a=row[metric][h]
                                if a is None or b is None:assert a is b
                                else:assert abs(a-b)<1e-7,(i,actor,metric,name)
                    units.append(row)
    assert len(units)==len(geo['fov'])==len(geo['road'])==17
    vehicle=[r for r in units if r['actor']!='static']
    assert len(vehicle)==7
    def summarize(pool):
        out=dict(units=len(pool),times=len({r['raw'] for r in pool}),points=sum(r['n'] for r in pool))
        for metric in ('mae','residual'):
            out[metric]=np.mean([r[metric] for r in pool],axis=0).tolist()
        return out
    groups={}
    for kind in ('vehicle','static'):
        pool=[r for r in units if (r['actor']=='static')==(kind=='static')]
        groups[kind]=summarize(pool)
        for pair in ('LF','FR'):
            groups[kind+'_'+pair]=summarize([r for r in pool if r['pair']==pair])
    for actor in sorted({r['actor'] for r in vehicle}):
        groups[actor]=summarize([r for r in vehicle if r['actor']==actor])
    eligible=[r for r in vehicle if r['px'] is not None]
    def matched(names):
        idx=[ROUTES.index(n) for n in names]
        ok=np.array([[r['px'][i] is not None for i in idx] for r in eligible])
        common=[r for r,keep in zip(eligible,ok.all(1)) if keep]
        val=np.array([[r['px'][i] for i in idx] for r in common])
        return dict(routes=names,eligible=len(eligible),matched=ok.sum(0).tolist(),rate=ok.mean(0).tolist(),
            common=len(common),common_rate=len(common)/len(eligible),
            mean=val.mean(0).tolist() if common else None,
            p95=np.percentile(val,95,axis=0).tolist() if common else None,
            keys=[[r['raw'],r['pair'],r['actor']] for r in common])
    registration={'all':matched(ROUTES)}
    registration.update({name+'_omni':matched(['real',name,'omni']) for name in ROUTES[1:4]})
    assert registration['all']['eligible']==7 and registration['all']['matched'][:3]==[7,2,2]
    result=dict(routes=ROUTES,visual=visual,by_raw=by_raw,quality=rows,groups=groups,registration=registration,
        rows=units,versions=photo['versions'],sha256=dict(score_summaries=signatures,source=sha(__file__),
            score=sha(s.__file__),five=sha(AUDIT/'five.py'),reference=sha(AUDIT/'records/five.json'),
            motion=sha(m.Z/'motion/index.json')),
        protocol=dict(split='All S1 held out. OmniRe fit. Same five physical times at 5K.',
            visual='five.py read + score. Physical RGB 480x320 -> 832x555 PIL bilinear crop y38:518. Per-image means.',
            geometry='score.py motion and matching in BGR. Equal weights per raw, camera pair and actor or static. Minimum 30 common beams.',
            residual='mean abs((front-side) - (front-side)real) on RGB8',
            registration='Bidirectional local 2D shift in canvas pixels. Means and P95 on common successes only. Missing estimates excluded from eligible.'))
    out=ROOT/'records/five_pair.json'
    out.parent.mkdir(exist_ok=True)
    save(out,result)
    assert read(out)==result
    print('VERIFIED',sha(out),visual,groups['vehicle'],groups['static'],registration,flush=True)


if __name__=='__main__':
    assert __debug__ and not Path('/dev/nvidia0').exists()
    if sys.argv[1:]==['--photometry']:photometry()
    elif len(sys.argv)==1:main()
    else:raise SystemExit('Use hyporender-cpu/bin/python -B five_pair.py')
