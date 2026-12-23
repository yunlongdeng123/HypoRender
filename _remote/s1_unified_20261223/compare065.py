"""Frozen 832x480 benchmark. Preflight reproduces the archived S1 / OmniRe comparison."""
import csv,io,sys,os,subprocess
from assemble import A,D,W,PY,sha,read,save,Path
import numpy as np, cv2
V=A.parent/'scene065_consistency_20261221'
Z=W/V.name
sys.path.insert(0,str(V))
from geometry import CAM,SIDES,aliases,check
from evaluate import sample
from control import interp
from alignment import shifts
from summarize import interval
cv2.setNumThreads(1)


def stats(rows):
    out={}
    for key in ['mae','residual','px']:
        pool=[v[key] for v in rows if v[key] is not None]
        if not pool:continue
        good=np.array([[e is not None for e in x] for x in pool])
        ok=good.all(1)
        s=dict(eligible=len(pool),matched=good.sum(0).tolist(),common=int(ok.sum()))
        if ok.any():
            r=[v for v in rows if v[key] is not None and None not in v[key]]
            x=np.array([v[key] for v in r],float)
            s.update(mean=x.mean(0).tolist(),p95=np.percentile(x,95,axis=0).tolist())
            if len({v['raw']//10 for v in r})>=3:
                s['last_minus_s1_ci']=interval(r,x[:,-1]-x[:,1])
        out[key]=s
    return out


def run(folder=None):
    audit=folder is None
    src=Z/'omni/all/inputs.json'
    ref=read(V/'records/consistency.json')
    assert sha(src)==ref['inputs']
    old=read(src)
    routes=['real','native','omni']
    if audit:
        out=D/'control'
        samples=None
    else:
        out=folder/'score'
        proof=read(folder/'eval.json')
        samples={(r['raw'],r['camera']):r for r in proof['images']}
        assert len(samples)==len(proof['images'])==(18 if proof['engineering'] else 597)
        routes.append('updated')
    out.mkdir(exist_ok=True,parents=True)
    selected=[]
    for v in old['rows']:
        r,c=v['raw'],v['camera']
        if not audit and (r,c) not in samples:continue
        images={k:v['images'][k] for k in routes[:3]}
        if not audit:images['updated']={k:samples[r,c][k] for k in ['path','sha256']}
        selected.append(dict(raw=r,camera=c,images=images))
    book={(r['raw'],r['camera']):r['images'] for r in selected}
    assert len(book)==len(selected)==(597 if audit else len(samples))
    index=read(Z/'motion/index.json')
    rows=[]
    for i in sorted(set(i for i,c in book)):
        ims={}
        for j,c in CAM.items():
            imgs=[]
            for name in routes:
                rec=book[i,c][name]
                b=check(rec['path'],rec['sha256'])
                im=cv2.imdecode(np.frombuffer(b,np.uint8),-1)
                assert im.shape==(480,832,3)
                imgs.append(im)
            ims[j]=imgs
        with np.load(io.BytesIO(check(Z/f'motion/{i:03}.npz',index['rows'][i]['sha256']))) as pack:
            for side,pair in SIDES.items():
                p=pack[pair]
                if not len(p):continue
                a,b=p[:,:2],p[:,2:4]
                both=list(zip(ims[1],ims[side]))
                mae=np.stack([abs(sample(x,a)-sample(y,b)).mean(1) for x,y in both],1)
                diff=np.stack([interp(x,a)-interp(y,b) for x,y in both],1)
                for owner in np.unique(p[:,4]):
                    sel=p[:,4]==owner
                    if sel.sum()<30:continue
                    group=aliases.get(int(owner),'static')
                    px=None
                    if group!='static':
                        match=shifts(ims,side,p,sel)
                        if 'estimates' in match:
                            px=[x['px'] if x['ok'] else None for x in match['estimates']]
                    rows.append(dict(raw=i,pair=pair,actor=group,n=int(sel.sum()),px=px,
                        mae=mae[sel].mean(0,dtype='d').tolist(),
                        residual=abs(diff[sel]-diff[sel,:1]).mean((0,2)).tolist()))
        if i%50==0:print(i,len(rows),flush=True)
    buckets={}
    for v in rows:
        t=v['actor']
        k='static' if t=='static' else 'vehicle'
        names={k,k+'_'+v['pair'],k+('_held' if v['raw']%5==4 else '_fit'),t}
        if k=='vehicle' and t!='a19':names.add('without_a19')
        for name in names:buckets.setdefault(name,[]).append(v)
    groups={k:stats(buckets[k]) for k in sorted(buckets)}
    if len(book)==597:
        for name in ['vehicle','static','without_a19','vehicle_held','vehicle_fit']:
            target=ref['groups'][name]
            for key in ['residual','mae']:
                np.testing.assert_allclose(groups[name][key]['mean'][:3],np.array(target[key]['mean'])[[0,1,4]],rtol=0,atol=1e-6)
        if audit:
            assert groups['vehicle']['px']['common']==181
            np.testing.assert_allclose(groups['vehicle']['px']['mean'][1:],ref['groups']['vehicle']['native_pair']['mean'],atol=1e-8)
    save(out/'inputs.json',dict(routes=routes,rows=selected))
    save(out/'rows.json',rows)
    save(out/'summary.json',dict(routes=routes,groups=groups,views=len(book),rows=len(rows),audit=audit,
        source=sha(A/'compare065.py'),archived_inputs=sha(src),motion=sha(Z/'motion/index.json')))
    print('PASS',routes,groups.get('vehicle'))
    if not audit:
        subprocess.run([PY,'-Bu',V/'omni/visual.py',out,'--threads','2'],check=True,
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))


if __name__=='__main__':
    assert __debug__
    run(None if sys.argv[1]=='audit' else Path(sys.argv[1]).resolve())

