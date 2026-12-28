from pathlib import Path
import hashlib,json,numpy as np
D=Path(__file__).resolve().parent
read=lambda name:json.loads((D/(name+'.json')).read_bytes())
def summary(tag):
    return read('score/records/'+tag)
a=read('quality')
c=read('quality_control')
metrics=['crop_lpips','psnr','ssim','mae','detail','core','edge','ring']
assert a['order']==['A','P05','Z25','Omni']
assert c['order']==['A','Z25','Omni']
for x,y in zip(a['rows'],c['rows']):
    assert (x['key'],x['xyxy'],x['n'])==(y['key'],y['xyxy'],y['n'])
    for k in metrics:
        assert all(u==v or abs(u-v)<.00002 for u,v in zip([x[k][0],*x[k][2:]],y[k]))
def paired(rows,seed=65):
    blocks=sorted(set(v['raw']//10 for v in rows))
    rng=np.random.default_rng(seed)
    ids=rng.integers(0,len(blocks),size=(5000,len(blocks)))
    result=dict(n=len(rows),blocks=blocks)
    for k in metrics:
        parts=[np.asarray([q[k][1]-q[k][0] for q in rows if q['raw']//10==j and None not in q[k][:2]]) for j in blocks]
        x=np.concatenate(parts);n=np.array([len(z) for z in parts]);total=np.array([z.sum() for z in parts])
        if not len(x):continue
        ok=n[ids].sum(1)>0
        boot=total[ids].sum(1)[ok]/n[ids].sum(1)[ok]
        result[k]=dict(n=len(x),mean=float(x.mean()),p95_interval=np.percentile(boot,[2.5,97.5]).tolist() if len(blocks)>=5 else None)
    return result
out={'source':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'quality':hashlib.sha256((D/'quality.json').read_bytes()).hexdigest(),
     'protocol':'Delta trial minus baseline. Group raw//10 across all observations. Resample nonempty whole time blocks with replacement, 5000 draws, percentile interval if >=5 blocks. Single-scene sensitivity only.','groups':{}}
for key in ['all','a17','a3','a7','a9','others','without_a19']:
    rows=[x for x in a['rows'] if key=='all' or x['actor']==key or key=='others' and x['actor'] not in ('a17','a3') or key=='without_a19' and x['actor']!='a19']
    out['groups'][key]=paired(rows)
out['actors']={k:{m:v[m]['means'][:2] for m in metrics if m in v} for k,v in a['summary'].items() if k[1:].isdigit()}
out['sensitivity']={k:{key:summary(key)['groups'][k]['good'] for key in ('A','P05')} for k in ['all','without_a19','a17','a3','a7']}
(D/'paired.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n',encoding='utf-8')
for k,v in out['groups'].items():print(k,v['n'],v['crop_lpips'],v['mae']['mean'])
