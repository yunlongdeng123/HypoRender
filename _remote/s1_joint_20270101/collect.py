"""Verify training from complete server-side logs and emit small paired receipts."""
from pathlib import Path
import sys,os,math,json,hashlib,statistics as st
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import run as task
from run import J,D,G,H,V,read,sha,free,ARMS,STOP
sys.path.insert(0,str(V))
import gates,check_steps as audit

def lines(p):
    return [json.loads(q) for q in p.read_bytes().splitlines()]

def check_arm(arm,stage,reference):
    root=D/arm/stage
    replay=stage=='replay'
    start=600 if replay else 0
    digest=hashlib.sha256()
    assert read(root/'protocol.json')==dict(arm=arm,stage=stage,plan=sha(D/'plan.json'))
    final,ck,restore=audit.stage_info(root,'smoke' if replay else None,start,STOP,True,True,True)
    item=audit.scan(root,start,STOP,True,audit.schedule(STOP),final,reference,digest)
    assert final['origin']['mode']=='from_original_initialization' and final['origin']['seed']==0
    rows=lines(root/'steps.jsonl')
    for r in rows:
        q=r['stats']
        assert r['step']==q['visibility_step']
        assert q['center_injected']==(q['center_available'] if arm=='center' else 0.)
        assert q['visibility_pixels']>=0
        assert all(math.isfinite(q[k]) and q[k]>=0 for k in ('center_available','center_positive','center_negative','visibility_free'))
    item.update(checkpoint=ck,restore=restore,sampling=digest.hexdigest(),steps=sha(root/'steps.jsonl'),
        wall=final['wall_seconds'],counters=final['counters'],last={k:rows[-1][k] for k in ('dynamic_points','static_points','step')})
    if replay:
        item['verification']=read(root/'restore.json')
        return item
    cfg=read(J/'runtime/config_C.json')
    assert cfg['lambda_identity']==.1 and cfg['editable_identity_ramp_end']==2000
    def grad(rows):
        a=[r['stats']['center_positive'] for r in rows]
        b=[r['stats']['center_negative'] for r in rows]
        both=[neg/pos for neg,pos in zip(b,a) if pos>0 and neg>0]
        norm=[r['stats']['center_injected']*.1*r['step']/2000 for r in rows]
        return dict(n=len(a),body=sum(i>0 for i in a),free=sum(i>0 for i in b),both=len(both),
            body_median=st.median(a),free_median=st.median(b),
            free_body_median=st.median(both) if both else None,
            lower_one_percent=sum(v<.01 for v in both),
            active=sum(v>0 for v in norm),scaled_median=st.median(norm),scaled_max=max(norm))
    item['gradient']={key:grad([r for r in rows if key=='all' or r['camera_name']==key]) for key in ('all',*audit.CAMS)}
    item['phases']={name:grad(subset) for name,subset in [('low',rows[:499]),('high',rows[499:])]}
    item['audit']=lines(root/'gradient_audit.jsonl')
    item['before']=lines(root/'before_growth.jsonl')
    item['topology']=lines(root/'topology.jsonl')
    item['lr']=lines(root/'lr.jsonl')
    item['first']=rows[0]['loss']
    item['loss50']=st.mean(r['loss'] for r in rows[-50:])
    item['data']={k:sha(root/k) for k in ('rgb_input.json','frozen_training_witnesses.pt','confidence_receipt.json','transform.json')}
    assert item['observed_views']==597 and item['topology'][0]['step']==600
    print(arm,stage,item['cuda_seconds'],item['gradient']['all'],item['last'],flush=True)
    return item

def paired(values):
    baseline,candidate=zip(*values)
    ds=[b-a for a,b in values]
    return dict(baseline=st.mean(baseline),candidate=st.mean(candidate),delta=st.mean(ds),
                ci95=gates._interval(ds),n=len(ds),lower=sum(d<0 for d in ds),higher=sum(d>0 for d in ds))

def supports():
    import numpy as np
    from policy import bucket
    seq=audit.schedule(STOP)
    C=J.parent/'s1_conflict_20270101/coordinates'
    W=J.parent/V.name/'contour'
    manifest=read(W/'manifest.json')
    assert sha(W/'manifest.json')==task.protocol()['evidence']
    check=read(C/'manifest.json')
    assert sha(C/'manifest.json')=='438c2a551e39fcf242b0cb9083f2bb1eb7bb85da3ab8f1492369df3dd95de8a7'
    out={}
    for row in check['rows']:
        name,i,k=row['name'],row['raw'],row['k']
        assert k in (1,2)
        key=f'{i:03}_{k}.npz'
        assert sha(W/key)==manifest['files'][key]['sha'] and sha(C/row['file'])==row['sha']
        with np.load(C/row['file']) as z,np.load(W/key) as g:
            y,x=z['y'],z['x']
            kind=g['typ'][y,x].copy()
            ok=g['weight'][y,x]>0
            ok&=(kind>=3)|(bucket(np,g['z'][y,x])>=0)
            kind[~ok]=0
            index=480*y+x
            _,uid=np.unique(index,return_index=True)
            counts=np.bincount(kind,minlength=5).tolist()
            coarse=np.bincount(kind[uid],minlength=5).tolist()
            assert sum(counts)==row['n']
        samples=[j for j,s in enumerate(seq) if j and s[:2]==(i,audit.CAMS[k])]
        out.setdefault(name,[]).append(dict(raw=i,cam=k,steps=samples,native=counts,grid=coarse))
    return out

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    free()
    assert read(D/'plan.json')==task.protocol()
    train={};details={};files={}
    for arm in ARMS:
        ref={}
        train[arm]=check_arm(arm,'smoke',ref)
        if arm=='center':
            train['replay']=check_arm(arm,'replay',ref)
        out=D/arm/'render'
        info=read(out/'finished.json')
        assert info['checkpoint']==train[arm]['checkpoint'] and info['updates']==0
        assert info['metrics']==sha(out/'metrics.json') and info['code']==sha(H/'measure.py')
        files[arm]=info
        m=read(out/'metrics.json')
        assert m['views']==90 and m['step']==STOP and m['max_closure']<.001 and len(m['actors'])==14
        for n,z in m['cases'].items():
            assert z['image']==sha(out/(n+'.png')) and len(z['frames'])==7
        assert sum(t['shifts'] for t in m['actors'].values())==166
        samples=m.pop('samples')
        m['images']=len(samples)
        details[arm]=m
    a,b=ARMS
    for k in ('sampling','lr','observed_views'):
        assert train[a][k]==train[b][k],k
    assert abs(train[a]['first']-train[b]['first'])<1e-4
    for k in ('rgb_input.json','transform.json','confidence_receipt.json'):
        assert train[a]['data'][k]==train[b]['data'][k],k
    assert details[a]['sources']==details[b]['sources']
    uid=read(D/'centers.json')
    assert uid['code']==sha(H/'centers.py') and all(uid[k]==train[k]['checkpoint'] for k in ARMS)
    photos=read(D/'photo.json')
    assert photos['hashes']=={t:files[t]['metrics'] for t in ARMS}
    assert (photos['active'],photos['cars'])==(90,14)
    assert photos['script']==sha(H/'photo_pairs.py')
    photo_rows=photos.pop('rows')
    assert len(photo_rows)==90 and len({(t['actor'],t['camera'],t['raw']) for t in photo_rows})==90
    keys=sorted(photos['actors'])
    dx={}
    for name in keys:
        q=[details[t]['actors'][name]['metrics'] for t in ARMS]
        assert all(q[0][k]['n']==q[1][k]['n'] for k in q[0])
        dx[name]={t:{**{k:val['mean'] for k,val in d.items()},**photos['actors'][name][t]} for d,t in zip(q,ARMS)}
    comp={}
    for k in dx[keys[0]][a]:
        pairs=[(dx[n][a][k],dx[n][b][k]) for n in keys if dx[n][a][k] is not None and dx[n][b][k] is not None]
        if pairs:comp[k]=paired(pairs)
    for name in ['a1','a17']:
        x,y=[details[t]['cases'][name] for t in ARMS]
        assert [r['i'] for r in x['frames']]==[r['i'] for r in y['frames']]
        assert all(x['metrics'][k]['n']==y['metrics'][k]['n'] for k in x['metrics'])
    support=supports()
    for actor,frames in support.items():
        for row in frames:
            for tag in ARMS:
                m=details[tag]['cases'][actor]
                q=next(r['pressure'] for r in m['frames'] if r['i']==row['raw'])
                assert q['cells']==sum(row['grid']) and q['eligible']==sum(row['grid'][1:])
                assert q['active']==sum(q['by_type'])<=q['eligible']
    assert sha(J/'fit1/20000/complete_020000.pt')==task.SEED
    record=dict(support=support,centers=uid,protocol=task.protocol(),training=train,render=details,photo=photos,files=files,paired=comp,
            photo_sha=sha(D/'photo.json'),frozen_verified=True,free=free(),
            code={n:sha(H/n) for n in ('collect.py','measure.py','short.sh','photo_pairs.py')})
    (H/'evidence.json').write_bytes((json.dumps(record,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode())
    print('PASS',sha(H/'evidence.json'),flush=True)
if __name__=='__main__':main()
