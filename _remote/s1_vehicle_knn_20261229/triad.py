"""Paired Z, B0, B1 on the same cases. Geometry comparisons never condition on a single winner."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
B=Path(__file__).resolve().parent
L=B.parent/'s1_vehicle_lr_20261228'
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def summary(tag):
    assert tag in ('K05','K10')
    part=tag[1:]
    l='L'+part
    files={}
    def pair(k):
        def source(root,t):
            if k=='quality_lr' and part=='05':f=k+'.json'
            else:f=k+'_'+t+'.json'
            p=root/f
            files[str(p.relative_to(B.parent))]=sha(p)
            return read(p)
        return source(L,l),source(B,tag)
    z,g=pair('stage_geometry')
    a,b=pair('quality_lr')
    w,v=pair('whole')
    r,d=pair('rescue_road')
    order=[z['order'][0],l,tag]
    assert z['order'][1]==l and g['order']==[l,tag] and b['order'][:2]==g['order']
    assert g['checkpoints'][0]==z['checkpoints'][1] and g['checkpoints']==v['checkpoints']==d['checkpoints']
    def triple(x,y,tol=1.e-7):
        assert abs(x[1]-y[0])<tol,(x,y)
        return [x[0],x[1],y[1]]
    def group(t):
        return {k:triple(z['groups'][t][k],g['groups'][t][k]) for k in ('success','le2','good','solo_good','covered','residual')}
    actors={k:group(k) for k in g['groups'] if g['groups'][k].get('eligible')}
    for k,u in actors.items():
        for key,line in u.items():
            np.testing.assert_allclose(g['vs_z']['groups'][k][key],line[::2],atol=1e-7,rtol=0)
    valid={}
    assert len(z['rows'])==len(g['rows'])==54
    for x,y in zip(z['rows'],g['rows']):
        assert x['name']==y['name']
        if 'px' in x:
            assert x['px'][1]==y['px'][0]
            valid[x['name']]=x['px']+y['px'][1:]
    assert len(valid)==48
    joint=np.array([row for row in valid.values() if None not in row])
    common=dict(n=len(joint),px_mean=joint.mean(0).tolist(),px_p95=np.percentile(joint,95,axis=0).tolist())
    assert a['order'][1]==l and len(a['rows'])==len(b['rows'])==377
    for x,y in zip(a['rows'],b['rows']):
        assert x['key']==y['key'] and x['crop_lpips'][1]==y['crop_lpips'][0]
    quality={k:triple(a['summary'][k]['crop_lpips']['means'],b['summary'][k]['crop_lpips']['means']) for k in ('actor_mean','all','a17','a3','a7','a9','without_a19')}
    photo={m:triple(w['summary']['all'][m]['mean'],v['summary']['all'][m]['mean'],1.e-5) for m in ('psnr','ssim_y','lpips')}
    road={k:triple(r['groups']['all'][k],d['groups']['all'][k]) for k in ('covered','good')}
    road['visible_good']=triple(z['road']['visible']['good'],g['road']['visible']['good'])
    for t in ('covered','good'):
        cell=d['recovery']['groups']['all'][t]
        u=np.array(cell['table'])
        assert u.shape==(2,2,2) and u.sum()==33607
        assert [int(np.take(u,1,axis=i).sum()) for i in range(3)]==road[t]
        assert u[1,0,1]==cell['recovered'] and u[1,1,0]==cell['new_loss']
    return dict(order=order,checkpoints=z['checkpoints']+g['checkpoints'][1:],sources=files,quality=quality,
        whole=photo,actors=actors,joint=common,registrations=valid,road=road,
        static_residual={p:triple(z['static'][p]['residual'],g['static'][p]['residual']) for p in ('all','LF','FR')})
if __name__=='__main__':
    for tag in sys.argv[1:]:
        result=summary(tag)
        out=B/f'triad_{tag}.json'
        msg=json.dumps(result,allow_nan=False,indent=1)+'\n'
        if out.exists():assert msg==out.read_text()
        else:out.write_text(msg)
        print(tag,result['quality']['actor_mean'],result['actors']['all'],result['joint'],result['road'])
