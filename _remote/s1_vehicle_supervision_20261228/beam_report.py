"""Additional diagnostic. Decompose matched rays into solo vehicle vs scene, retain all failed registrations."""
from pathlib import Path
import os,sys,json,hashlib
import numpy as np
B=Path(__file__).resolve().parent;B9=B.parent/'s1_h35_20261227'
J=Path('/root/autodl-tmp/_wsjob')/B.name
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__
sys.path[:0]=[str(B/'score'),str(B9)]
import bridge as e
from bridge import read,sha,save
import cases as c
from collections import Counter
c.cv2.setNumThreads(1)
items=[r for r in c.prior['rows'] if r['usable']>=30]
assert len(items)==48 and sum(r['usable'] for r in items)==6359
samples=('039_FR_a17','044_FR_a17','049_FR_a17','054_FR_a17','069_FR_a3','074_FR_a3','079_FR_a3','084_FR_a3','089_FR_a3','094_FR_a3')
assert set(samples)=={r['name'] for r in items if r['actor'] in ('a3','a17')}
def data(t):
    u=e.root(t);m=read(u/'manifest.json')
    p=B/'score/records'/(t+'.json')
    summary=read(p)
    assert sha(u/'manifest.json')==summary['manifest'] and summary['label']==t
    assert m['checkpoint']==summary['checkpoint']
    assert sha(c.O/'ref/index.json')==m['ray_index']==summary['ray_index']
    return dict(tag=t,path=u,meta=m,items={r['name']:r for r in summary['units']},scores=summary)
def extract(v,r):
    sides=[];coords=[];n=r['name']
    for j in (1,r['side']):
        key=n+f'_{j}.npz';f=c.O/'ref'/key
        assert sha(f)==e.k.RAYS[key]
        with np.load(f) as a:
            valid=a['valid'];gt=a['z'][valid]
            assert len(gt)==r['usable']
            coords.append(a['canvas'][valid])
            d=dict(beam=a['beam'][valid],core=a['core'][valid],gt=gt)
        f=v['path']/'rays'/key
        assert sha(f)==v['meta']['rays'][key]
        with np.load(f) as a:
            d.update({k:a[k][valid,0] for k in e.k.KEYS})
        sides.append(d)
    assert np.array_equal(sides[0]['beam'],sides[1]['beam'])
    x={k:np.stack([s[k] for s in sides],1) for k in sides[0]}
    z=x['gt']
    tol=.15+.025*z
    for prefix in ('','solo_'):
        err=x[prefix+'z']-z
        covered=x[prefix+'alpha']>=.5
        x.update({prefix+'err':err,prefix+'ok':covered&(abs(err)<=tol),prefix+'covered':covered})
        x[prefix+'hit']=x[prefix+'ok'].all(1)
    x['own']=(x['owner']>=.5).all(1)
    assert int(x['hit'].sum())==v['items'][n]['good']
    assert int(x['own'].sum())==v['items'][n]['id_ok']
    return x,coords
def pool(records):return {k:np.concatenate([r[k] for r in records]) for k in records[0]}
def counts(v):
    z=v['gt']
    d=dict(n=len(z),core=int(v['core'].all(1).sum()),core_hit=int((v['core'].all(1)&v['hit']).sum()),
        own_hit=int((v['own']&v['hit']).sum()),own=int(v['own'].sum()),
        solo_only=int((v['solo_hit']&~v['hit']).sum()),scene_only=int((~v['solo_hit']&v['hit']).sum()),
        owner_mean=v['owner'].mean(0).tolist(),static_mean=v['static'].mean(0).tolist())
    for pre in ('','solo_'):
        err=v[pre+'err'];a=v[pre+'covered'];ok=v[pre+'ok']
        d[pre+'surface']=dict(hit=int(v[pre+'hit'].sum()),covered=int(a.all(1).sum()),good=ok.sum(0).tolist(),
            front_only=int((ok[:,0]&~ok[:,1]).sum()),side_only=int((ok[:,1]&~ok[:,0]).sum()),
            early=(~ok&a&(err<0)).sum(0).tolist(),late=(~ok&a&(err>0)).sum(0).tolist(),weak=(~a).sum(0).tolist())
    return d
def picture(tag,v,r,x,xy,out):
    i=r['raw'];n=r['name']
    # Same clean crops as prior Z25 review. Position and error codes remain separate.
    target=out/f"{tag}_{n}.png"
    ims=[];where=[];codes=[]
    for num,j in enumerate((1,3)):
        im=c.frame('Z05',i,c.m.CAM[j],v['path'],v['meta'])
        x0,y0=(576 if j==1 else 0),288
        ims.append(im[y0:,x0:x0+256])
        q=xy[num]-[x0,y0]
        assert q.min()>=0 and (q<[256,192]).all()
        where.append(q.round(2).tolist())
        flag=np.select([x['ok'][:,num],~x['covered'][:,num],x['err'][:,num]<0],[0,1,2],default=3)
        codes.append(''.join(map(str,(flag+4*x['solo_ok'][:,num]).tolist())))
    im=np.vstack(ims)
    assert im.shape==(384,256,3)
    if not target.exists():assert c.cv2.imwrite(str(target),im)
    assert np.array_equal(im,c.cv2.imread(str(target)))
    proof=dict(file=target.name,sha=sha(target),bytes=target.stat().st_size,codes=codes)
    if tag=='A':proof['xy']=where
    return proof
def paired(x,y):
    a=x['hit'];b=y['hit'];ok=x['covered'].all(1)&y['covered'].all(1)
    def mae(p):
        m=x[p+'covered'].all(1)&y[p+'covered'].all(1)
        return dict(n=int(m.sum()),mean=[np.abs(t[p+'err'][m]).mean(0).tolist() for t in (x,y)] if m.any() else None)
    return dict(gain=int((~a&b).sum()),loss=int((a&~b).sum()),stable=int((a&b).sum()),scene=mae(''),solo=mae('solo_'))
def execute(t):
    v=data(t)
    out=J/'figures';out.mkdir(exist_ok=True)
    rows={};proof={};bank={}
    a=data('A')
    for r in items:
        n=r['name'];x,xy=extract(v,r);base=x if t=='A' else extract(a,r)[0]
        assert np.array_equal(x['beam'],base['beam'])
        bank[n]=(base,x)
        rows[n]=dict(**counts(x),paired_A=paired(base,x),omni=c.depths[n]['good'][2])
        if n in samples:proof[n]=picture(t,v,r,x,xy,out)
    groups={}
    for k,g in v['scores']['groups'].items():
        names=[r['name'] for r in items if (k in ('all',r['pair'],r['actor']) or k.startswith('without_') and k!='without_'+r['actor'])]
        if not names:continue
        base,x=[pool([bank[n][idx] for n in names]) for idx in (0,1)]
        stat=counts(x)
        assert stat['surface']['hit']==g['good'] and stat['n']==g['n']
        groups[k]=dict(**stat,paired_A=paired(base,x),omni=sum(rows[n]['omni'] for n in names))
    assert groups['all']['omni']==5023
    rec=dict(tag=t,manifest=sha(v['path']/'manifest.json'),script=sha(__file__),units=rows,groups=groups,figures=proof,
         description='Each beam must pass both cameras. Solo uses only the target vehicle on the same rays. Codes 0 in tolerance, 1 uncovered, 2 too near, 3 too far. Add 4 when solo passes that view.')
    save(B/'beam'/(t+'.json'),rec)
    print(t,groups['all']['surface'],groups['a3']['solo_only'],groups['a17']['solo_only'])
if __name__=='__main__':
    (B/'beam').mkdir(exist_ok=True)
    for t in sys.argv[1:]:execute(t)
