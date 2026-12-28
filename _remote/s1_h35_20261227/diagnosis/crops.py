"""Export ten paired crops, keeping failed registrations and per-view depth outcomes. CPU only."""
from pathlib import Path
import sys
import os
here=Path(__file__).resolve().parent
root=here.parent
sys.path[:0]=[str(root),str(root/'coord/vehicle_depth')]
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
import cases as c
import audit
import numpy as np
from bindings import save, sha, read
c.vis=c.J/'diagnosis'
c.vis.mkdir(exist_ok=True)
src=[r for r in c.prior['rows'] if r['actor'] in ('a3','a17') and r['usable']>=30]
c.samples=[q['name'] for q in src]
assert len(src)==10 and all(r['side']==3 for r in src)
def overlay(x):
    good=x['hit']
    solo=x.get('solo_hit')
    out={'both':int(good.sum()),'unit':len(good),'one':x['ok'].sum(0).tolist()}
    if solo is not None:
        out.update(solo=int(solo.sum()),loss=int((solo&~good).sum()),gain=int((~solo&good).sum()))
    labels=[]
    for k in [0,1]:
        s=x['ok'][:,k]
        flags=np.select([s,~x['covered'][:,k],x['err'][:,k]<0],[0,1,2],default=3)
        if solo is not None:flags=flags+4*(~s&x['solo_ok'][:,k])
        labels.append(''.join(map(str,flags.tolist())))
    out['class']=labels
    out['status']=''.join(map(str,(good*1 if solo is None else (2*solo+good)).tolist()))
    return out
def run(tag):
    t=None
    if tag.startswith('Z'):
        t=int(tag[1:])*1000
        base=c.J/'scale_z'/str(t)/'eval'
        info=read(base/'manifest.json')
        records,groups,cert=audit.load(t)
    else:
        assert tag in ('Omni','real')
        base=None
        info={}
    hist={a['name']:a for a in read(root/'cases'/(tag+'.json'))['rows']}
    rows={}
    for r in src:
        k=r['name']
        q=c.measure(tag,r,base,info)
        assert all(q[v]==hist[k][v] for v in hist[k]),k
        tiles=[];loc=[]
        for j in (1,3):
            f=k+'_'+str(j)+'.npz'
            assert sha(c.O/'ref'/f)==c.idx['paths'][str(r['raw']).zfill(3)+'_'+c.m.CAM[j]][f]
            with np.load(c.O/'ref'/f) as a:
                pts=a['canvas'][a['valid']]
            im=c.frame(tag,r['raw'],c.m.CAM[j],base,info)
            assert im.shape[0:2]==(480,832)
            x=576 if j==1 else 0
            y=288
            tiles.append(im[y:,x:x+256])
            loc.append((pts-[x,y]).round(2).tolist())
        name=c.vis/('pair_'+k+'_'+tag+'.png')
        data=np.vstack(tiles)
        assert c.cv2.imwrite(str(name),data) and np.array_equal(c.cv2.imread(str(name)),data)
        q.update(file=name.name,sha=sha(name),bytes=name.stat().st_size,xy=loc)
        assert np.all(np.array(q['xy'])<np.array([256,192])) and np.min(q['xy'])>=0
        if t:
            row,x,o=records[k]
            assert row['usable']==q['usable']
            g=audit.digest(x)
            q['depth']=overlay({a:v[...,1] for a,v in g.items() if a in ('hit','ok','solo_hit','solo_ok','covered','err')})
            assert q['depth']['both']==row['depth'][1]['good']
        if tag=='Omni':
            d=c.depth.measure(r)
            good=d['alpha'][:,:,0,2]>=.5
            err=d['z'][:,:,0,2]-d['ref']
            ok=good&(abs(err)<=.15+.025*d['ref'])
            q['depth']=overlay(dict(covered=good,err=err,ok=ok,hit=ok.all(1)))
            assert q['depth']['both']==q['good']
        rows[k]=q
    res={'script':sha(__file__),'cases':sha(root/'cases'/(tag+'.json')),'tag':tag,'rows':rows}
    if t:res['manifest']=cert['manifest']
    save(here/('crops_'+tag+'.json'),res)
    print(tag,len(rows),sum(r['bytes'] for r in rows.values()))
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)

