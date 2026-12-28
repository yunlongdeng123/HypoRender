"""Re-score native RGB registration on the exact same targets for all Z steps."""
from pathlib import Path
import sys,json,io
B=Path(__file__).resolve().parent
D=B.parent/'s1_h35_20261227'
sys.path.insert(0,str(D/'init_eval'))
from metrics import k,m,np,cv2,reg,RGB
read=k.read
sha=k.sha
old=read(B/'score/records/A.json')
base={q['name']:q for q in old['units']}
steps=[5000,10000,15000,20000,25000]
jobs=k.G.parent/D.name
paths=[jobs/'coord/eval/Z05',*[jobs/f'scale_z/{t}/eval' for t in steps[1:]]]
meta=[read(p/'manifest.json') for p in paths]
records=[None]+[read(D/f'scale_z/views/records/metrics_{t}.json') for t in steps[1:]]
for t,cert,score,folder in zip(steps,meta,records,paths):
    assert cert['checkpoint']==read(B/f'track_{t}.json')['checkpoint']
    if score:
        assert score['good_order']==['H15','trial','Omni40K']
        assert score['checkpoint']==cert['checkpoint'] and sha(folder/'manifest.json')==score['manifest_sha256']
    else:assert old['checkpoint']==cert['checkpoint']
def pics(i):
    v={}
    for j,c in enumerate(k.CAMS,1):
        key='holdout/physical/'+k.stem(i,c)+'.u8'
        src=k.G/'rgb'/key
        assert sha(src)==RGB[key]
        real=np.fromfile(src,dtype='B').reshape(640,960,3)[:,:,::-1].copy()
        v[j]=[reg.canvas(real)]
        name=k.stem(i,c)+'.png'
        for t,path,cert in zip(steps,paths,meta):
            f=path/'pred'/name if t==5000 else path/name
            assert sha(f)==cert['files'][name]['native']
            v[j].append(reg.canvas(cv2.imread(str(f),1)))
    return v
motion=read(m.Z/'motion/index.json')['rows']
out=[]
for i in k.HELD:
    if not any(r['raw']==i for r in base.values()):continue
    ims=pics(i)
    with np.load(io.BytesIO(m.check(m.Z/f'motion/{i:03}.npz',motion[i]['sha256'])),allow_pickle=False) as pack:
        for side,pair in m.SIDES.items():
            p=pack[pair]
            if not len(p):continue
            x,y=p[:,:2],p[:,2:4]
            diff=np.stack([m.interp(u,x)-m.interp(v,y) for u,v in zip(ims[1],ims[side])],1)
            for t in np.unique(p[:,4]):
                sel=p[:,4]==t
                actor=m.aliases.get(int(t),'static')
                if sel.sum()<30 or actor=='static':continue
                key=f'{i:03}_{pair}_{actor}'
                ref=base[key]
                z=m.shifts(ims,side,p,sel)
                err=abs(diff[sel]-diff[sel,:1]).mean((0,2)).tolist()[1:]
                assert abs(err[0]-ref['residual'])<1.e-6
                rec=dict(name=key,raw=i,actor=actor,pair=pair,residual=err,n=z['samples'])
                if z['samples']>=30:
                    rows=[ref]+[next(q for q in sc['rows'] if q['name']==key) for sc in records[1:]]
                    assert all(q['usable']==z['samples'] for q in rows)
                    pxx=[a['px'] if a['ok'] else None for a in z['estimates'][1:]]
                    assert pxx[0]==ref['px'],key
                    rec.update(px=pxx,good=[ref['good']]+[a['depth'][1]['good'] for a in rows[1:]],
                       covered=[ref['covered']]+[a['depth'][1]['covered'] for a in rows[1:]])
                out.append(rec)
assert len(out)==len(base)==54
def agg(rows):
    r=[u for u in rows if 'px' in u]
    v=np.array([q['px'] for q in r],float)
    common=v[np.isfinite(v).all(1)]
    avg=lambda m:np.asarray([u[m] for u in r]).sum(0).tolist()
    return dict(units=len(rows),eligible=len(r),rays=sum(q['n'] for q in r),success=np.isfinite(v).sum(0).tolist(),
           good=avg('good'),covered=avg('covered'),le2=(v<=2).sum(0).tolist(),common=len(common),
           px_mean=common.mean(0).tolist() if len(common) else None,px_p95=np.percentile(common,95,axis=0).tolist() if len(common) else None,
           residual=np.array([u['residual'] for u in rows]).mean(0).tolist())
groups={}
for name in ['all','LF','FR','without_a19',*sorted(set(q['actor'] for q in out))]:
    g=agg([q for q in out if name in ('all',q['actor'],q['pair']) or name=='without_a19' and q['actor']!='a19'])
    assert g['good'][0]==old['groups'][name]['good']
    if name!='without_a19':assert g['good'][1:]==[z['groups'][name]['good'][1] for z in records[1:]]
    groups[name]=g
print(groups['all'])
(B/'stage_geometry.json').write_text(json.dumps(dict(source=sha(__file__),scorer=sha(reg.__file__),steps=steps,
 inputs=[sha(p/'manifest.json') for p in paths],groups=groups,rows=out,
 note='Native RGB only. Recompute registration and residual at all five stages. Depth counts unaffected by RGB, validated against frozen depth tables. Common means success at every checkpoint.'),indent=1,allow_nan=False)+'\n')
