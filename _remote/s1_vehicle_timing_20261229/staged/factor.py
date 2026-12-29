"""Equal-actor, common-support, staged comparisons on the original held views."""
from pathlib import Path
import os,sys,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
X=HERE.parent
R=X.parent
W=Path('/root/autodl-tmp/_wsjob')
D=W/X.name
K=R/'s1_vehicle_knn_20261229'
L=R/'s1_vehicle_lr_20261228'
P=R/'s1_vehicle_staged_20261229'
Q=R/'s1_vehicle_joint_20261229'
dirs={'B0':L,'B1':K,'B2':P,'B1+B2':Q}
sys.path.insert(0,str(K))
from stage_geometry import FIXED,prior
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,x):
    data=(json.dumps(x,allow_nan=False,ensure_ascii=False,indent=1)+'\n').encode()
    if p.is_file():assert p.read_bytes()==data,p
    else:p.write_bytes(data)
class Capture:
    def __init__(self,b,tag,h):
        self.tag=tag
        self.root=W/b.name/'score'/tag
        self.m=read(self.root/'manifest.json')
        assert self.m['checkpoint']==h and self.m['views']==117 and self.m['held']==list(range(4,199,5))
        assert self.m['resolution']==[960,640] and self.m['status']=='PASS'
    def path(self,name):
        p=self.root/'rays'/name
        assert self.m['rays'][name]==digest(p)
        return p
def joined(data,field):
    out=[data[0][field][0]]
    for row in data:
        vals=row[field]
        if isinstance(vals[0],float):assert abs(out[0]-vals[0])<.00002
        else:assert vals[0]==out[0]
        out.append(vals[1])
    return out
def a3(arms):
    f=prior.rays(FIXED['079_FR_a3'],arms)
    a=lambda k:f[k][:,:,0,:].astype('d')
    z=f['ref'][:,:,None]
    assert len(z)==313
    use=(a('alpha')>=.5)&(a('solo_alpha')>=.5)
    common=use.all((1,2))
    assert common.any()
    full=a('z')-z
    solo=a('solo_z')-z
    ok=(a('alpha')>=.5)&(np.abs(full)<=.15+.025*z)
    sok=(a('solo_alpha')>=.5)&(np.abs(solo)<=.15+.025*z)
    data=dict(n=len(z),good=ok.all(1).sum(0).tolist(),solo_good=sok.all(1).sum(0).tolist(),
              common=int(common.sum()),cover=(a('alpha')>=.5).all(1).sum(0).tolist())
    for name,t in [('bias_m',full),('solo_bias_m',solo),('mixed_m',full-solo),('static',a('static')),('vehicle_alpha',a('solo_alpha')),('owner',a('owner'))]:
        data[name]=t[common].mean((0,1)).tolist()
        data[name+'_by_camera']=t[common].mean(0).tolist()
    return data
def stats(step,n):
    part='%02d'%step
    names=list(dirs)[:n]
    tags=[i+part for i in 'LKPQ'[:n]]
    sources={}
    def fetch(name,lab,what):
        p=dirs[name]/(what+('' if what=='quality_lr' and step==5 else '_'+lab)+'.json')
        sources[str(p.relative_to(R))]=digest(p)
        return read(p)
    def load(k):return [fetch(a,t,k) for a,t in zip(names[1:],tags[1:])]
    gs,qs,ws,ds=[load(x) for x in ('stage_geometry','quality_lr','whole','rescue_road')]
    refs=read(K/f'triad_K{part}.json')
    hashes=joined(gs,'checkpoints')
    assert refs['checkpoints'][1:]==hashes[:2] and len(set(hashes))==n
    arms=[Capture(dirs[k],t,h) for k,t,h in zip(names,tags,hashes)]
    for j,(g,q,w,d) in enumerate(zip(gs,qs,ws,ds),1):
        assert g['order']==[tags[0],tags[j]] and q['order'][:2]==g['order']
        assert g['checkpoints']==d['checkpoints']==w['checkpoints']==[q['checkpoints'][k] for k in g['order']]
        assert [digest(arms[i].root/'manifest.json') for i in (0,j)]==g['inputs']
        assert len(q['rows'])==377 and len(g['rows'])==54
        assert g['groups']['all']['eligible']==48 and g['groups']['all']['rays']==6359
    regs={}
    for rows in zip(*(g['rows'] for g in gs)):
        r=rows[0]
        assert all(x['name']==r['name'] for x in rows)
        if 'px' not in r:continue
        regs[r['name']]={k:joined(rows,k) for k in ('px','good','failure')}
        regs[r['name']]['rays']=r['n']
    assert len(regs)==48 and sum(v['rays'] for v in regs.values())==6359
    support=[v['px'] for v in regs.values() if None not in v['px']]
    rows=[]
    for group in zip(*(q['rows'] for q in qs)):
        q=group[0]
        assert all((x['key'],x['xyxy'],x['n'])==(q['key'],q['xyxy'],q['n']) for x in group)
        rows.append((q['key'],q['actor'],q['raw']//10,joined(group,'crop_lpips')))
    actors=sorted({r[1] for r in rows},key=lambda x:int(x[1:]))
    per={k:np.mean([r[3] for r in rows if r[1]==k],0).tolist() for k in actors}
    assert len(per)==15
    m={'lpips_actor':np.mean(list(per.values()),0).tolist(),
       'lpips_observation':np.mean([r[3] for r in rows],0).tolist(),
       'offset':np.mean(support,axis=0).tolist(),'p95':np.percentile(support,95,axis=0).tolist()}
    for k in ('lpips','psnr','ssim_y'):
        m[k]=joined([x['summary']['all'][k] for x in ws],'mean')
    for i,q in enumerate(qs):
        assert abs(m['lpips_actor'][i+1]-q['summary']['actor_mean']['crop_lpips']['means'][1])<2.e-6
    metrics={}
    for group in gs[0]['groups']:
        g=[x['groups'][group] for x in gs]
        metrics[group]={k:joined(g,k) for k in ('good','solo_good','covered','residual','success','le2')}
        metrics[group].update(rays=g[0]['rays'],eligible=g[0]['eligible'])
    m.update({k:v for k,v in metrics['all'].items() if isinstance(v,list)})
    m['road']=joined([g['road']['visible'] for g in gs],'good')
    m['deleted_covered']=joined([g['groups']['all'] for g in ds],'covered')
    m['deleted_good']=joined([g['groups']['all'] for g in ds],'good')
    m['static_residual']=joined([g['static']['all'] for g in gs],'residual')
    probe=a3(arms)
    assert regs['079_FR_a3']['good']==probe['good']
    m['a3_079']=probe['good']
    m['excluding_079']=(np.array(m['good'])-probe['good']).tolist()
    for k in ('a17','a3','a7','a9'):
        m['lpips_'+k]=per[k]
    interaction={}
    if n==4:
        for k,values in m.items():
            sign=-1 if k.startswith('lpips') or k in ('offset','p95','residual','static_residual') else 1
            b0,b1,b2,both=np.asarray(values,dtype=float)*sign
            interaction[k]=dict(sign=sign,knn=b1-b0,stage=b2-b0,joint_vs_stage=both-b2,joint_vs_knn=both-b1,
                interaction=(both-b2)-(b1-b0),beats_both_singles_and_base=bool(both>max(b0,b1,b2)))
        ids=np.array([r[2] for r in rows])
        allvals=np.array([r[3] for r in rows])
        rng=np.random.default_rng(0)
        blocks=np.unique(ids)
        count=np.stack([(ids==j).astype(int) for j in blocks])
        draw=rng.multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),size=5000)
        means=draw@(count@allvals)/(draw@count.sum(1))[:,None]
        gain=means[:,2]-means[:,3]
        interaction['lpips_observation'].update(pooled_joint_vs_stage_ci95=np.percentile(gain,[2.5,97.5]).tolist(),
            pooled_interaction_ci95=np.percentile(gain-means[:,0]+means[:,1],[2.5,97.5]).tolist())
    z={k:refs['actors']['all'][k][0] for k in ('success','le2','good','solo_good','residual','covered')}
    z.update({k:refs['whole'][k][0] for k in ('lpips','psnr','ssim_y')})
    z.update(lpips_actor=refs['quality']['actor_mean'][0],lpips_observation=refs['quality']['all'][0],
        road=refs['road']['visible_good'][0],deleted_covered=refs['road']['covered'][0],deleted_good=refs['road']['good'][0])
    return dict(step=step*1000,arms=names,tags=tags,checkpoints=hashes,sources=sources,original=z,
        metrics=m,common=len(support),interaction=interaction,lpips_by_actor=per,
        registration=regs,groups=metrics,raw079=probe,script=digest(Path(__file__)))
if __name__=='__main__':
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    step,n=map(int,sys.argv[1:])
    assert step in (5,10) and n in (2,3,4)
    data=stats(step,n)
    save(HERE/f'compare_{step}_{n}.json',data)
    print(data['arms'],data['metrics'],data['common'])
