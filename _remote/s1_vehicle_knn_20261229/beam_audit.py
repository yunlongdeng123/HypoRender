"""Paired component diagnostics. Output grouped scalar statistics only."""
from stage_geometry import *
def summarize(arms,key):
    ref=FIXED[key]
    f=prior.rays(ref,arms)
    stats=prior.stats(f)
    a=lambda k:f[k][:,:,0,:].astype('d')
    z=f['ref'][:,:,None]
    tol=.15+.025*z
    residual=a('z')-z
    body=a('solo_z')-z
    mix=residual-body
    cover=a('alpha')>=.5
    ok=cover&(np.abs(residual)<=tol)
    valid=a('solo_alpha')>=.5
    solo=valid&(np.abs(body)<=tol)
    lost=ok.all(1)[:,0]&~ok.all(1)[:,1]
    assert stats['paired']['lost']==int(lost.sum()) and stats['good']==ok.all(1).sum(0).tolist()
    out=dict(n=len(z),good=stats['good'],net=stats['good'][1]-stats['good'][0],
             single=solo.all(1).sum(0).tolist(),transition=stats['paired'],cameras=stats['camera'],
             lost_even_solo_B1=int((lost&~solo.all(1)[:,1]).sum()),lost_joint_solo_good=int((lost&solo.all((1,2))).sum()),
             both_core=int(f['core'].all(1).sum()),lost_core=int((lost&f['core'].all(1)).sum()))
    for title,select in [('all',np.ones(len(z),bool)),('lost',lost)]:
        keep=select & (cover&valid).all((1,2))
        if not keep.any():continue
        metrics=dict(n=int(keep.sum()))
        for k,v in [('composite',residual),('vehicle',body),('composite_minus_vehicle',mix),
                    ('vehicle_alpha',a('solo_alpha')),('static',a('static')),('owner',a('owner')),('coverage_alpha',a('alpha'))]:
            u=v[keep]
            metrics[k]=dict(mean=u.mean(0).tolist(),mean_change=float((u[:,:,1]-u[:,:,0]).mean()))
        assert abs(metrics['composite']['mean_change']-metrics['vehicle']['mean_change']-metrics['composite_minus_vehicle']['mean_change'])<1.e-7
        out[title]=metrics
    if key=='079_FR_a3':
        out['bins']=[]
        for j,cam in enumerate([1,ref['side']]):
            with np.load(kref.REF/f'{key}_{cam}.npz',allow_pickle=False) as src:
                uv=src['uv'][src['valid']]
            lo=np.floor(uv.min(0));hi=np.ceil(uv.max(0))+1
            cell=((uv-lo)/(hi-lo)*np.array([6,12])).astype(int)
            counts=[]
            for y in range(12):
                for x in range(6):
                    use=(cell[:,0]==x)&(cell[:,1]==y)
                    counts.append(None if not use.any() else [int(use.sum()),*residual[use,j].mean(0).round(3).tolist(),*a('static')[use,j].mean(0).round(4).tolist()])
            assert sum(c[0] for c in counts if c)==len(z)
            out['bins'].append(dict(raw=79,camera=cam,bounds=[*lo,*hi],cells=counts))
    return out
kref=k
def main():
    out={'order':['B0','B1'],'cameras':['front','side'],'code':sha(__file__),'ref':sha(k.REF/'index.json'),
         'definition':'Positive z error is farther than the reference. The difference between composite and solo depth includes all mixing and occlusion, not an identified cause. Each grid uses local optical UV min/max over the same 313 beams. Each cell = count, B0/B1 signed full bias, B0/B1 static contribution.'}
    for tag in ['K05','K10']:
        arms=[Arm('L'+tag[1:]),Arm(tag)]
        p=B/f'stage_geometry_{tag}.json'
        before=read(p)
        assert before['checkpoints']==[s.checkpoint for s in arms]
        v={r['name']:summarize(arms,r['name']) for r in before['rows'] if 'px' in r}
        assert len(v)==48
        for r in before['rows']:
            if 'px' in r:assert v[r['name']]['good']==r['good']
        assert np.sum([r['good'] for r in v.values()],0).tolist()==before['groups']['all']['good']
        a=v['079_FR_a3']
        rest=np.sum([r['good'] for key,r in v.items() if key!='079_FR_a3'],0).tolist()
        out[tag]=dict(source=sha(p),checkpoints=before['checkpoints'],rest=rest,rest_n=6359-a['n'],
            ranking=sorted([[k,x['net']] for k,x in v.items()],key=lambda p:p[1]),rows={k:r for k,r in v.items() if k.endswith(('_a17','_a3'))})
        print(tag,a['good'],a['single'],a['transition'],rest)
        for name in ('all','lost'):
            print(name,{k:round(q['mean_change'],5) for k,q in a[name].items() if k!='n'})
    k.save(B/'beam_audit.json',out)
if __name__=='__main__':main()
