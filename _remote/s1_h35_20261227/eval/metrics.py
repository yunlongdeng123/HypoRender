"""Per-unit scores, no filtering by method success. Include common intersection separately."""
from pathlib import Path
import os,sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parents[1]/n) for n in ['s1_d_hires_20261227','s1_registration_20261227']]
from registration import *
import depth
from fixed import CAMS
cv2.setNumThreads(1)
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
J=W/HERE.parent.name
prior=read(B/'records/registration.json')
old={r['name']:r for r in prior['rows']}
d0=read(B/'records/depth.json')['units']
official=read(A/'records/readout.json')['units']
orig={(r['raw'],r['pair'],r['actor']):r for r in official}
def sample_views(i,base,cert):
    imgs={}
    for j,cam in enumerate(CAMS,1):
        real=views(i,cam,True)
        key=f'{i:03}_{cam}.png'
        if base is None:r=real['H15']
        else:r=canvas(rd(base/'corrected'/key,cert['files'][key]['corrected']))
        imgs[j]=[real['real'],real['H15'],r,real['Omni']]
    return imgs
def zfields(chain,key,side):
    pack=[]
    for j in (1,side):
        path=key+f'_{j}.npz'
        with np.load(O/'ref'/path) as f:
            v=f['valid'];core=f['core'][v];gt=f['z'][v]
        with np.load(chain/path) as f:
            entry={k:f[k][v,0] for k in ['z','alpha','static','owner','solo_z','solo_alpha']}
        pack.append(dict(**entry,core=core,gt=gt))
    return {k:np.stack([r[k] for r in pack],axis=1) for k in pack[0]}
def depth_eval(name,side,path):
    pair=[zfields(d,name,side) for d in (O/'H15',path)]
    gt=pair[0]['gt'];n=len(gt)
    assert n==d0[name]['n']
    both=np.logical_and.reduce([(p['alpha']>=.5).all(1) for p in pair])
    joint=np.logical_and.reduce([(p['solo_alpha']>=.5).all(1) for p in pair])
    mean=lambda a:a.mean(0).tolist() if len(a) else None
    ok=[];summary=[]
    for r in pair:
        e=abs(r['z']-gt)
        hit=((e<=.15+.025*gt)&(r['alpha']>=.5)).all(1)
        ok.append(hit)
        summary.append(dict(covered=int((r['alpha']>=.5).all(1).sum()),good=int(hit.sum()),both=int(both.sum()),mae=mean(e[both].mean(1)),cameras=mean(e[both]),pooled_sum=float(e[both].sum()),solo=mean(abs(r['solo_z']-gt)[joint].mean(1)),solo_n=int(joint.sum()),static=mean(r['static']),owner=mean(r['owner']),id_ok=int((r['owner']>=.5).all(1).sum())))
    assert summary[0]['good']==d0[name]['good'][1]
    return dict(order=['H15','trial'],depth=summary,new=int((ok[1]&~ok[0]).sum()),lost=int((ok[0]&~ok[1]).sum()))
def run(tag):
    check=tag=='check'
    base=None if check else J/'eval'/tag
    cert=None if check else read(base/'manifest.json')
    if not check:assert cert['ray_index']==sha(O/'ref/index.json') and cert['optimizer_updates']==0
    subset=[44,49,119,194] if tag=='replay' else list(range(4,199,5))
    motion=read(m.Z/'motion/index.json')['rows']
    rows=[]
    for i in subset:
        ims=sample_views(i,base,cert)
        with np.load(io.BytesIO(m.check(m.Z/f'motion/{i:03}.npz',motion[i]['sha256']))) as pack:
            for side,pair in m.SIDES.items():
                p=pack[pair]
                if not len(p):continue
                x,y=p[:,:2],p[:,2:4]
                diff=np.stack([m.interp(u,x)-m.interp(v,y) for u,v in zip(ims[1],ims[side])],1)
                for t in np.unique(p[:,4]):
                    sel=p[:,4]==t
                    if sel.sum()<30:continue
                    actor=m.aliases.get(int(t),'static');key=f'{i:03}_{pair}_{actor}'
                    rr=orig[i,pair,actor]
                    residual=abs(diff[sel]-diff[sel,:1]).mean((0,2)).tolist()
                    assert abs(residual[1]-rr['residual'][2])<1e-5
                    row=dict(raw=i,name=key,pair=pair,actor=actor,n=int(sel.sum()),residual=residual)
                    if actor!='static':
                        z=m.shifts(ims,side,p,sel)
                        row.update(usable=old[key]['usable'],px=None)
                        if 'estimates' in z:
                            px=[a['px'] if a['ok'] else None for a in z['estimates']]
                            for j,label in [(0,'real'),(1,'H15'),(3,'Omni')]:
                                a0=old[key]['metrics'][label]
                                assert a0['ok']==(px[j]!=None) and (not a0['ok'] or abs(a0['px']-px[j])<1.e-6)
                            row['px']=px
                            if not check:
                                for j in [1,side]:
                                    path=f'{key}_{j}.npz'
                                    assert sha(base/'rays'/path)==cert['rays'][path]
                            row.update(depth_eval(key,side,(O/'H15') if check else base/'rays'))
                    rows.append(row)
    usable=[q for q in rows if q.get('px') is not None]
    if tag!='replay':assert len(usable)==48 and len(rows)==len(official)
    groups={}
    for k in ['all','LF','FR',*sorted(set(v['actor'] for v in usable))]:
        f=[q for q in usable if k in ('all',q['actor'],q['pair'])]
        if not f:continue
        px=np.array([q['px'] for q in f],float)
        full=np.isfinite(px).all(1);paired=np.isfinite(px[:,1:3]).all(1)
        def reduce(u):
            return dict(n=int(u.sum()),mean=px[u].mean(0).tolist() if u.any() else None,p95=np.percentile(px[u],95,axis=0).tolist() if u.any() else None)
        def both(u):
            return [float(t) if np.isfinite(t) else None for t in u]
        a=reduce(full)
        b=dict(n=int(paired.sum()),mean=px[paired,1:3].mean(0).tolist() if paired.any() else None,p95=np.percentile(px[paired,1:3],95,axis=0).tolist() if paired.any() else None)
        groups[k]=dict(n=len(f),rays=sum(r['usable'] for r in f),success=np.isfinite(px).sum(0).tolist(),under2=(px<=2).sum(0).tolist(),intersection=a,two=b,
              residual=np.mean([r['residual'] for r in f],0).tolist(),good=np.sum([ [r['depth'][i]['good'] for i in [0,1]]+[d0[r['name']]['good'][2]] for r in f],0).tolist(),
              depth=np.mean([[r['depth'][i]['mae'] for i in [0,1]] for r in f if r['depth'][0]['both']],0).tolist(),
              nnew=sum(r['new'] for r in f),nlost=sum(r['lost'] for r in f),id_ok=np.sum([[d['id_ok'] for d in r['depth']] for r in f],0).tolist())
    static=[r for r in rows if r['actor']=='static']
    agg=dict(units=len(static),residual=np.mean([r['residual'] for r in static],0).tolist())
    if check:
        q=groups['all']
        assert q['success']==[47,31,31,41] and q['good']==[3751,3751,5023] and q['rays']==6359
    save(HERE/'records'/('metrics_'+tag+'.json'),dict(tag=tag,source=sha(__file__),order=['real','H15','trial','Omni40K'],good_order=['H15','trial','Omni40K'],depth_order=['H15','trial'],base=sha(B/'records/registration.json'),manifest=None if check else sha(base/'manifest.json'),rows=rows,groups=groups,static=agg))
    print(tag,groups['all'],agg,flush=True)
if __name__=='__main__':run(sys.argv[1])
