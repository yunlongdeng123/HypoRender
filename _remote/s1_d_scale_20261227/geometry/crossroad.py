"""Additional FR check. Pair identical static beams. Do not equate optical Z in different cameras."""
from evaluate_road import *
def one(prep,ll,names,v,i,k):
    a=[m.load(i,k,prep,[log]) for log in ll]
    d=a[0]
    x,y,z,o,beam=d['rays'].T;x=x.astype(int);y=y.astype(int)
    ok=(o==0)&d['safe'][y,x]&((d['o'][y,x]==0)|d['added'][y,x])
    order=np.flatnonzero(ok);order=order[np.argsort(beam[ok])]
    x,y,z,beam=[b[order] for b in [x,y,z,beam]]
    assert len(np.unique(beam))==len(beam) and (z>0).all()
    added=d['added'][y,x]
    tr=np.asarray(v['T_source_world_from_camera'])[:3,:3]
    dirs=np.c_[x+.5,y+.5,np.ones_like(x)]@np.linalg.inv(np.asarray(v['K'])).T@tr.T
    al=[];dz=[];lo=[];hi=[];color=[]
    for n,r,log in zip(names,a,ll):
        al.append(r['static_alpha'][y,x]);dz.append(r['static_z'][y,x]-z)
        folder=ROOT[n]/'mass'
        file=f'{i:03}_{k}'
        meta=read(folder/'receipt.json');path=folder/(file+'.npz')
        assert sha(path)==meta['rows'][file]['sha'] and meta['checkpoint']==log['checkpoint']
        with np.load(path,allow_pickle=False) as p:
            assert all(np.array_equal(p[label][np.argsort(beam0)],src) for label,src,beam0 in [('x',x,d['rays'][ok,4]),('y',y,d['rays'][ok,4]),('z',z,d['rays'][ok,4])])
            idx=np.argsort(d['rays'][ok,4])
            lo.append(p['lower'][idx]);hi.append(p['upper'][idx])
        app=APP[n]
        f=app/'pred'/f'{i:03}_{v["camera"]}.png'
        rgb=cv2.imread(str(f))[:,:,::-1]
        # Probe replay in the historical audit is relative to A. Bind each
        # checkpoint independently to *its own* physical holdout instead.
        native=cv2.imread(str(JOB[n]/'job/holdout/pred'/f.name))[:,:,::-1]
        assert native.shape==rgb.shape==(320,480,3)
        assert abs(native.astype(int)-r['keep']).max()<=1,(n,f.name)
        color.append(np.stack([r['keep'][y,x],rgb[y,x]],axis=-1))
    return beam,dict(added=added,z=z,dirs=dirs,a=np.stack(al,1),dz=np.stack(dz,1),lo=np.stack(lo,1),hi=np.stack(hi,1),real=d['gt'][y,x].astype(float),rgb=np.stack(color,1).astype(float))
def summarize(parts,names):
    def group(k):return {h:np.concatenate([q[k][h] for q in parts]) for h in parts[0][k]}
    a,b=group(0),group(1)
    d1,d2=a['dz'],b['dz']
    hit=(a['a']>=.5)&(b['a']>=.5)
    close=hit&(abs(d1)<=sp.tol(a['z'])[:,None])&(abs(d2)<=sp.tol(b['z'])[:,None])
    joint=hit.all(1)
    err=d1[:,:,None]*a['dirs'][:,None,:]-d2[:,:,None]*b['dirs'][:,None,:]
    norm=np.linalg.norm(err,axis=2)
    gt=a['real']-b['real'];delta=a['rgb']-b['rgb']
    resid=abs(delta-gt[:,None,:,None])
    out=dict(n=len(hit),intersection=int(joint.sum()),real_mae=avg(abs(gt)),by_method={},pairs={})
    for j,n in enumerate(names):
        out['by_method'][n]=dict(covered=int(hit[:,j].sum()),both_ok=int(close[:,j].sum()),
          near_50=[int(((a[k][:,j]>=.5)&(b[k][:,j]>=.5)).sum()) for k in ('lo','hi')],
          disagreement_m=avg(norm[joint,j]),p95_m=float(np.percentile(norm[joint,j],95)) if joint.any() else None,
          joint_camera_mae=[avg(abs(d[joint,j])) for d in (d1,d2)],rgb_mae=[avg(abs(delta[:,j,:,t])) for t in range(2)],
          rgb_residual=[avg(resid[:,j,:,t]) for t in range(2)])
        for h in range(j):
            mask=hit[:,j]&hit[:,h]
            out['pairs'][names[h]+n]=dict(n=int(mask.sum()),disagreement_m=[avg(norm[mask,r]) for r in (h,j)],front_mae=[avg(abs(d1[mask,r])) for r in (h,j)],right_mae=[avg(abs(d2[mask,r])) for r in (h,j)])
    return out
def run(names):
    p=next(p for p in sp.PINS if p.name=='views.json')
    assert sha(p)==sp.PINS[p]
    views={(v['raw'],v['camera']):v for v in read(p)}
    prep,ll=logs(names);blocks=[];both=[];rows={}
    for i in m.FOUR:
        (s,f),(t,r)=[one(prep,ll,names,views[i,m.CAM[k]],i,k) for k in (1,3)]
        beams,u,v=np.intersect1d(s,t,assume_unique=True,return_indices=True)
        a,b=({k:x[idx] for k,x in d.items()} for idx,d in ((u,f),(v,r)))
        keep=a['added']&b['added']
        both.append(tuple({k:y[keep] for k,y in d.items()} for d in (a,b)))
        blocks.append((a,b));rows[i]=summarize([(a,b)],names)
    out=dict(source=sha(__file__),calibration=sha(p),labels=list(names),raw=rows,
        all=summarize(blocks,names),inside_both=summarize(both,names),
        units='Per-pixel nearest visible held-out return of same beam inside eroded static road, outside other boxes in both views. Project each signed Z error through that camera pixel-centre world ray, then measure vector difference. Camera residuals on same pixels before/after appearance. No occupancy or surface mesh inferred.')
    assert out['inside_both']['n']==890

    for k in ('all','inside_both'):
        b=out[k];print(k,b['n'],b['intersection'],b['pairs']['AD'])
        for n,u in b['by_method'].items():print(n,u['covered'],u['both_ok'],u['near_50'],u['rgb_residual'])
    return out
