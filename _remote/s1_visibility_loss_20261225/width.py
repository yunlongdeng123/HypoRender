"""Inspect a3 only. No forward-space changes, no modified splats fed into training."""
from four import *
def extract():
    import gzip,torch
    run=m.read(R/'job/complete.json')
    src=Path(run['checkpoint'])
    assert m.sha(src)==run['sha256'] and run['training_updates']==5000
    with gzip.open(src,'rb') as stream:state=torch.load(stream,map_location='cpu',weights_only=False)
    assert state['step']==5000
    d=state['dynamic']
    sel=d[18]==4
    a=dict(ids=torch.where(sel)[0].numpy(),xyz=d[1][sel].numpy(),sigma=d[4][sel].exp().numpy(),
        quat=d[5][sel].numpy(),opacity=d[6][sel].sigmoid().numpy().reshape(-1))
    a.update({k:v.numpy() for k,v in state['bank'].items()})
    assert all(np.isfinite(x).all() for x in a.values())
    np.savez(R/'local_a3.npz',**a)
    print('visible candidate parameters',len(a['xyz']))
def run():
    import footprint as f
    prep,logs=viewsets()
    old=m.read(m.REC/'footprint.json')
    assert old['input']==m.sha(m.H/'local_a3.npz')
    assert np.array_equal(f.T,np.loadtxt(R/'runtime/inputs/transform_matrix.txt'))
    out={}
    for method,file,log in zip(['road','visibility'],[m.H/'local_a3.npz',R/'local_a3.npz'],logs):
        f.a=dict(np.load(file)); f.sigma=f.a['sigma']/f.scale;f.Q=f.rot(f.a['quat'])
        r=dict(count=len(f.sigma),axes_m=np.percentile(f.sigma.max(1),[50,90,99,100]).tolist(),source=m.sha(file))
        for label,times in [('four',m.FOUR),('late',m.LATE)]:
            pieces=[];maes=[];available=[];within=[];joint=[]
            for i in times:
                for k in ([1,3] if label=='four' else [3]):
                    data=[m.load(i,k,prep,[v]) for v in logs]
                    d=data[int(method=='visibility')]
                    a,h=f.splat(i,k,d)
                    assert abs(f.physical(i,k)[1][2]-log['views'][f'{i:03}_{k}']['bin_edges_m'][9])<.0001
                    x,y,z,o,_=d['rays'].T;x=x.astype(int);y=y.astype(int)
                    sel=(o==0)&d['added'][y,x]
                    strong=[sel&(v['front_lower']>=.5) for v in data]
                    maes.extend(abs(a[y[sel],x[sel]]-d['a3'][y[sel],x[sel]]))
                    on=strong[int(method=='visibility')]
                    pieces.append(h[:,y[on],x[on]])
                    if on.any():
                        # Exact attribution of actor-only optical thickness by size AND centre.
                        uv=f.physical(i,k)[3]
                        cx,cy=np.floor(uv+.5).astype(int).T
                        inside=(cx>=0)&(cx<480)&(cy>=0)&(cy<320)
                        index=cy.clip(0,319),cx.clip(0,479)
                        chosen=inside&(d['o'][index]==4)&np.isin(d['sem'][index],range(13,19))&~d['added'][index]&(f.sigma.max(1)>=.2)
                        orig=f.a['opacity']
                        try:
                            f.a['opacity']=orig*chosen
                            _,part=f.splat(i,k,d)
                        finally:f.a['opacity']=orig
                        ratio=part[0,y[on],x[on]]/np.maximum(1.e-8,h[0,y[on],x[on]])
                        assert np.max(ratio)<=1.0000001
                        joint.extend(ratio.tolist())
                    both=strong[0]&strong[1]
                    within.append(h[:,y[both],x[both]])
                    available.append(h[:,y[strong[0]],x[strong[0]]])
            def pool(items):
                q=np.hstack(items)
                assert np.allclose(q[0],q[5:].sum(0))
                ok=q[0]>1.e-8
                v=q[1:,ok]/q[0,ok]
                return dict(n=q.shape[1],nonzero=int(ok.sum()),mean_thickness=float(q[0].mean()),
                    shares=v.mean(1).tolist(),over20_dominant=int((v[-1]>=.5).sum()))
            r[label]=dict(large_body_share=float(np.mean(joint)),dominant_large_body=int(np.count_nonzero(np.array(joint)>=.5)),gpu_mass_mae=float(np.mean(maes)),own=pool(pieces),both=pool(within),baseline_hits=pool(available))
        out[method]=r
        print(method,r['count'],r['axes_m'])
        for k in ['four','late']:
            print(k,r[k]['gpu_mass_mae'],[(s,r[k][s]['n'],round(r[k][s]['shares'][-1],3),round(r[k][s]['mean_thickness'],3)) for s in ['own','both','baseline_hits']])
    m.save(REC/'width.json',dict(axis=old['axis'],percentiles=[50,90,99,100],source=m.sha(Path(__file__)),
         checkpoints=[l['checkpoint'] for l in logs],engine=m.sha(m.H/'splat.so'),results=out))
if __name__=='__main__':
    if sys.argv[1:]==['extract']:extract()
    else:run()
